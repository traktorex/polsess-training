"""Shared setup for the train.py and train_sweep.py entry points.

Both entry points build identical dataloaders, model, and Trainer; only config
loading, W&B wiring, and completion logging differ between them. Those shared
blocks live here so the two mains can't drift: each main is config loading +
these builders + ``trainer.train()``.
"""

import random

import torch
from torch.utils.data import DataLoader

from datasets import get_dataset, polsess_collate_fn
from models.factory import create_model_from_config
from training.trainer import Trainer
from utils import compile_for_model_type, configure_determinism
from utils.model_utils import cpu_compiler_available

# Canonical MM-IPC variant order (indoor + outdoor), matching evaluate.py.
ALL_VARIANTS = ["SER", "SR", "ER", "R", "SE", "S", "E", "C"]


def _resolve_data_root(config) -> str:
    """Return the training data root, rejecting non-PolSESS datasets."""
    if config.data.dataset_type == "polsess":
        return config.data.polsess.data_root
    raise ValueError(
        f"Dataset {config.data.dataset_type} not configured for training. "
        "Only PolSESS is supported for training"
    )


def seed_worker(worker_id):
    """Seed the ``random`` module in each DataLoader worker.

    torch hands each worker a distinct base seed derived from the loader's
    generator; mirror it into ``random`` — the module ``PolSESSDataset`` uses to
    pick the training MM-IPC variant (``_choose_variant`` -> ``random.choice``) —
    so the augmentation stream is reproducible by contract instead of by
    incidental global-RNG ordering. (With ``num_workers=0`` no worker forks, and
    the main-process ``random`` seeded by ``set_seed`` governs instead.)
    """
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)


def build_dataloaders(config, summary_info, logger=None):
    """Build the train + validation dataloaders shared by both entry points.

    Populates ``summary_info`` with train/val sample counts (and the val variant
    list in per-variant mode), and returns
    ``(train_loader, val_loader, per_variant_val_loaders)`` where exactly one of
    the last two is None (the Trainer asserts this).
    """
    # Apply the run's determinism policy (global torch state) at the single
    # shared setup site both entry points funnel through, before any model runs.
    # The default (config.training.deterministic is None) changes nothing here.
    configure_determinism(config.training.deterministic, logger=logger)

    dataset_class = get_dataset(config.data.dataset_type)
    data_root = _resolve_data_root(config)
    seed = config.training.seed

    # Seeded generator + worker_init_fn make the training MM-IPC variant stream
    # reproducible by contract rather than by incidental global-RNG ordering.
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    # Determine the training variants (curriculum stage 0, or None for all).
    train_variants = None
    if config.training.curriculum_learning:
        train_variants = config.training.curriculum_learning[0].get("variants")

    train_dataset = dataset_class(
        data_root,
        subset="train",
        task=config.data.task,
        max_samples=config.data.train_max_samples,
        allowed_variants=train_variants,
        sample_rate=config.data.sample_rate,
        # Activity patterns are a TRAIN-only transform; the regular val loaders
        # stay 2-speaker so val SI-SDR stays comparable with runs trained without
        # patterns (the pattern conditions have their own set, build_css_val_loader).
        # getattr: stub configs in tests may omit the fields.
        activity_patterns=getattr(config.data, "activity_patterns", None),
        level_imbalance_db=getattr(config.data, "level_imbalance_db", 0.0),
    )

    # persistent_workers is intentionally left at its default (False). Curriculum
    # learning mutates train_dataset.allowed_variants *in place* between epochs
    # (Trainer._update_training_variants); that mutation only reaches the workers
    # because they are re-forked every epoch. Enabling persistent_workers would
    # pin every epoch to the stage-0 variant set. If a
    # persistent_workers knob is ever added, gate it on curriculum_learning being
    # None.
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        prefetch_factor=config.data.prefetch_factor if config.data.num_workers > 0 else None,
        collate_fn=polsess_collate_fn,
        generator=train_generator,
        worker_init_fn=seed_worker,
    )

    val_loader = None
    per_variant_val_loaders = None

    if config.training.per_variant_validation:
        # Build one dataloader per variant. Each forces a specific MM-IPC variant
        # via allowed_variants=[v] and holds the rows that admit it: indoor rows
        # for SER/SR/ER/R, outdoor rows for SE/S/E, every row for C.
        filter_set = config.training.validation_variants
        variants_to_use = [v for v in ALL_VARIANTS if filter_set is None or v in filter_set]
        per_variant_val_loaders = {}
        for variant in variants_to_use:
            v_dataset = dataset_class(
                data_root,
                subset="val",
                task=config.data.task,
                max_samples=config.data.val_max_samples,
                allowed_variants=[variant],
                sample_rate=config.data.sample_rate,
            )
            per_variant_val_loaders[variant] = DataLoader(
                v_dataset,
                batch_size=config.data.batch_size,
                shuffle=False,
                num_workers=config.data.num_workers,
                prefetch_factor=config.data.prefetch_factor if config.data.num_workers > 0 else None,
                collate_fn=polsess_collate_fn,
            )
        # The variant loaders differ in size (indoor or outdoor rows, or all for
        # C); the summary reports the first one's.
        first_loader = next(iter(per_variant_val_loaders.values()))
        summary_info["val_samples"] = len(first_loader.dataset)
        summary_info["val_variants"] = list(per_variant_val_loaders.keys())
    else:
        val_dataset = dataset_class(
            data_root,
            subset="val",
            task=config.data.task,
            max_samples=config.data.val_max_samples,
            allowed_variants=config.training.validation_variants,
            sample_rate=config.data.sample_rate,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.data.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            prefetch_factor=config.data.prefetch_factor if config.data.num_workers > 0 else None,
            collate_fn=polsess_collate_fn,
        )
        summary_info["val_samples"] = len(val_loader.dataset)

    summary_info["train_samples"] = len(train_loader.dataset)
    return train_loader, val_loader, per_variant_val_loaders


def build_css_val_loader(config):
    """Build the fixed-geometry pattern validation set (``val_css``), or None
    when the run trains without activity patterns.

    datasets/css_validation.py applies one condition per ``val`` item in
    rotation (full, imbalanced, four overlap-core lengths, lone core, single,
    none), so the set spans all MM-IPC variants and scores the same items every
    epoch. It is reported every epoch and never monitored: LR schedule, early
    stopping and the best checkpoint follow the 2-speaker validation only, so
    runs stay comparable; any selection over its metrics is made after the run.
    """
    if getattr(config.data, "activity_patterns", None) is None:
        return None
    from datasets.css_validation import CSSValidationDataset, css_collate_fn

    dataset_class = get_dataset(config.data.dataset_type)
    base = dataset_class(
        _resolve_data_root(config),
        subset="val",
        task=config.data.task,
        max_samples=config.data.val_max_samples,
        allowed_variants=config.training.validation_variants,
        sample_rate=config.data.sample_rate,
    )
    return DataLoader(
        CSSValidationDataset(base),
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        prefetch_factor=config.data.prefetch_factor if config.data.num_workers > 0 else None,
        collate_fn=css_collate_fn,
    )


def build_trainer(
    config,
    train_loader,
    val_loader,
    per_variant_val_loaders,
    device,
    logger,
    wandb_logger,
    summary_info,
    provenance=None,
):
    """Build the model (with per-arch torch.compile) and wrap it in a Trainer.

    Shared by both entry points; the caller supplies the already-constructed
    ``wandb_logger`` (enabled/attached differently for standalone vs sweep runs)
    and the run ``provenance`` manifest to embed in checkpoints. Populates
    ``summary_info["model_params_millions"]`` via the model factory.
    """
    model = create_model_from_config(config.model, summary_info)

    # Apply torch.compile (PyTorch 2.0+, Linux only) with per-architecture
    # settings — see compile_for_model_type for the Mamba/MossFormer2 rationale.
    # Off with training.torch_compile: false; skipped on a non-CUDA device
    # without a C++ compiler, where it would fail at the first forward.
    if not getattr(config.training, "torch_compile", True):
        if logger:
            logger.info("torch.compile off (training.torch_compile: false)")
    elif not str(device).startswith("cuda") and not cpu_compiler_available():
        if logger:
            logger.warning(
                "torch.compile skipped: compiling for the CPU needs a C++ compiler and none "
                "was found on PATH (g++, c++, clang++, cl); training runs uncompiled. "
                "Set training.torch_compile: false (or --no-compile) to say so explicitly."
            )
    else:
        model = compile_for_model_type(model, config.model.model_type, logger=logger)

    css_val_loader = build_css_val_loader(config)
    if css_val_loader is not None:
        summary_info["css_val_samples"] = len(css_val_loader.dataset)

    return Trainer(
        model,
        train_loader,
        val_loader,
        config,
        device=device,
        logger=logger,
        wandb_logger=wandb_logger,
        per_variant_val_loaders=per_variant_val_loaders,
        css_val_loader=css_val_loader,
        provenance=provenance,
    )
