"""Training script for speech separation using various model architectures."""

from utils import warning_filters  # noqa: F401  must precede speechbrain imports (registers filters)

import os

import torch

from config import create_config_parser, get_config_from_args
from training.setup import build_dataloaders, build_trainer
from training.trainer import ExistingCheckpointError
from utils import (
    set_seed,
    setup_warnings,
    setup_logger,
    setup_device_and_amp,
    WandbLogger,
    collect_run_manifest,
    read_wandb_run_id,
)

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"


def main():
    setup_warnings()
    torch.set_float32_matmul_precision('high')
    args = create_config_parser().parse_args()
    config = get_config_from_args(args)
    set_seed(config.training.seed)

    # Setup logger
    logger = setup_logger(
        name="polsess",
        log_level=config.training.log_level,
        log_file=config.training.log_file,
    )

    # Setup device and AMP
    summary_info = {"seed": config.training.seed}
    device = setup_device_and_amp(config, summary_info)

    # Capture run provenance (git SHA, env, GPU, argv) for checkpoints + W&B.
    manifest = collect_run_manifest(seed=config.training.seed)

    # Build dataloaders (also applies the determinism policy).
    train_loader, val_loader, per_variant_val_loaders = build_dataloaders(
        config, summary_info, logger=logger
    )

    # W&B resume: reconnect to the original run if the checkpoint carries its id;
    # checkpoints without one (W&B off, or written before the id was recorded)
    # start a fresh W&B run.
    resume_wandb_id = (
        read_wandb_run_id(config.training.resume_from)
        if config.training.resume_from
        else None
    )

    # Setup WandB logger
    wandb_logger = WandbLogger(
        project=config.training.wandb_project,
        entity=config.training.wandb_entity,
        run_name=config.training.wandb_run_name,
        config=config,
        enabled=config.training.use_wandb,
        logger=logger,
        provenance=manifest,
        resume_id=resume_wandb_id,
    )

    # Build model + trainer (populates model param count in summary_info).
    trainer = build_trainer(
        config,
        train_loader,
        val_loader,
        per_variant_val_loaders,
        device,
        logger,
        wandb_logger,
        summary_info,
        provenance=manifest,
    )

    # Log configuration (now that the model param count is known)
    logger.info("\n" + config.summary(runtime_info=summary_info))

    # Resume from checkpoint if specified; otherwise optionally start from
    # another run's weights (fine-tuning: weights only, fresh W&B run, which is
    # why resume_wandb_id above is read from resume_from alone).
    if config.training.resume_from:
        trainer.load_checkpoint(config.training.resume_from)
    elif config.training.init_from:
        trainer.init_from_checkpoint(config.training.init_from)

    # Start training
    try:
        trainer.train(
            num_epochs=config.training.num_epochs,
            save_dir=config.training.save_dir,
            early_stopping_patience=config.training.early_stopping_patience,
            overwrite_existing=args.overwrite,
        )
    except ExistingCheckpointError as e:
        logger.error(str(e))
        wandb_logger.finish()
        raise SystemExit(1)

    # Log completion
    logger.info("Training complete!")
    logger.info(f"Best validation {trainer.monitored_metric()[1]}: {trainer.best_val_sisdr:.2f} dB")

    if wandb_logger:
        wandb_logger.finish()


if __name__ == "__main__":
    main()
