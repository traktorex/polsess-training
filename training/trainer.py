"""Trainer class for speech enhancement/separation models."""

import math
import os
import random
import time
from collections import Counter
import torch
import logging
import yaml
from pathlib import Path
from tqdm import tqdm
from torchmetrics.audio import ScaleInvariantSignalDistortionRatio
from typing import Optional, Any
from torch.utils.data import DataLoader
from config import Config
from models import MAMBA_MODELS
from models.inference import normalize_state_dict
from utils import (
    unwrap_compiled_model,
    dataclass_to_dict,
    ensure_dir,
    load_checkpoint_file,
    load_model_from_checkpoint,
    compute_sisdr_and_sisdri,
)
from utils.metrics import compute_active_slot_sisdr_and_sisdri
from utils.losses import TwoSpeakerPITSISDR, sa_tsdr_loss
from utils.css_metrics import css_item_metrics, aggregate_css_metrics

DEFAULT_SISDR_FALLBACK = -999.0  # Default SI-SDR when not found in checkpoint


def trim_to_common_length(estimates, clean, mix):
    """Cut estimates, targets and mixture to their shortest time length (last
    axis). A model whose encoder/decoder framing drops or adds a few samples
    returns a different length than its input; the losses need equal lengths.
    Equal lengths are returned unchanged, as the same tensors.
    """
    n = min(estimates.shape[-1], clean.shape[-1], mix.shape[-1])
    if estimates.shape[-1] == clean.shape[-1] == mix.shape[-1]:
        return estimates, clean, mix
    return estimates[..., :n], clean[..., :n], mix[..., :n]

# Abort the run after this many NaN/Inf training batches in a row. Skipping the
# odd bad batch is fine, but a long unbroken stretch means the model state is
# unrecoverable and every further batch is wasted compute (seen with
# MossFormer2 under fp16 autocast, before it was moved to bf16).
MAX_CONSECUTIVE_NAN_BATCHES = 1000


class ConsecutiveNaNError(RuntimeError):
    """Training produced MAX_CONSECUTIVE_NAN_BATCHES NaN/Inf losses in a row."""


class ExistingCheckpointError(RuntimeError):
    """A fresh (non-resumed) run would overwrite checkpoints of an earlier run."""


def _atomic_torch_save(data, path: Path):
    """torch.save to a temporary file, then rename it to ``path``: a process
    killed mid-write leaves the previous file (or none), never a truncated one."""
    tmp_path = Path(path).with_suffix(".pt.tmp")
    try:
        torch.save(data, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            # e.g. a directory sits at the .tmp path: the save error is the one
            # that must reach the caller, not this cleanup failure.
            pass
        raise


class Trainer:
    """Trainer for speech separation models with AMP."""

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        config: Config,
        device: str = "cuda",
        logger: Optional[logging.Logger] = None,
        wandb_logger: Optional[Any] = None,
        per_variant_val_loaders: Optional[dict] = None,
        provenance: Optional[dict] = None,
        css_val_loader: Optional[DataLoader] = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        # Optional fixed-geometry pattern validation set (val_css, built when
        # data.activity_patterns is set). Reported every epoch, never monitored:
        # LR schedule, early stopping and the best checkpoint follow the
        # 2-speaker validation only, so runs stay comparable.
        self.css_val_loader = css_val_loader
        self.per_variant_val_loaders = per_variant_val_loaders
        self.per_variant_mode = per_variant_val_loaders is not None
        # Run provenance manifest: embedded in every checkpoint and
        # written to run_manifest.yaml beside config.yaml. None → nothing added.
        self.provenance = provenance
        assert (val_loader is None) != (per_variant_val_loaders is None), (
            "Trainer requires exactly one of val_loader or per_variant_val_loaders"
        )
        self.device = device
        self.config = config
        # AMP (autocast + GradScaler) is CUDA-only; on any other device the
        # model trains in fp32 whatever training.use_amp says.
        self.use_amp = config.training.use_amp and str(device).startswith("cuda")
        self.logger = logger or logging.getLogger("polsess")
        self.wandb_logger = wandb_logger

        # Optimizer choice (config.training.optimizer, default "adam"). AdamW
        # exists because papers that specify it with a decoupled weight decay
        # (TF-MossFormer / TF-Locoformer: wd 1e-2) are not reproduced by Adam
        # with the same number. getattr keeps SimpleNamespace test configs and
        # checkpoint configs written before the field existed working.
        optimizer_name = str(getattr(config.training, "optimizer", "adam")).lower()
        optimizer_classes = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
        if optimizer_name not in optimizer_classes:
            raise ValueError(
                f"Unknown optimizer: {optimizer_name!r}. Supported: "
                f"{', '.join(sorted(optimizer_classes))}."
            )
        self.optimizer = optimizer_classes[optimizer_name](
            model.parameters(),
            lr=config.training.lr,
            weight_decay=config.training.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=config.training.lr_factor,
            patience=config.training.lr_patience,
        )

        # SI-SDR metric is needed by every task: for ES/EB it's the loss; for SB
        # it's used as the mixture baseline in per-variant SI-SDRi. zero_mean=True
        # matches TwoSpeakerPITSISDR's zero-mean convention (utils/metrics.py explains).
        self.si_sdr_metric = ScaleInvariantSignalDistortionRatio(zero_mean=True).to(device)
        # CPU twin for validate_per_variant (see the comment there).
        self.cpu_si_sdr_metric = ScaleInvariantSignalDistortionRatio(zero_mean=True)

        # Task-specific loss function
        self.task = config.data.task
        # Training objective (training.loss). "pit_sisdr" (default): PIT
        # negative SI-SDR (utils/losses.py TwoSpeakerPITSISDR). "sa_tsdr":
        # source-aggregated thresholded SDR (utils/losses.py), scale-anchored
        # and defined for silent target slots, required by activity-pattern
        # augmentation. ES/EB always use the plain negative SI-SDR. getattr
        # keeps SimpleNamespace test configs and checkpoint configs written
        # before the field existed working.
        self.loss_name = getattr(config.training, "loss", "pit_sisdr") if self.task == "SB" else "sisdr"
        self.sa_tsdr_threshold_db = getattr(config.training, "sa_tsdr_threshold_db", 30.0)
        self.sa_tsdr_equal_weight = getattr(config.training, "sa_tsdr_equal_weight", False)
        if self.task == "SB":
            # Element-wise PIT SI-SDR (utils/losses.py).
            self.pit_loss = TwoSpeakerPITSISDR()
            if self.loss_name == "sa_tsdr":
                self.loss_fn = self._sa_tsdr_loss_wrapper
                self.logger.info(
                    f"Loss: SA-tSDR, threshold {self.sa_tsdr_threshold_db:g} dB"
                    f"{', equal-weight sources' if self.sa_tsdr_equal_weight else ''} (utils/losses.py)"
                )
            elif self.loss_name == "pit_sisdr":
                self.loss_fn = self._pit_loss_wrapper
                self.logger.info("Loss: PIT SI-SDR (utils/losses.py TwoSpeakerPITSISDR, fp32)")
            else:
                raise ValueError(f"Unknown training.loss {self.loss_name!r}")
            # The 2-speaker validation sets are always scored with PIT SI-SDR,
            # whatever the training loss, so val_si_sdr(i) stays comparable
            # across runs (every val item has two active speakers).
            self.val_loss_fn = self._pit_loss_wrapper
        else:
            self.pit_loss = None
            self.loss_fn = self._sisdr_loss_wrapper
            self.val_loss_fn = self._sisdr_loss_wrapper

        # Activity patterns are switched on from this epoch (training.
        # activity_patterns_start_epoch); earlier epochs train on plain
        # two-speaker items (see _update_activity_patterns).
        self.activity_patterns_start_epoch = getattr(config.training, "activity_patterns_start_epoch", 1)
        self.epoch_pattern_counts = Counter()

        self._setup_amp(model, device)

        # Best monitored validation value (see monitored_metric).
        self.best_val_sisdr = -float("inf")
        # Per-variant SI-SDRi from the previous epoch (for the delta row in the table).
        self.prev_variant_sisdri = None
        self.current_epoch = 0
        # Linear LR warmup (config.training.warmup_steps, default 0 = disabled).
        # Counts *optimizer* steps, not batches, so it is unaffected by gradient
        # accumulation, and it is persisted in the checkpoint so a --resume
        # partway through warmup continues rather than restarting it.
        self.warmup_steps = int(getattr(config.training, "warmup_steps", 0) or 0)
        self.warmup_target_lr = config.training.lr
        self.global_step = 0
        # Consecutive NaN/Inf batch counter — persists across epoch boundaries,
        # reset by any finite-loss batch. See MAX_CONSECUTIVE_NAN_BATCHES.
        self.consecutive_nan_batches = 0
        # Early-stopping patience counter. Persisted in checkpoints and restored
        # on resume so patience survives a resume.
        self.epochs_without_improvement = 0
        # Set by load_checkpoint: a resumed run may write into its existing
        # checkpoint directory, a fresh one may not (see _check_no_existing_checkpoints).
        self.resumed = False
        # Files of an earlier run that --overwrite will delete once the pre-flight
        # validation has passed (a failure later in training start-up leaves the
        # folder without them; see _check_no_existing_checkpoints).
        self._checkpoints_to_delete = []
        # Set by load_checkpoint for a pre-validation _last.pt: train() validates
        # that epoch before training the next one.
        self.pending_validation = False
        # Fine-tuning parent (init_from_checkpoint), recorded in every checkpoint
        # so its provenance names the run the weights came from. None = scratch.
        self.init_from_info = None
        self.run_start_timestamp = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())

        # Curriculum learning setup
        self.curriculum_schedule = config.training.curriculum_learning
        self.lr_scheduler_enabled = (
            self.curriculum_schedule is None
        )  # Enabled by default if no curriculum

    def _setup_amp(self, model, device):
        """Configure AMP strategy based on model type.

        Mamba models: bf16 autocast, no GradScaler — Mamba CUDA kernels accept
        bf16 activations with float32 weights. GradScaler is unnecessary (bf16
        has the same exponent range as float32) and harmful (grows unbounded
        since the model internally runs float32).

        MossFormer2: bf16 autocast, no GradScaler — its squared-ReLU attention
        overflows fp16's range (max 65504) once activations sharpen. Validation
        already runs fp32 for this reason (see validate()); training hits the same
        overflow at low attn_dropout / higher LR. bf16
        has fp32's exponent range, so the squared activations cannot overflow.

        TF-MossFormer: bf16 autocast, no GradScaler — same overflow profile as
        MossFormer2 (it is the same group's successor architecture): two chained
        multiplicative Conv-Swish gates on top of a masked softmax, so the
        activation magnitudes compound exactly where fp16 runs out of exponent.
        It also does its own STFT and needs fp32 for torch.complex, which the
        model handles internally (see models/tf_mossformer/__init__.py).

        Other models: fp16 autocast + GradScaler — standard mixed precision.
        """
        if not self.use_amp or not str(device).startswith("cuda"):
            self.scaler = None
            self.amp_dtype = None
            return

        # Dispatch on model_type rather than class name: torch.compile wraps the
        # model in OptimizedModule, which would silently defeat a class-name check.
        if self.config.model.model_type in MAMBA_MODELS or (
            self.config.model.model_type in ("mossformer2", "tf_mossformer")
        ):
            self.scaler = None
            self.amp_dtype = torch.bfloat16
        else:
            self.scaler = torch.amp.GradScaler("cuda", init_scale=256)
            self.amp_dtype = torch.float16

    def _apply_lr_warmup(self):
        """Set the LR for the optimizer step about to be taken (linear warmup).

        Step k (0-based) runs at ``lr * (k + 1) / warmup_steps``, so the first
        step is ~0 and step ``warmup_steps - 1`` is the full configured LR. Once
        ``global_step >= warmup_steps`` this writes nothing ever again and
        ReduceLROnPlateau owns the LR, exactly as before this knob existed.
        With ``warmup_steps == 0`` (the default) it returns immediately, so no
        LR is ever written by warmup.
        """
        if self.warmup_steps <= 0 or self.global_step >= self.warmup_steps:
            return
        scale = (self.global_step + 1) / self.warmup_steps
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.warmup_target_lr * scale

    def _get_curriculum_variants(self, epoch):
        """Get allowed variants for current epoch from curriculum schedule.

        If no schedule for this epoch, returns most recent schedule's variants.
        """
        if not self.curriculum_schedule:
            return None

        # Find the most recent curriculum entry for this epoch
        current_variants = None
        for entry in self.curriculum_schedule:
            if entry["epoch"] <= epoch:
                current_variants = entry.get("variants")
            else:
                break

        return current_variants

    def _should_enable_lr_scheduler(self, epoch):
        """Check if LR scheduler should be enabled at this epoch."""
        if not self.curriculum_schedule:
            return True  # Always enabled if no curriculum

        for entry in self.curriculum_schedule:
            if entry["epoch"] <= epoch and entry.get("lr_scheduler") == "start":
                return True

        return False

    def _update_training_variants(self, epoch):
        """Update training dataset's allowed_variants based on curriculum schedule.

        Caution: this mutates ``train_loader.dataset`` *in place*.
        With the default ``persistent_workers=False`` the workers are re-forked
        every epoch and pick up the new ``allowed_variants``; if anyone ever sets
        ``persistent_workers=True`` (see the note at the DataLoader site in
        training/setup.py) the workers keep their stage-0 fork and every epoch
        silently trains on the stage-0 variant set. Keep persistent_workers off
        whenever a curriculum is configured.
        """
        if not self.curriculum_schedule:
            return  # No curriculum learning

        variants = self._get_curriculum_variants(epoch)
        if variants is not None and (
            self.current_epoch == 1
            or self.train_loader.dataset.allowed_variants != variants
        ):
            self.train_loader.dataset.allowed_variants = variants
            self.logger.info(f"Training variants set to: {variants}")

        # Check if we should enable LR scheduler at this epoch
        if not self.lr_scheduler_enabled and self._should_enable_lr_scheduler(epoch):
            self.lr_scheduler_enabled = True
            self.logger.info("Learning rate scheduler enabled")

    def _compute_sisdri(self, mix, clean, estimates) -> float:
        """SI-SDRi for the batch, via the shared ``compute_sisdr_and_sisdri``.

        Keeps this in lockstep with evaluate.py: the SI-SDRi
        mixture-baseline logic lives in one place. Only SI-SDRi is used here —
        the batch SI-SDR the caller reports comes from the loss, which equals
        the helper's SI-SDR in the fp32 validation path (validation runs without
        autocast); under AMP training the two agree to within float noise.
        (Under the SA-tSDR loss train_epoch uses
        ``compute_active_slot_sisdr_and_sisdri`` instead.)
        """
        _, sisdri, _ = compute_sisdr_and_sisdri(
            estimates,
            clean,
            mix,
            self.task,
            self.si_sdr_metric,
            pit_loss=self.pit_loss,
        )
        return sisdri

    # Loss wrappers share one signature: (estimates, targets, mix) ->
    # (loss, batch SI-SDR in dB or None when undefined, aux). ``aux`` is the
    # SA-tSDR result (for the active-slot SI-SDRi) or None.
    def _sisdr_loss_wrapper(self, estimates, targets, mix=None):
        """Compute SI-SDR loss for ES/EB tasks."""
        sisdr = self.si_sdr_metric(estimates, targets)
        return -sisdr, sisdr.item(), None

    def _pit_loss_wrapper(self, estimates, targets, mix=None):
        """Compute PIT-SI-SDR loss for SB task.

        TwoSpeakerPITSISDR computes in float32 with autocast off, like SA-tSDR.
        Its gradients match the PIT wrapper it replaced to cosine 1.0."""
        loss = self.pit_loss(estimates, targets)
        # Loss is negative SI-SDR averaged over batch
        sisdr = -loss.item()
        return loss, sisdr, None

    def _sa_tsdr_loss_wrapper(self, estimates, targets, mix):
        """SA-tSDR loss for SB with activity patterns (utils/losses.py).

        The reported SI-SDR is the mean over ACTIVE target slots (a silent slot
        has none) and None on a batch without any active slot.
        """
        result = sa_tsdr_loss(
            estimates, targets, mix, threshold_db=self.sa_tsdr_threshold_db, equal_weight=self.sa_tsdr_equal_weight
        )
        active = result.active
        sisdr = result.si_sdr[active].mean().item() if bool(active.any()) else None
        return result.loss, sisdr, result

    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint to resume training.

        Handles both compiled and non-compiled models by unwrapping
        torch.compile() wrapper if needed.
        """
        # map_location must be "cpu", not self.device: torch.load(map_location="cuda")
        # puts Adam's per-param `step` counters on the GPU, and load_state_dict
        # leaves them there (it only re-homes `step` for capturable/fused
        # optimizers). CUDA step tensors force a GPU->CPU sync per parameter on
        # every optimizer.step(), which made resumed training runs on our CUDA
        # GPUs 7-25% slower per step than fresh ones. Loading on CPU keeps `step` on CPU;
        # load_state_dict still moves exp_avg/exp_avg_sq to the param device.
        checkpoint = load_model_from_checkpoint(checkpoint_path, self.model, "cpu")

        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # Load best_val_sisdr BEFORE the scheduler block: the
        # legacy-checkpoint branch below seeds scheduler.best from it, so it must
        # already hold the checkpoint's real best — not the -inf placeholder set
        # in __init__ — or the first post-resume epoch always looks like an
        # improvement (the exact bug the legacy branch's comment claims to fix).
        self.current_epoch = checkpoint["epoch"] + 1  # Resume from next epoch
        self.best_val_sisdr = checkpoint.get(
            "best_val_sisdr", checkpoint.get("val_sisdr", DEFAULT_SISDR_FALLBACK)
        )

        # Load scheduler state if available
        if self.scheduler is not None:
             if "scheduler_state_dict" in checkpoint:
                self.logger.info("Loading scheduler state from checkpoint")
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
             else:
                # Legacy checkpoint: manually set 'best' so it doesn't start from scratch
                # This prevents it from thinking the first epoch after resume is the new best
                self.logger.info("Legacy checkpoint detected: Manually initializing scheduler 'best'")
                self.scheduler.best = self.best_val_sisdr

        self._resolve_resume_lr(checkpoint)

        # Restore GradScaler state for fp16 models. Tolerate its
        # absence in old checkpoints — those resume at the default init_scale.
        if self.scaler is not None and "scaler_state_dict" in checkpoint:
            self.logger.info("Loading GradScaler state from checkpoint")
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        # Restore early-stopping patience; missing in old
        # checkpoints → default 0 (as if resuming right after an improvement).
        self.epochs_without_improvement = checkpoint.get("epochs_without_improvement", 0)

        # Optimizer-step counter for LR warmup; missing in checkpoints written
        # before warm-up existed -> 0. Those runs had no warmup, so restarting
        # at 0 only matters if warmup is newly enabled on a resume (which would
        # be a new recipe).
        self.global_step = checkpoint.get("global_step", 0)

        # Keep the fine-tuning parent across a resume of a fine-tuned run.
        self.init_from_info = checkpoint.get("init_from")
        self.resumed = True

        self.logger.info(
            f"Loaded the checkpoint of epoch {checkpoint['epoch'] + 1} "
            f"(best {self.monitored_metric()[1]}: {self.best_val_sisdr:.2f} dB), "
            f"continuing with epoch {self.current_epoch + 1}"
        )
        if checkpoint.get("validated") is False:
            self.pending_validation = True
            self.logger.warning(
                f"{checkpoint_path} is a pre-validation checkpoint: epoch "
                f"{self.current_epoch} was trained but never validated; it is validated "
                f"first, then training continues with epoch {self.current_epoch + 1}"
            )

    def _resolve_resume_lr(self, checkpoint: dict):
        """Decide the learning rate a resumed run continues at.

        The optimizer state holds the LR the run had reached (after warm-up and
        any plateau cuts), and the run continues at it. It is replaced by
        ``training.lr`` only when that differs from the ``training.lr`` in the
        checkpoint's own config, i.e. when the user asked for another LR; the
        scheduler's record of the current LR is then set to the same value, and
        its plateau state (best value, bad-epoch count) is kept. A checkpoint
        without a config keeps its LR.
        """
        current_lr = self.optimizer.param_groups[0]["lr"]
        requested_lr = self.config.training.lr
        checkpoint_config_lr = ((checkpoint.get("config") or {}).get("training") or {}).get("lr")
        if checkpoint_config_lr is None or requested_lr == checkpoint_config_lr:
            self.logger.info(
                f"Resuming at the checkpoint's LR {current_lr:.2e} "
                f"(training.lr {requested_lr:.2e} is the run's own)"
            )
            return
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = requested_lr
        if self.scheduler is not None:
            scheduler_state = self.scheduler.state_dict()
            scheduler_state["_last_lr"] = [group["lr"] for group in self.optimizer.param_groups]
            self.scheduler.load_state_dict(scheduler_state)
        self.logger.warning(
            f"training.lr is {requested_lr:.2e}, the checkpoint's run used {checkpoint_config_lr:.2e}: "
            f"LR reset from {current_lr:.2e} to {requested_lr:.2e} (plateau-scheduler state kept)"
        )

    def init_from_checkpoint(self, checkpoint_path: str):
        """Initialise the model weights from a checkpoint (fine-tuning start).

        Unlike load_checkpoint (--resume) only the model weights are taken, and
        strictly: optimizer, scheduler, GradScaler, warmup step counter, epoch,
        best score and early-stopping patience all stay at their fresh values,
        and the caller starts a new W&B run. The source path, epoch and score
        are recorded in every checkpoint of this run (``init_from``).
        """
        # CPU load for the same reason as in load_checkpoint; load_state_dict
        # copies the tensors onto the model's device.
        checkpoint = load_checkpoint_file(checkpoint_path, "cpu")
        # normalize_state_dict strips a torch.compile "_orig_mod." prefix (and
        # renames legacy SepFormer keys); unwrap_compiled_model handles a
        # compiled model on this side.
        state_dict = normalize_state_dict(
            self.config.model.model_type, checkpoint["model_state_dict"]
        )
        unwrap_compiled_model(self.model).load_state_dict(state_dict, strict=True)

        source_score = checkpoint.get(
            "best_val_sisdr", checkpoint.get("val_sisdr", DEFAULT_SISDR_FALLBACK)
        )
        self.init_from_info = {
            "path": str(checkpoint_path),
            "epoch": checkpoint.get("epoch"),
            "best_val_sisdr": source_score,
        }
        self.logger.info(
            f"Initialised model weights from {checkpoint_path} "
            f"(source epoch {checkpoint.get('epoch')}, best val score {source_score:.2f} dB); "
            "optimizer, scheduler and counters start fresh"
        )

    def _get_run_name(self) -> str:
        """Determine run name from wandb or config."""
        # Use wandb run name if available
        if (
            self.wandb_logger
            and self.wandb_logger.enabled
            and self.wandb_logger.run
            and self.wandb_logger.run.name
        ):
            return self.wandb_logger.run.name

        # Fall back to experiment_name from config
        experiment_name = getattr(self.config.training, 'experiment_name', None)
        if not experiment_name and self.config.training.wandb_run_name:
            experiment_name = self.config.training.wandb_run_name

        if experiment_name:
            return experiment_name

        # Default: use timestamp from training start
        return f"run_{self.run_start_timestamp}"

    def _checkpoint_dir(self, save_dir, run_name: str) -> Path:
        """Checkpoint directory of a run: {save_dir}/{model_type}/{task}/{run_name}/.

        run_name comes from _get_run_name() (W&B run name, else the configured
        name, else a timestamp). Shared by _create_checkpoint_paths and the
        overwrite guard so both always look at the same directory.
        """
        return Path(save_dir) / self.config.model.model_type / self.config.data.task / run_name

    def _check_no_existing_checkpoints(self, save_dir, overwrite_existing: bool = False):
        """Refuse to start a fresh run in a directory that already holds checkpoints.

        A fresh run with the name of an earlier one would silently overwrite
        its *_best.pt at the first improvement, and leave its other epoch files
        mixed with the new run's. Resumed runs (load_checkpoint) are exempt:
        writing into their own directory is the point. A run folder holding only
        checkpoints of another model or task (none matching this run's own
        ``{model_type}_{task}_*.pt``) is refused too: none of them is this run's
        to delete, so the run name belongs to that other run.

        With ``overwrite_existing`` (train.py --overwrite) the earlier run's
        own files -- ``{model_type}_{task}_*.pt`` and, when at least one of
        those exists, leftover ``{model_type}_{task}_*.pt.tmp`` beside them,
        nothing else -- are *scheduled* for deletion, and the run folder must be
        a direct subfolder of ``{save_dir}/{model_type}/{task}`` that is not
        itself a symlink (a run name that is absolute or contains a separator
        or ``..`` is refused). The scheduled files are deleted by
        ``_delete_earlier_checkpoints`` once the pre-flight validation has
        passed and before training starts, so a launch that fails during
        training start-up (a missing training file, a compile failure, an
        out-of-memory on the first batch) leaves the folder without them.
        """
        self._checkpoints_to_delete = []
        if self.resumed:
            return
        run_dir = self._checkpoint_dir(save_dir, self._get_run_name())
        if overwrite_existing:
            expected_parent = (Path(save_dir) / self.config.model.model_type
                               / self.config.data.task).resolve()
            run_name = self._get_run_name()
            if (run_dir.is_symlink()
                    or run_dir.resolve().parent != expected_parent
                    or run_dir.name != run_name):
                raise ExistingCheckpointError(
                    f"--overwrite: the run folder {run_dir} is not a direct subfolder of "
                    f"{expected_parent} (check the run name {run_name!r} for an absolute "
                    "path, a separator or '..'; a symlinked run folder is refused as well, "
                    "since its files belong to the folder it points to); refusing to "
                    "delete anything."
                )
        existing = sorted(run_dir.glob("*.pt")) if run_dir.is_dir() else []
        if not existing:
            return
        prefix = f"{self.config.model.model_type}_{self.config.data.task}_"
        names = ", ".join(p.name for p in existing)
        if not [p for p in existing if p.name.startswith(prefix)]:
            raise ExistingCheckpointError(
                f"Checkpoint directory {run_dir} already contains {names}, none of them "
                f"this run's own {prefix}*.pt files: the folder belongs to another "
                "model's or task's run. Choose another run name, or --resume that run; "
                "--overwrite deletes only this run's own files, so it would leave these."
            )
        if not overwrite_existing:
            raise ExistingCheckpointError(
                f"Checkpoint directory {run_dir} already contains {names}. A new run "
                "would overwrite them: choose another wandb_run_name, continue that run "
                "with --resume, or pass --overwrite to delete this run's own "
                f"{prefix}*.pt files of the earlier run (other files in the folder stay) "
                "and start afresh."
            )
        self._checkpoints_to_delete = sorted(
            path
            for pattern in (f"{prefix}*.pt", f"{prefix}*.pt.tmp")
            for path in run_dir.glob(pattern)
            if path.is_file() or path.is_symlink()
        )

    def _delete_earlier_checkpoints(self):
        """Delete the files scheduled by _check_no_existing_checkpoints (--overwrite)."""
        if not self._checkpoints_to_delete:
            return
        names = ", ".join(p.name for p in self._checkpoints_to_delete)
        self.logger.warning(
            f"--overwrite: deleting the earlier run's checkpoints in "
            f"{self._checkpoints_to_delete[0].parent}: {names}"
        )
        for path in self._checkpoints_to_delete:
            path.unlink(missing_ok=True)
        self._checkpoints_to_delete = []

    def _create_checkpoint_paths(self, save_dir: str, run_name: str, epoch: int) -> tuple[Path, Path]:
        """Create checkpoint directory structure and return file paths.

        Args:
            save_dir: Base directory for checkpoints.
            run_name: Name for this training run.
            epoch: Current epoch number.

        Returns:
            Tuple of (checkpoint_path, config_path).
        """
        model_name = self.config.model.model_type
        task = self.config.data.task
        checkpoint_dir = self._checkpoint_dir(save_dir, run_name)
        ensure_dir(checkpoint_dir)

        # Checkpoint file logic
        if self.config.training.save_all_checkpoints:
             # Keep distinct filenames for every improvement
             checkpoint_filename = f"{model_name}_{task}_epoch{epoch+1}.pt"
        else:
             # Overwrite single best file
             checkpoint_filename = f"{model_name}_{task}_best.pt"

        checkpoint_path = checkpoint_dir / checkpoint_filename
        config_path = checkpoint_dir / "config.yaml"

        return checkpoint_path, config_path

    def _serialize_checkpoint_data(self, epoch: int, val_sisdr: Optional[float]) -> dict:
        """Prepare checkpoint data for saving.

        Args:
            epoch: Current training epoch.
            val_sisdr: Validation SI-SDR score, or None for the pre-validation
                ``_last.pt`` checkpoint (the epoch has not been validated yet).

        Returns:
            Dictionary containing all checkpoint data.
        """
        config_dict = {
            "model": dataclass_to_dict(self.config.model),
            "data": dataclass_to_dict(self.config.data),
            "training": dataclass_to_dict(self.config.training),
        }

        # Get state dict from unwrapped model if using torch.compile
        model_to_save = unwrap_compiled_model(self.model)

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model_to_save.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_sisdr": val_sisdr,
            # Which metric val_sisdr / best_val_sisdr hold (see monitored_metric),
            # and the variant subset it is averaged over (None = all validated
            # variants, or plain validation). Absent from older checkpoints.
            "val_metric": self.monitored_metric()[0],
            "monitor_variants": (
                list(self.config.training.monitor_variants)
                if self.per_variant_mode and getattr(self.config.training, "monitor_variants", None)
                else None
            ),
            # Persist best + patience explicitly. load_checkpoint
            # prefers this key; old checkpoints (lacking it) fall back cleanly.
            # max() keeps the invariant local: the train loop saves only on
            # improvement (best == val_sisdr there), but a direct _save_checkpoint
            # call must still record this checkpoint's own score as the best.
            "best_val_sisdr": (
                self.best_val_sisdr if val_sisdr is None else max(self.best_val_sisdr, val_sisdr)
            ),
            # False only in the pre-validation _last.pt (see _save_last_checkpoint).
            "validated": val_sisdr is not None,
            "epochs_without_improvement": self.epochs_without_improvement,
            # Optimizer-step counter, so a --resume partway through an LR warmup
            # continues it instead of restarting from ~0 (no-op when warmup is off).
            "global_step": self.global_step,
            "config": config_dict,
        }

        # Fine-tuning parent (init_from_checkpoint): path, epoch and score of
        # the checkpoint the weights started from. Absent for scratch runs.
        if self.init_from_info is not None:
            checkpoint["init_from"] = self.init_from_info

        # Save scheduler state if available
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        # Save GradScaler state so fp16 models resume at the right loss scale
        # rather than the default init_scale.
        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        # Run provenance: git/env/GPU that produced this run.
        if self.provenance is not None:
            checkpoint["provenance"] = self.provenance

        # W&B run id so a later --resume can reconnect to the same run instead of
        # orphaning a fresh one.
        wandb_run_id = self._wandb_run_id()
        if wandb_run_id is not None:
            checkpoint["wandb_run_id"] = wandb_run_id

        return checkpoint

    def monitored_metric(self) -> tuple:
        """``(key, label)`` of the validation value this run monitors: the value
        stored as ``val_sisdr`` / ``best_val_sisdr`` in its checkpoints and the
        one LR plateau, early stopping and the best checkpoint follow.

        ``key`` is stored in every checkpoint as ``val_metric``:
          ``si_sdr``                      plain validation (SI-SDR, not SI-SDRi)
          ``si_sdri_mean_over_variants``  per-variant validation, mean SI-SDRi
                                          over every validated variant
          ``si_sdri_variant_<V>``         training.monitor_variants: [V]
          ``si_sdri_mean_over_<V1>_<V2>`` training.monitor_variants, in its order
        ``label`` is the same in words, for log lines.
        """
        if not self.per_variant_mode:
            return "si_sdr", "SI-SDR"
        monitor_variants = getattr(self.config.training, "monitor_variants", None)
        if not monitor_variants:
            return "si_sdri_mean_over_variants", "avg SI-SDRi"
        if len(monitor_variants) == 1:
            return f"si_sdri_variant_{monitor_variants[0]}", f"SI-SDRi on {monitor_variants[0]}"
        return (
            "si_sdri_mean_over_" + "_".join(monitor_variants),
            f"avg SI-SDRi over {', '.join(monitor_variants)}",
        )

    def _wandb_run_id(self) -> Optional[str]:
        """Return the active W&B run id, or None when W&B is disabled/unavailable."""
        wl = self.wandb_logger
        if wl and getattr(wl, "enabled", False) and getattr(wl, "run", None) is not None:
            return getattr(wl.run, "id", None)
        return None

    def _save_last_checkpoint(self, epoch: int, save_dir: str):
        """Save the full training state right after the training pass, BEFORE validation.

        Written to ``{model}_{task}_last.pt`` (overwritten every epoch) and
        resumable with --resume like the best checkpoint. Exists because a
        validation pass has been seen to hang in a CUDA synchronize with the GPU
        idle; a wedged CUDA context cannot be recovered or read from, so without
        this file everything since the last best checkpoint (a whole training
        epoch) would be lost. With it a hang costs only the validation pass.

        The checkpoint is marked ``validated: False``. Resuming from it validates
        that epoch first (its W&B row, scheduler step, early-stopping update and
        per-epoch checkpoint), then trains the next one. best_val_sisdr and the
        patience counter stored in it are those from before the epoch.
        """
        checkpoint_dir = self._checkpoint_dir(save_dir, self._get_run_name())
        ensure_dir(checkpoint_dir)
        model_name = self.config.model.model_type
        task = self.config.data.task
        last_path = checkpoint_dir / f"{model_name}_{task}_last.pt"

        _atomic_torch_save(self._serialize_checkpoint_data(epoch, val_sisdr=None), last_path)
        self.logger.info(f"Saved pre-validation checkpoint (epoch {epoch + 1}) to: {last_path}")

    def _save_epoch_checkpoint(self, epoch: int, val_sisdr: float, save_dir: str):
        """Write this epoch's checkpoint as ``{model}_{task}_epoch{N}.pt`` whether or
        not it improved (training.save_every_epoch), for selection after the run
        on metrics that are logged but not monitored (val_css). Independent of
        the best-checkpoint files."""
        checkpoint_dir = self._checkpoint_dir(save_dir, self._get_run_name())
        ensure_dir(checkpoint_dir)
        path = checkpoint_dir / f"{self.config.model.model_type}_{self.config.data.task}_epoch{epoch + 1}.pt"
        _atomic_torch_save(self._serialize_checkpoint_data(epoch, val_sisdr), path)
        self.logger.info(f"Saved epoch checkpoint to: {path}")

    def _save_checkpoint(self, epoch: int, val_sisdr: float, save_dir: str):
        """Save model checkpoint with best validation SI-SDR."""
        # Determine run name and create directory structure
        run_name = self._get_run_name()
        checkpoint_path, config_path = self._create_checkpoint_paths(save_dir, run_name, epoch)

        # Prepare checkpoint data
        checkpoint_data = self._serialize_checkpoint_data(epoch, val_sisdr)

        # Save checkpoint file
        _atomic_torch_save(checkpoint_data, checkpoint_path)

        # Save config as YAML for easy viewing
        with open(config_path, 'w') as f:
            yaml.dump(checkpoint_data["config"], f, default_flow_style=False, sort_keys=False)

        # Write a human-readable run manifest next to config.yaml.
        if self.provenance is not None:
            manifest_path = config_path.parent / "run_manifest.yaml"
            with open(manifest_path, "w") as f:
                yaml.dump(self.provenance, f, default_flow_style=False, sort_keys=False)

        # Log checkpoint save
        self.logger.info(
            f"Saved best model ({self.monitored_metric()[1]}: {val_sisdr:.2f} dB) to: {checkpoint_path}"
        )
        self.logger.info(f"  Run name: {run_name}")

        # best_val_sisdr is logged with the epoch's metrics in _validate_and_record.
        if self.wandb_logger:
            self.wandb_logger.log_model(str(checkpoint_path))

    def _optimizer_step(self):
        """One optimizer step on the accumulated gradients: LR warm-up, gradient
        clipping, step (through the GradScaler for fp16), zero_grad, step count."""
        self._apply_lr_warmup()
        if self.scaler:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.config.training.grad_clip_norm,
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.config.training.grad_clip_norm,
            )
            self.optimizer.step()

        self.optimizer.zero_grad()
        self.global_step += 1

    def train_epoch(self) -> tuple:
        """Train for one epoch; return (avg SI-SDR, avg SI-SDRi).

        Both are None when no item of the epoch had an active target slot
        (possible only with activity patterns: an epoch of 'none' items)."""
        self.model.train()
        total_sisdr = 0
        total_sisdri = 0
        total_samples = 0
        finite_batches = 0
        # True once a finite micro-batch of the current accumulation window has
        # put gradients in place; the window steps at its end only then.
        window_has_grad = False

        # Gradient accumulation setup
        accum_steps = getattr(self.config.training, 'grad_accumulation_steps', 1)
        num_batches = len(self.train_loader)

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.current_epoch}",
            unit="batch",
            leave=True,
            ncols=100,
        )

        self.epoch_pattern_counts = Counter()
        for batch_idx, batch in enumerate(pbar):
            mix = batch["mix"].to(self.device)
            clean = batch["clean"].to(self.device)
            if "activity_pattern" in batch:
                self.epoch_pattern_counts.update(batch["activity_pattern"])

            if self.use_amp:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    mix_input = mix.unsqueeze(1)
                    estimates = self.model(mix_input)
                    estimates, clean, mix = trim_to_common_length(estimates, clean, mix)
                    loss, sisdr_value, sa_result = self.loss_fn(estimates, clean, mix)
            else:
                mix_input = mix.unsqueeze(1)
                estimates = self.model(mix_input)
                estimates, clean, mix = trim_to_common_length(estimates, clean, mix)
                loss, sisdr_value, sa_result = self.loss_fn(estimates, clean, mix)

            # Scale loss for gradient accumulation. Divide by the actual number
            # of micro-batches in THIS window, not the nominal accum_steps, so the
            # final short "tail" window isn't under-weighted. For full windows
            # window_size == accum_steps; for accum_steps == 1 it is always 1,
            # so default runs are unaffected.
            if accum_steps > 1:
                window_start = (batch_idx // accum_steps) * accum_steps
                window_size = min(accum_steps, num_batches - window_start)
                loss = loss / window_size

            # The window's last micro-batch (or the epoch's last batch) steps
            # the optimizer, whether or not that batch itself was finite.
            is_window_end = (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == num_batches

            if torch.isnan(loss) or torch.isinf(loss):
                self.consecutive_nan_batches += 1
                self.logger.warning(
                    f"NaN/Inf detected at batch {batch_idx}, skipping batch"
                )
                self.logger.warning(f"  Loss: {loss.item()}, SI-SDR: {sisdr_value}")
                # Do NOT zero_grad here: the NaN is caught BEFORE
                # backward(), so this batch contributed no gradient, while the
                # current accumulation window may already hold valid gradients
                # from earlier micro-batches. Zeroing would silently discard them.
                # The window still steps at its end, also when this NaN batch is
                # that end (below), so two windows are never merged into one step.
                # Free the computation graph and intermediate tensors before
                # calling empty_cache — otherwise they keep GPU memory pinned.
                # sa_result holds the SA-tSDR loss tensor, i.e. the graph, too.
                del loss, estimates, mix_input, mix, clean, sa_result
                torch.cuda.empty_cache()
                if self.consecutive_nan_batches >= MAX_CONSECUTIVE_NAN_BATCHES:
                    raise ConsecutiveNaNError(
                        f"{self.consecutive_nan_batches} consecutive NaN/Inf batches "
                        f"(epoch {self.current_epoch}, last batch {batch_idx}) — "
                        "model state is unrecoverable, aborting run"
                    )
                if is_window_end and window_has_grad:
                    self._optimizer_step()
                    window_has_grad = False
                continue
            self.consecutive_nan_batches = 0
            finite_batches += 1

            if self.scaler:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            window_has_grad = True

            # Only step optimizer every accum_steps batches (or at end of epoch)
            if is_window_end:
                self._optimizer_step()
                window_has_grad = False

            # Epoch means are means over items. Under SA-tSDR an item counts
            # with the mean over its active target slots, and an item without
            # an active speaker (the 'none' pattern) has no SI-SDR: it trained
            # (its loss is the silence penalty) but enters no metric mean.
            if sa_result is not None:
                sisdr_value, sisdri_value, n_items = compute_active_slot_sisdr_and_sisdri(
                    sa_result, clean, mix, self.si_sdr_metric
                )
            else:
                sisdri_value = self._compute_sisdri(mix, clean, estimates)
                n_items = len(mix)
            if n_items:
                total_sisdr += sisdr_value * n_items
                total_sisdri += sisdri_value * n_items
                total_samples += n_items

                pbar.set_postfix(
                    {
                        "SI-SDR": f"{sisdr_value:.2f}",
                        "SI-SDRi": f"{sisdri_value:.2f}",
                        "LR": f'{self.optimizer.param_groups[0]["lr"]:.2e}',
                    }
                )

        # Every window steps at its end, so no gradient should be left over;
        # kept as a guard so nothing can leak into the next epoch.
        self.optimizer.zero_grad()

        # A fully-NaN epoch skips every batch; without this check the averages
        # below would die with a bare ZeroDivisionError. Reachable when an epoch
        # has fewer batches than MAX_CONSECUTIVE_NAN_BATCHES.
        if finite_batches == 0:
            raise ConsecutiveNaNError(
                f"epoch {self.current_epoch}: every training batch was NaN/Inf "
                "and skipped — model state is unrecoverable, aborting run"
            )

        if self.epoch_pattern_counts and set(self.epoch_pattern_counts) != {"both_full"}:
            n_items = sum(self.epoch_pattern_counts.values())
            shares = ", ".join(
                f"{name} {100 * count / n_items:.1f}%" for name, count in sorted(self.epoch_pattern_counts.items())
            )
            self.logger.info(f"Activity patterns this epoch: {shares}")

        if total_samples == 0:
            # Every batch trained (finite loss), but none had an active target
            # slot, so there is no SI-SDR to average.
            self.logger.warning(
                f"epoch {self.current_epoch}: no training item had an active speaker; "
                "train SI-SDR / SI-SDRi are undefined for this epoch"
            )
            return None, None
        avg_sisdr = total_sisdr / total_samples
        avg_sisdri = total_sisdri / total_samples
        return avg_sisdr, avg_sisdri

    def _preflight_validation(self):
        """Run the validation forward once, on one batch per validation loader,
        before the first training epoch.

        Validation calls the model in eval mode, under no_grad and in fp32, so
        under torch.compile it is a *second* graph, compiled at the end of
        epoch 1 -- and a compile failure there would surface only after a
        full training epoch with nothing checkpointed yet (with torch 2.11,
        Inductor fails on TF-MossFormer's eval graph at 16 kHz, after a training
        epoch of hours). Making the same call up front costs seconds, compiles the
        eval graph, and fetches the first batch of every validation loader, so
        a broken corpus path fails here as well. No metrics are computed and
        nothing is logged to W&B.
        """
        loaders = dict(
            self.per_variant_val_loaders
            if self.per_variant_mode
            else {"val": self.val_loader}
        )
        if self.css_val_loader is not None:
            loaders["val_css"] = self.css_val_loader
        self.model.eval()
        start = time.time()
        with torch.no_grad():
            for loader in loaders.values():
                batch = next(iter(loader))
                mix = batch["mix"].to(self.device)
                # Same call as validate() / validate_per_variant().
                self.model(mix.unsqueeze(1))
        self.logger.info(
            f"Pre-flight validation forward OK on one batch from each of "
            f"{len(loaders)} validation loader(s) ({time.time() - start:.1f}s)"
        )

    def validate(self) -> tuple:
        """Run validation; return (avg SI-SDR, avg SI-SDRi)."""
        self.model.eval()
        total_sisdr = 0
        total_sisdri = 0
        total_samples = 0

        pbar = tqdm(
            self.val_loader,
            desc="Validation",
            unit="batch",
            leave=False,
            ncols=100,
        )

        with torch.no_grad():
            for batch in pbar:
                mix = batch["mix"].to(self.device)
                clean = batch["clean"].to(self.device)

                # Validation always runs in fp32 (no autocast), matching evaluate.py.
                # Under fp16 autocast, MossFormer2's squared-ReLU attention can
                # overflow in eval mode once the model sharpens, producing NaN val
                # SI-SDR; the fp32 forward avoids it. Training precision is unchanged.
                mix_input = mix.unsqueeze(1)
                estimates = self.model(mix_input)
                estimates, clean, mix = trim_to_common_length(estimates, clean, mix)
                # Scored with PIT SI-SDR whatever the training loss (val_loss_fn).
                _, sisdr_value, _ = self.val_loss_fn(estimates, clean, mix)
                # Weight by actual batch size for correct averaging
                batch_size = len(mix)
                sisdri_value = self._compute_sisdri(mix, clean, estimates)
                total_sisdr += sisdr_value * batch_size
                total_sisdri += sisdri_value * batch_size
                total_samples += batch_size
                pbar.set_postfix({
                    "SI-SDR": f"{sisdr_value:.2f}",
                    "SI-SDRi": f"{sisdri_value:.2f}",
                })

        avg_sisdr = total_sisdr / total_samples
        avg_sisdri = total_sisdri / total_samples
        return avg_sisdr, avg_sisdri

    def validate_per_variant(self) -> dict:
        """Run validation once per MM-IPC variant.

        Returns {variant: {"si_sdr": float, "si_sdri": float}}. The per-variant
        loaders each force a specific MM-IPC variant via allowed_variants=[v],
        so every val sample is re-rendered once per variant.
        """
        self.model.eval()
        results = {}

        with torch.no_grad():
            for variant, loader in self.per_variant_val_loaders.items():
                total_sisdr = 0.0
                total_sisdri = 0.0
                total_samples = 0

                pbar = tqdm(
                    loader,
                    desc=f"Val [{variant}]",
                    unit="batch",
                    leave=False,
                    ncols=100,
                )

                for batch in pbar:
                    mix = batch["mix"]
                    batch_size = len(mix)

                    # fp32 forward (see validate()): avoids fp16 overflow in eval.
                    # Metrics run on CPU, like validate_css: on one of the
                    # machines that trained the paper's models (a 10 GB desktop
                    # GPU under WSL2) the GPU-side PIT/metric ops here hung the
                    # process in cuStreamSynchronize about once per 4,400
                    # validation batches, while CPU-metric validation in the same
                    # process never did. Same
                    # numbers either way.
                    estimates = self.model(mix.to(self.device).unsqueeze(1)).float().cpu()

                    # Same helper as validate() and evaluate.py (trims to the
                    # common length, PIT for SB, mixture baseline for SI-SDRi).
                    si_sdr, si_sdri, _ = compute_sisdr_and_sisdri(
                        estimates,
                        batch["clean"],
                        mix,
                        self.task,
                        self.cpu_si_sdr_metric,
                        pit_loss=self.pit_loss,
                    )

                    total_sisdr += si_sdr * batch_size
                    total_sisdri += si_sdri * batch_size
                    total_samples += batch_size
                    pbar.set_postfix({
                        "SI-SDR": f"{si_sdr:.2f}",
                        "SI-SDRi": f"{si_sdri:.2f}",
                    })

                results[variant] = {
                    "si_sdr": total_sisdr / total_samples,
                    "si_sdri": total_sisdri / total_samples,
                }

        return results

    def validate_css(self) -> dict:
        """Validate on the fixed-geometry pattern set (datasets/css_validation.py).

        Same regime as the other validators (eval mode, no_grad, fp32). Each
        item is read on its core with utils/css_metrics.py and the per-condition
        and headline figures are returned flat (logged as ``val_css_<key>``):
        ``kept_ovl`` (both voices kept on cores >= 0.5 s), ``split_lone``,
        ``split_single``, ``level_err_abs_med`` (dB; the quantity SI-SDR cannot
        see) and ``none_out_rel_mix_db``, plus ``<condition>_<metric>``. Items
        whose core activity does not match their condition, and no-speaker
        items with a silent mixture, are left out of those figures and counted
        (``<condition>_n_excluded``, ``<headline>_n_excluded``). Reported only:
        nothing here feeds the monitored value.
        """
        self.model.eval()
        sample_rate = self.config.data.sample_rate
        records = []
        with torch.no_grad():
            for batch in tqdm(
                self.css_val_loader,
                desc="Val [css]",
                unit="batch",
                leave=False,
                ncols=100,
            ):
                mix = batch["mix"].to(self.device)
                estimates = self.model(mix.unsqueeze(1)).float().cpu()
                for b in range(len(mix)):
                    rec = css_item_metrics(
                        estimates[b], batch["clean"][b], batch["mix"][b],
                        batch["core"][b], sample_rate, batch["n_active"][b],
                        condition=batch["condition"][b],
                    )
                    records.append((batch["condition"][b], rec))
        return aggregate_css_metrics(records)

    def _update_activity_patterns(self, epoch):
        """Enable the training set's activity patterns from
        ``training.activity_patterns_start_epoch`` on (warm-up epochs before it
        train on plain two-speaker items). Same in-place mutation and the same
        persistent_workers caveat as _update_training_variants."""
        dataset = self.train_loader.dataset
        if not getattr(dataset, "activity_patterns", None):
            return
        enabled = epoch >= self.activity_patterns_start_epoch
        if dataset.patterns_enabled != enabled or epoch == 1:
            dataset.patterns_enabled = enabled
            self.logger.info(
                "Activity patterns " + ("ENABLED: " + ", ".join(f"{k} {v:g}" for k, v in dataset.activity_patterns.items())
                                        if enabled else f"off until epoch {self.activity_patterns_start_epoch} (two-speaker warm-up)")
            )

    def _seed_epoch_stream(self, epoch):
        """Re-seed the training shuffle + augmentation stream from (seed, epoch).

        The train loader's generator is seeded once at process start, so without
        this every resumed process would replay the stream of a run's first
        epoch: a run resumed many times would train most of its epochs on one
        identical order, MM-IPC variant and activity-pattern draw. Seeding per
        epoch gives a resumed run the stream an uninterrupted one would draw at
        that epoch. Workers derive their ``random`` seed from this generator
        (training/setup.py seed_worker); with num_workers=0 the main-process
        ``random`` draws, so it is re-seeded too.
        """
        generator = getattr(self.train_loader, "generator", None)
        if generator is None:
            return
        epoch_seed = self.config.training.seed * 100_003 + epoch
        generator.manual_seed(epoch_seed)
        if self.train_loader.num_workers == 0:
            random.seed(epoch_seed)

    def _log_variant_table(self, variant_results: dict, avg_sisdri: float):
        """Pretty-print the per-variant validation table to the logger.

        Third row shows the SI-SDRi delta vs. the previous epoch (— on epoch 1
        or after resume).
        """
        variants = list(variant_results.keys())
        col_w = 7
        header = "           " + "".join(f"{v:>{col_w}}" for v in variants)
        sisdr_row = "SI-SDR    " + "".join(
            f"{variant_results[v]['si_sdr']:>{col_w}.2f}" for v in variants
        )
        sisdri_row = "SI-SDRi   " + "".join(
            f"{variant_results[v]['si_sdri']:>{col_w}.2f}" for v in variants
        )
        if self.prev_variant_sisdri is None:
            delta_cells = [f"{'—':>{col_w}}" for _ in variants]
        else:
            delta_cells = []
            for v in variants:
                prev = self.prev_variant_sisdri.get(v)
                if prev is None:
                    delta_cells.append(f"{'—':>{col_w}}")
                else:
                    d = variant_results[v]["si_sdri"] - prev
                    # Explicit sign so + and - line up visually.
                    delta_cells.append(f"{d:>+{col_w}.2f}")
        delta_row = "Δ SI-SDRi " + "".join(delta_cells)
        self.logger.info("Validation:")
        self.logger.info(header)
        self.logger.info(sisdr_row)
        self.logger.info(sisdri_row)
        self.logger.info(delta_row)
        self.logger.info(f"Avg Val SI-SDRi: {avg_sisdri:.2f} dB")

    def _validate_and_record(self, epoch, save_dir, early_stopping_patience, val_sisdr_history,
                             train_sisdr=None, train_sisdri=None) -> bool:
        """Everything after an epoch's training pass: validation (2-speaker and,
        when configured, val_css), LR scheduler step, W&B row, best / per-epoch
        checkpoints, early-stopping bookkeeping. ``epoch`` is 0-based and
        ``self.current_epoch`` is its 1-based number. Returns True when early
        stopping fires. Called from the epoch loop, and once before it when a
        run resumes from a pre-validation ``_last.pt`` (train_sisdr None).
        Appends ``(epoch number, monitored value)`` to ``val_sisdr_history``."""
        if self.per_variant_mode:
            variant_results = self.validate_per_variant()
            avg_si_sdr = sum(v["si_sdr"] for v in variant_results.values()) / len(variant_results)
            avg_si_sdri = sum(v["si_sdri"] for v in variant_results.values()) / len(variant_results)
            self._log_variant_table(variant_results, avg_si_sdri)
            self.prev_variant_sisdri = {v: vr["si_sdri"] for v, vr in variant_results.items()}
            # training.monitor_variants: monitor the mean over a subset; the
            # all-variant mean is still logged as val_si_sdri.
            monitor_variants = getattr(self.config.training, "monitor_variants", None)
            if monitor_variants:
                monitor_value = sum(variant_results[v]["si_sdri"] for v in monitor_variants) / len(monitor_variants)
                self.logger.info(f"Monitored val SI-SDRi ({', '.join(monitor_variants)}): {monitor_value:.2f} dB")
            else:
                monitor_value = avg_si_sdri
        else:
            val_sisdr, val_sisdri = self.validate()
            self.logger.info(f"Val - SI-SDR:  {val_sisdr:.2f} dB")
            self.logger.info(f"Val - SI-SDRi: {val_sisdri:.2f} dB")
            monitor_value = val_sisdr
            variant_results = None

        val_sisdr_history.append((self.current_epoch, monitor_value))

        # Pattern validation (val_css): reported only, never monitored.
        css_results = None
        if self.css_val_loader is not None:
            css_results = self.validate_css()
            r = css_results
            self.logger.info(
                "Val css - kept (cores >= 0.5 s): {:.1f}%, split lone: {:.1f}%, split single: {:.1f}%, "
                "|level error| median: {:.2f} dB, none output: {:.1f} dB re mix".format(
                    100 * r.get("kept_ovl", float("nan")), 100 * r.get("split_lone", float("nan")),
                    100 * r.get("split_single", float("nan")), r.get("level_err_abs_med", float("nan")),
                    r.get("none_out_rel_mix_db", float("nan")),
                )
            )

        # Get current learning rate
        current_lr = self.optimizer.param_groups[0]["lr"]

        # Update learning rate based on validation performance (only if enabled).
        # Not while the LR warm-up is still running: the next warm-up step would
        # overwrite the cut, leaving the scheduler believing in an LR the
        # optimizer does not use. A warm-up that ends inside epoch 1 is over by
        # the first validation, so such runs step the scheduler every epoch.
        old_lr = current_lr
        if self.lr_scheduler_enabled and self.global_step < self.warmup_steps:
            self.logger.info(
                f"LR scheduler not stepped: warm-up still running "
                f"(optimizer step {self.global_step} of {self.warmup_steps})"
            )
        elif self.lr_scheduler_enabled:
            self.scheduler.step(monitor_value)
            current_lr = self.optimizer.param_groups[0]["lr"]

        if current_lr != old_lr:
            self.logger.info(
                f"Learning rate decreased: {old_lr:.2e} -> {current_lr:.2e}"
            )
        else:
            self.logger.info(f"Learning rate: {current_lr:.2e}")

        # Prepare metrics
        metrics = {
            "epoch": self.current_epoch,
            "train_lr": current_lr,
        }
        # None when re-validating a resumed, unvalidated epoch, or after an
        # epoch without any active speaker (train_epoch).
        if train_sisdr is not None:
            metrics["train_si_sdr"] = train_sisdr
            metrics["train_si_sdri"] = train_sisdri
        if self.per_variant_mode:
            metrics["val_si_sdr"] = avg_si_sdr
            metrics["val_si_sdri"] = avg_si_sdri
            for v, vr in variant_results.items():
                metrics[f"val_si_sdr_{v}"] = vr["si_sdr"]
                metrics[f"val_si_sdri_{v}"] = vr["si_sdri"]
        else:
            metrics["val_si_sdr"] = val_sisdr
            metrics["val_si_sdri"] = val_sisdri
        if css_results is not None:
            for key, value in css_results.items():
                metrics[f"val_css_{key}"] = value
        if self.epoch_pattern_counts:
            n_items = sum(self.epoch_pattern_counts.values())
            for name, count in self.epoch_pattern_counts.items():
                metrics[f"train_pattern_frac_{name}"] = count / n_items

        # Add early stopping metric if enabled
        if early_stopping_patience:
            metrics["epochs_no_improvement"] = self.epochs_without_improvement

        # best_val_sisdr goes into this epoch's single commit: log_metrics commits the
        # step, so a second log at the same step afterwards is dropped by W&B.
        improved = monitor_value > self.best_val_sisdr
        if improved:
            metrics["best_val_sisdr"] = monitor_value

        if self.wandb_logger:
            self.wandb_logger.log_metrics(metrics, step=self.current_epoch)

        # Check for improvement
        if improved:
            self.best_val_sisdr = monitor_value
            if early_stopping_patience:
                self.epochs_without_improvement = 0  # Reset counter
            self._save_checkpoint(epoch, monitor_value, save_dir)
        else:
            if early_stopping_patience:
                self.epochs_without_improvement += 1
                self.logger.info(f"No improvement for {self.epochs_without_improvement} epoch(s)")
        if getattr(self.config.training, "save_every_epoch", False):
            self._save_epoch_checkpoint(epoch, monitor_value, save_dir)

        # Early stopping check (only if enabled)
        if early_stopping_patience and self.epochs_without_improvement >= early_stopping_patience:
            self.logger.warning("=" * 80)
            self.logger.warning("EARLY STOPPING")
            self.logger.warning("=" * 80)
            self.logger.warning(f"No improvement for {early_stopping_patience} epochs")
            self.logger.warning(f"Best Val {self.monitored_metric()[1]}: {self.best_val_sisdr:.2f} dB")
            self.logger.warning(f"Stopping at epoch {self.current_epoch}")

            if self.wandb_logger:
                self.wandb_logger.log_metrics({
                    "early_stopped": 1,
                    "early_stop_epoch": self.current_epoch,
                })

            return True  # stop training
        return False

    def train(self, num_epochs: int, save_dir: str = "checkpoints", early_stopping_patience: int = None,
              overwrite_existing: bool = False):
        """Main training loop with OOM error handling.

        Raises ExistingCheckpointError before anything else when a fresh run
        would write into a directory holding another run's checkpoints, unless
        ``overwrite_existing`` (see _check_no_existing_checkpoints): the earlier
        run's files are then deleted once the pre-flight validation has passed,
        before training starts, so a failure later in training start-up leaves
        the folder without them."""
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True)
        val_sisdr_history = []

        # Early-stopping patience lives on self.epochs_without_improvement so it
        # survives a resume: load_checkpoint restores it, __init__
        # seeds it to 0. All uses below are gated on early_stopping_patience.

        # Before anything else (pre-flight compile, first epoch): a fresh run
        # must not overwrite another run's checkpoints.
        self._check_no_existing_checkpoints(save_dir, overwrite_existing)

        try:
            if self.config.training.preflight_validation:
                self._preflight_validation()
            # --overwrite: only now, with the start-up checks passed and just
            # before the new run can write its first checkpoint.
            self._delete_earlier_checkpoints()
            if self.pending_validation:
                # Resumed from a pre-validation _last.pt (the previous process
                # died during validation): validate that epoch first, so
                # it gets its W&B row, scheduler step, early-stopping update and
                # per-epoch checkpoint like every other epoch.
                self.logger.info(f"Validating epoch {self.current_epoch} (resumed before its validation)")
                self.pending_validation = False
                # A curriculum switches the LR scheduler on in the epoch loop
                # (_update_training_variants), which this validation precedes:
                # without this the re-validated epoch would skip its scheduler step.
                if not self.lr_scheduler_enabled and self._should_enable_lr_scheduler(self.current_epoch):
                    self.lr_scheduler_enabled = True
                if self._validate_and_record(self.current_epoch - 1, save_dir, early_stopping_patience,
                                             val_sisdr_history):
                    num_epochs = 0  # early stopping fired on the re-validated epoch
            final_epoch = self.current_epoch + num_epochs
            epochs_trained = 0
            for epoch in range(self.current_epoch, self.current_epoch + num_epochs):
                self.current_epoch = epoch + 1
                self.logger.info(f"Epoch {self.current_epoch}/{final_epoch}")

                # Update training variants based on curriculum schedule
                self._update_training_variants(self.current_epoch)
                self._update_activity_patterns(self.current_epoch)
                self._seed_epoch_stream(self.current_epoch)

                train_sisdr, train_sisdri = self.train_epoch()
                epochs_trained += 1
                if train_sisdr is not None:
                    self.logger.info(f"Train - SI-SDR:  {train_sisdr:.2f} dB")
                    self.logger.info(f"Train - SI-SDRi: {train_sisdri:.2f} dB")
                self._save_last_checkpoint(epoch, save_dir)

                if self._validate_and_record(epoch, save_dir, early_stopping_patience, val_sisdr_history,
                                             train_sisdr, train_sisdri):
                    break  # Exit training loop

            self.logger.info("\nTraining Summary:")
            self.logger.info(f"Batch size: {self.train_loader.batch_size}")
            self.logger.info(f"Epochs trained: {epochs_trained}")
            metric_name = self.monitored_metric()[1]
            self.logger.info(f"\nValidation {metric_name} history:")
            for epoch_number, val_sisdr in val_sisdr_history:
                self.logger.info(f"  Epoch {epoch_number}: Val {metric_name} = {val_sisdr:.2f} dB")

        except ConsecutiveNaNError as e:
            self.logger.error("=" * 80)
            self.logger.error("TRAINING ABORTED — PERSISTENT NaN/Inf LOSS")
            self.logger.error("=" * 80)
            self.logger.error(str(e))
            self.logger.error(f"Model: {self.config.model.model_type}")
            self.logger.error(f"LR: {self.config.training.lr}")

            # Log to W&B if available
            if self.wandb_logger and self.wandb_logger.enabled:
                import wandb
                self.wandb_logger.log_metrics({
                    "nan_abort": 1,
                    "nan_abort_epoch": self.current_epoch,
                })
                self.logger.info("Logged NaN abort to W&B")
                wandb.finish(exit_code=1)

            self.logger.error("Terminating run gracefully to continue sweep...")
            self.logger.error("=" * 80)

            # Exit gracefully (sweep will continue with next run)
            raise SystemExit(1)

        except torch.cuda.OutOfMemoryError as e:
            self.logger.error("=" * 80)
            self.logger.error("CUDA OUT OF MEMORY ERROR")
            self.logger.error("=" * 80)
            self.logger.error(f"Error details: {str(e)}")
            self.logger.error(f"Failed at epoch: {self.current_epoch}")
            self.logger.error(f"Model: {self.config.model.model_type}")
            self.logger.error(f"Batch size: {self.config.data.batch_size}")
            
            # Log to W&B if available
            if self.wandb_logger and self.wandb_logger.enabled:
                import wandb
                self.wandb_logger.log_metrics({
                    "oom_error": 1,
                    "oom_epoch": self.current_epoch,
                })
                self.logger.info("Logged OOM error to W&B")
                wandb.finish(exit_code=1)
            
            self.logger.error("Terminating run gracefully to continue sweep...")
            self.logger.error("=" * 80)
            
            # Clean up GPU memory
            import gc
            torch.cuda.empty_cache()
            gc.collect()
            
            # Exit gracefully (sweep will continue with next run)
            raise SystemExit(1)

