"""Configuration management for PolSESS speech enhancement training."""

import os
import warnings
import yaml
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Optional, List, Dict, Any
from utils import ensure_dir


@dataclass
class PolSESSParams:
    """PolSESS dataset-specific parameters."""

    data_root: str = field(
        default_factory=lambda: os.getenv(
            "POLSESS_DATA_ROOT",
            os.path.expanduser("~/datasets/PolSESS_C_128_16kHz/"),
        )
    )


@dataclass
class ConvTasNetParams:
    """ConvTasNet model-specific parameters."""

    N: int = 256  # Encoder/decoder channels
    kernel_size: int = 16  # Encoder kernel size
    stride: int = 8  # Encoder stride
    B: int = 256  # Mask network: bottleneck channels
    H: int = 512  # Mask network: convolutional block channels
    P: int = 3  # Mask network: kernel size
    X: int = 8  # Mask network: blocks per repeat
    R: int = 4  # Mask network: number of repeats
    C: int = 1  # Output sources
    norm_type: str = "gLN"
    causal: bool = False
    mask_nonlinear: str = "relu"


@dataclass
class SepFormerParams:
    """SepFormer model-specific parameters."""

    N: int = 256  # Encoder/decoder channels
    kernel_size: int = 16  # Encoder kernel size
    stride: int = 8  # Encoder stride
    C: int = 2  # Output sources (number of speakers)
    causal: bool = False
    num_blocks: int = 2  # Number of times to repeat SepFormer block (IntraT→InterT)
    num_layers: int = 8  # Number of transformer layers in both IntraT and InterT
    d_model: int = 256  # Transformer dimension
    nhead: int = 8  # Number of attention heads
    d_ffn: int = 1024  # Feed-forward network dimension
    dropout: float = 0.0  # Dropout rate
    chunk_size: int = 250  # Chunk size for dual-path processing
    hop_size: int = 125  # Unused — SpeechBrain's Dual_Path_Model always derives hop = K // 2
    # internally and takes no hop argument (see models/sepformer.py). Kept as a
    # loadable field (not removed) because many saved checkpoint config.yamls
    # carry it; load_config_for_run no longer writes to it (nothing reads it).
    use_positional_encoding: bool = True  # Sinusoidal PE (paper default; False for checkpoints trained without it)


@dataclass
class MossFormer2Params:
    """MossFormer2 (Zhao et al. 2023, arXiv:2312.11825) model-specific parameters.

    Vendored from ClearerVoice-Studio's training implementation (see
    models/mossformer2/). The model owns a learnable Conv1d encoder (stride =
    kernel_size // 2) and matching ConvTranspose1d decoder. `N` is BOTH the encoder
    feature dim and the transformer/GFSMN working dim — the two must be equal, so a
    single knob is exposed (see models/mossformer2/__init__.py). Paper-faithful
    config is N=512, num_blocks=24 (~55.7M params).
    """

    N: int = 512  # Encoder feature dim = transformer/GFSMN working dim
    kernel_size: int = 16  # Encoder kernel size (decoder stride = kernel_size // 2)
    C: int = 2  # Output sources (number of speakers)
    num_blocks: int = 24  # GFSMN depth (paper uses 24)
    attn_dropout: float = 0.1  # Self-attention dropout (upstream hard-codes 0.1)


@dataclass
class TFMossFormerParams:
    """TF-MossFormer (Zhao et al. 2026, arXiv:2607.21128) model-specific parameters.

    Re-implemented from the paper on the vendored Apache-2.0 TF-Locoformer
    skeleton (no TF-MossFormer code was ever released) — see
    models/tf_mossformer/. STFT-domain: the model does its own stft/istft, so
    `n_fft` and `hop_length` are in SAMPLES and there is deliberately no
    `sample_rate` field (the rate is data.sample_rate). The paper's 8 kHz
    geometry is 128/64 (16 ms / 8 ms); a 16 kHz corpus holding the same frame
    rate uses 256/128 and doubles F from 65 to 129.

    Paper sizes (Table 1), all sharing the defaults not listed here:
        S  D=96,  num_blocks=4, ffn_hidden_dim=256  ->  5.92M  (paper 5.9/6.0M)
        M  D=128, num_blocks=6, ffn_hidden_dim=384  -> 17.34M  (paper 16.9M)
        L  D=128, num_blocks=9, ffn_hidden_dim=384  -> 26.00M  (paper 25.4M)
    The defaults below are size S. The 2.5% excess on M/L is the paper's own
    inconsistency; the reconciliation is recorded in
    models/tf_mossformer/local_global_attention.py (LocalGlobalMHSA docstring).
    """

    C: int = 2  # Output sources (number of speakers)
    D: int = 96  # Embedding dim; also the attention dim (Table 1 has no separate value)
    num_blocks: int = 4  # TF blocks (each = one frequency module + one temporal module)
    ffn_hidden_dim: int = 256  # Conv-SwiGLU hidden dim (macaron: one FFN before and one after attention)
    conv_kernel_size: int = 4  # Conv1d/Deconv1d kernel in the Conv-SwiGLU FFNs
    conv_stride: int = 1  # Conv1d/Deconv1d stride in the Conv-SwiGLU FFNs
    n_heads: int = 4  # Attention heads, shared by the local and global paths
    num_groups: int = 4  # Groups in RMSGroupNorm
    window_t: int = 31  # Local-attention window on frames (paper w_T)
    window_f: int = 7  # Local-attention window on frequency bins (paper w_F)
    gate_kernel_size: int = 4  # Conv1d kernel of the two convolution gates
    n_fft: int = 128  # STFT size in samples (Hann, win_length = n_fft, center=True)
    hop_length: int = 64  # STFT hop in samples
    attn_dropout: float = 0.0  # Dropout on both attention paths (FFN dropout stays 0)


@dataclass
class DPRNNParams:
    """DPRNN (Dual-Path RNN) model-specific parameters."""

    N: int = 64  # Encoder/decoder channels (paper uses 64)
    kernel_size: int = 16  # Encoder kernel size
    stride: int = 8  # Encoder stride
    C: int = 1  # Output sources (1 for enhancement, 2 for separation)
    num_layers: int = 6  # Number of dual-path blocks (paper uses 6)
    chunk_size: int = 100  # Chunk length K (paper uses 100 for window=16)
    rnn_type: str = "LSTM"  # RNN type: LSTM or GRU
    hidden_size: int = 128  # Hidden units PER DIRECTION
    num_rnn_layers: int = 1  # RNN depth within each block
    dropout: float = 0.0  # Dropout probability
    bidirectional: bool = True  # Bidirectional RNNs
    norm_type: str = "ln"  # Normalization: ln, gln, cln, bn


@dataclass
class DataConfig:
    """Common data configuration across all datasets."""

    dataset_type: str = "polsess"  # Dataset selector; training accepts polsess only
    batch_size: int = 4
    num_workers: int = 4
    prefetch_factor: int = 2
    task: str = "ES"  # ES=single speaker, EB=both speakers, SB=separate both
    # Corpus sampling rate in Hz (8000 for an 8 kHz render; a 16 kHz render uses
    # the same folder layout). The loaders are rate-agnostic, so this field is
    # provenance plus a guard: PolSESSDataset checks the first mix file against
    # it at construction (a 16 kHz config pointed at the 8 kHz corpus fails
    # loud instead of silently training at the wrong rate), the value lands in
    # every checkpoint's embedded config, and evaluate.py reads it back to pick
    # the PESQ mode (nb @ 8 kHz, wb @ 16 kHz) and the STOI rate.
    sample_rate: int = 8000
    train_max_samples: Optional[int] = None
    val_max_samples: Optional[int] = None
    polsess: Optional[PolSESSParams] = None
    # Speaker-activity patterns for SB training (train split only; None = off,
    # the default). Mapping pattern -> share, shares
    # summing to 1, over PolSESSDataset.ACTIVITY_PATTERNS: both_full (the plain
    # corpus item), turn (a speaker turn with an overlap core of 0.1-2 s),
    # lone_core (a turn with a gap), single (one speaker), none (background
    # only). Cuts snap to pauses of the dry speaker file. Motivation: windows of
    # real conversations, as continuous speech separation sees them, hold 0, 1
    # or 2 speakers and speaker turns, which the all-overlapped corpus never
    # shows. Requires training.loss: sa_tsdr (silent targets are undefined
    # under SI-SDR) and switches on the val_css validation set.
    activity_patterns: Optional[Dict[str, float]] = None
    # With activity_patterns: with probability 1/2 one speaker's layers and
    # target are attenuated by a uniform random amount in [-level_imbalance_db, 0]
    # dB on top of the corpus's +-5 dB SSR. 0.0 = off (the default; the paper's
    # two configs use 10).
    level_imbalance_db: float = 0.0

    def __post_init__(self):
        """Initialize dataset-specific params if not provided."""
        if self.dataset_type == "polsess" and self.polsess is None:
            self.polsess = PolSESSParams()


@dataclass
class ModelConfig:
    """Common model configuration across all architectures."""

    # Model selector: convtasnet, sepformer, mossformer2, tf_mossformer, dprnn
    model_type: str = "convtasnet"
    convtasnet: Optional[ConvTasNetParams] = None
    sepformer: Optional[SepFormerParams] = None
    mossformer2: Optional[MossFormer2Params] = None
    tf_mossformer: Optional[TFMossFormerParams] = None
    dprnn: Optional[DPRNNParams] = None

    def __post_init__(self):
        """Initialize model-specific params if not provided."""
        if self.model_type == "convtasnet" and self.convtasnet is None:
            self.convtasnet = ConvTasNetParams()
        elif self.model_type == "sepformer" and self.sepformer is None:
            self.sepformer = SepFormerParams()
        elif self.model_type == "mossformer2" and self.mossformer2 is None:
            self.mossformer2 = MossFormer2Params()
        elif self.model_type == "tf_mossformer" and self.tf_mossformer is None:
            self.tf_mossformer = TFMossFormerParams()
        elif self.model_type == "dprnn" and self.dprnn is None:
            self.dprnn = DPRNNParams()


@dataclass
class TrainingConfig:
    lr: float = 1e-3
    # Optimizer: "adam" (default) or "adamw". Adam applies weight_decay as an L2 term added to the gradient,
    # AdamW as true decoupled decay — a paper that specifies AdamW with
    # weight_decay 1e-2 (e.g. TF-MossFormer / TF-Locoformer) is not reproduced by
    # Adam with the same number. Trainer raises ValueError on any other value.
    optimizer: str = "adam"
    # Linear LR warmup over the first N *optimizer* steps: step k (0-based) runs
    # at lr * (k + 1) / N, so the first step is ~0 and step N-1 is the full lr;
    # after that ReduceLROnPlateau owns the LR exactly as before (it is not
    # stepped at an epoch end that falls inside the warm-up). 0 (default)
    # disables warmup entirely — no code touches the LR. The step counter is
    # persisted in the checkpoint, so warmup does not restart on --resume.
    warmup_steps: int = 0
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    lr_factor: float = 0.95
    lr_patience: int = 2
    num_epochs: int = 10
    use_amp: bool = True
    amp_eps: float = 1e-4
    save_dir: str = "checkpoints"
    use_wandb: bool = True
    wandb_project: str = "polsess-separation"
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None
    log_file: Optional[str] = None
    log_level: str = "INFO"
    device: str = "cuda"
    seed: int = 42
    resume_from: Optional[str] = None
    # Fine-tuning start point: load ONLY the model weights of this checkpoint
    # (strict), with a fresh optimizer, scheduler, warmup, epoch counter and
    # W&B run. Unlike resume_from it never touches the source run. Mutually
    # exclusive with resume_from.
    init_from: Optional[str] = None
    # Training objective for SB. "pit_sisdr" (default): PIT negative SI-SDR
    # (utils/losses.py TwoSpeakerPITSISDR). "sa_tsdr": source-aggregated
    # thresholded SDR (von Neumann et al. 2022; utils/losses.py) -- scale-anchored
    # and defined for silent target slots, required with data.activity_patterns.
    # ES/EB ignore this field (plain negative SI-SDR).
    loss: str = "pit_sisdr"
    sa_tsdr_threshold_db: float = 30.0
    # Project variant of SA-tSDR (utils/losses.py): normalise each active target
    # slot by its RMS so a quiet speaker weighs as much as a loud one. False = the paper.
    sa_tsdr_equal_weight: bool = False
    # Activity patterns are switched off for epochs before this one (1 = from
    # the first epoch). A warm-up on plain two-speaker items guards against the
    # collapse to all-zero outputs reported for sparse-target training
    # (TS-SEP, DCF-DS); 3 = two warm-up epochs.
    activity_patterns_start_epoch: int = 1
    validation_variants: Optional[List[str]] = None
    # Per-variant validation only: the MM-IPC variants whose mean SI-SDRi is the
    # monitored metric (LR plateau, early stopping, best checkpoint). None = the
    # mean over every validated variant (the default). Lets a run that trains
    # on a variant subset (such as the C-only config) monitor what it can
    # improve while all variants and val_css are still validated and logged;
    # validation_variants: [C] instead would also shrink val_css to C items.
    monitor_variants: Optional[List[str]] = None
    per_variant_validation: bool = False  # If True, run validation once per MM-IPC variant; the monitored metric is their mean SI-SDRi (or the mean over monitor_variants)
    curriculum_learning: Optional[List[Dict[str, Any]]] = None
    early_stopping_patience: Optional[int] = None  # Stop if no improvement for N epochs
    save_all_checkpoints: bool = False  # If False, overwrite best model; if True, save all improvements
    # Also write {model}_{task}_epoch{N}.pt after EVERY epoch (improving or not),
    # for post-hoc checkpoint selection over metrics the run does not monitor
    # (val_css). The best-checkpoint logic above is unchanged.
    save_every_epoch: bool = False
    grad_accumulation_steps: int = 1  # Accumulate gradients over N steps (effective batch = batch_size * N)
    preflight_validation: bool = True  # Run the validation forward on one batch per val loader before epoch 1 (catches eval-graph compile failures early)
    # torch.compile the model (Linux only, per-architecture settings in
    # utils.model_utils.compile_for_model_type). False = train uncompiled, e.g.
    # on a machine without the C++ compiler Inductor needs for the CPU.
    torch_compile: bool = True
    # Determinism policy applied by utils.configure_determinism.
    # None (default) = cuDNN deterministic, no benchmark autotuning, TF32 on
    # (the setting the paper's models were trained with). True = also
    # torch.use_deterministic_algorithms(warn_only) + CUBLAS_WORKSPACE_CONFIG
    # (strict, opt-in). False = cudnn.benchmark=True for conv-autotune speed
    # (non-deterministic, opt-in). Three states because the default is neither
    # of the two opt-in policies.
    deterministic: Optional[bool] = None


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def validate_data_root(self):
        """Check that the configured dataset root exists.

        Separate from __post_init__ because it must run *after* CLI/sweep
        overrides are applied — see the note in __post_init__. Entry points
        (get_config_from_args, load_config_for_run) call this last.
        """
        if self.data.dataset_type == "polsess":
            data_root = Path(self.data.polsess.data_root)
            if not data_root.exists():
                raise FileNotFoundError(
                    f"Data root does not exist: {data_root}\n"
                    "Pass --data-root <path> (train.py, evaluate.py); it overrides the YAML "
                    "and, with train.py --resume, the checkpoint's config. With "
                    "train_sweep.py, which has no "
                    "such flag, set data.polsess.data_root in the base YAML or "
                    "POLSESS_DATA_ROOT. POLSESS_DATA_ROOT is used only when the YAML sets no "
                    "data.polsess.data_root, or when the data_root recorded in a resumed "
                    "checkpoint does not exist on this machine."
                )

    def __post_init__(self):
        """Validate configuration after initialization."""
        # Ensure dataset-specific params are initialized
        if self.data.dataset_type == "polsess" and self.data.polsess is None:
            self.data.polsess = PolSESSParams()

        # Ensure the selected model's params are initialized (defaults when
        # the YAML has no block for it). Re-run here because --model-type and a
        # sweep's model_type change model_type after ModelConfig was built.
        self.model.__post_init__()

        # NB: the data-root existence check deliberately does NOT live here.
        # __post_init__ runs at construction, i.e. inside load_config_from_dict,
        # which is *before* apply_cli_overrides gets to see --data-root. Checking
        # here made --data-root and --resume unusable on any machine whose
        # default POLSESS_DATA_ROOT is absent: the error fired first and told the
        # user to pass the very flag that could never be reached. The check now
        # lives in validate_data_root(), called by the entry points once
        # overrides have been applied.

        # Activity patterns only make sense for SB (two output slots) and need
        # the scale-anchored loss: SI-SDR is undefined for an all-zero target and
        # scale-invariant on the others, so a model trained with it can learn a
        # constant gain on an output instead of silence (utils/losses.py).
        if self.training.loss not in ("pit_sisdr", "sa_tsdr"):
            raise ValueError(f"training.loss must be 'pit_sisdr' or 'sa_tsdr', got {self.training.loss!r}")
        if self.data.activity_patterns is not None:
            if self.data.task != "SB":
                raise ValueError("data.activity_patterns require task='SB' " f"(got task={self.data.task!r}).")
            if self.training.loss != "sa_tsdr":
                raise ValueError("data.activity_patterns require training.loss: sa_tsdr (silent targets are undefined under SI-SDR).")
        if self.data.level_imbalance_db < 0:
            raise ValueError("data.level_imbalance_db must be >= 0")
        if self.data.level_imbalance_db > 0 and self.data.activity_patterns is None:
            raise ValueError("data.level_imbalance_db needs data.activity_patterns (it is applied by the pattern draw).")
        if self.training.activity_patterns_start_epoch < 1:
            raise ValueError("training.activity_patterns_start_epoch must be >= 1")
        if self.training.init_from and self.training.resume_from:
            raise ValueError("init_from and resume_from are mutually exclusive.")
        if self.training.monitor_variants is not None:
            validated = self.training.validation_variants or ["SER", "SR", "ER", "R", "SE", "S", "E", "C"]
            if not self.training.per_variant_validation:
                raise ValueError("training.monitor_variants needs training.per_variant_validation: true")
            if not self.training.monitor_variants or any(v not in validated for v in self.training.monitor_variants):
                raise ValueError(
                    f"training.monitor_variants must be a non-empty subset of the validated variants {validated}, "
                    f"got {self.training.monitor_variants}"
                )

        # Validate task
        if self.data.task not in ["ES", "EB", "SB"]:
            raise ValueError(
                f"Invalid task: {self.data.task}. Must be 'ES', 'EB' or 'SB'."
            )

        # Adjust model output sources based on task:
        # ES/EB target a single source, SB targets both — this silently
        # overrides whatever the YAML/CLI set for the model's output-source
        # field. "Silently" is the operative word: log a line whenever this
        # actually changes something, since otherwise a YAML author who set
        # e.g. sepformer.C=2 under task=ES would never learn it was overridden.
        target_c = 1 if self.data.task in ("ES", "EB") else 2
        # model_type -> name of that model's output-source-count field.
        # Every model calls it "C"
        C_ATTR_BY_MODEL_TYPE = {
            "convtasnet": "C",
            "sepformer": "C",
            "mossformer2": "C",
            "tf_mossformer": "C",
            "dprnn": "C",
        }
        attr_name = C_ATTR_BY_MODEL_TYPE.get(self.model.model_type)
        if attr_name is not None:
            params_obj = getattr(self.model, self.model.model_type)
            current_value = getattr(params_obj, attr_name)
            if current_value != target_c:
                print(
                    f"task={self.data.task} forces {self.model.model_type}.{attr_name} "
                    f"{current_value}->{target_c}"
                )
            setattr(params_obj, attr_name, target_c)

    def summary(self, runtime_info: dict = None) -> str:
        """Generate comprehensive configuration summary.
        
        Args:
            runtime_info: Optional dict with runtime values to include:
                - train_samples, val_samples, model_params_millions
        """
        lines = [
            "=" * 80,
            "Configuration Summary",
            "=" * 80,
            "",
            "Data:",
            f"  Dataset: {self.data.dataset_type}",
        ]

        if self.data.dataset_type == "polsess":
            lines.append(f"  Root: {self.data.polsess.data_root}")

        lines.extend([
            f"  Task: {self.data.task}",
            f"  Sample rate: {self.data.sample_rate} Hz",
            f"  Batch size: {self.data.batch_size}",
            f"  Workers: {self.data.num_workers} (prefetch={self.data.prefetch_factor})",
        ])

        if runtime_info:
            if "train_samples" in runtime_info:
                lines.append(f"  Train samples: {runtime_info['train_samples']}")
            if "val_samples" in runtime_info:
                lines.append(f"  Val samples: {runtime_info['val_samples']}")

        # Model section
        lines.extend(["", "Model:", f"  Architecture: {self.model.model_type}"])

        if runtime_info and "model_params_millions" in runtime_info:
            lines.append(f"  Parameters: {runtime_info['model_params_millions']:.2f}M")

        # Model-specific params
        mt = self.model.model_type
        if mt == "convtasnet":
            p = self.model.convtasnet
            lines.extend([
                f"  Encoder: N={p.N}, kernel={p.kernel_size}, stride={p.stride}",
                f"  MaskNet: B={p.B}, H={p.H}, P={p.P}, X={p.X}, R={p.R}",
                f"  Output: C={p.C}, norm={p.norm_type}, mask={p.mask_nonlinear}",
            ])
        elif mt == "dprnn":
            p = self.model.dprnn
            lines.extend([
                f"  Encoder: N={p.N}, kernel={p.kernel_size}, stride={p.stride}",
                f"  RNN: {p.rnn_type}, hidden={p.hidden_size}, layers={p.num_layers}",
                f"  Chunking: chunk_size={p.chunk_size}, bidirectional={p.bidirectional}",
                f"  Output: C={p.C}, norm={p.norm_type}",
            ])
        elif mt == "sepformer":
            p = self.model.sepformer
            lines.extend([
                f"  Encoder: N={p.N}, kernel={p.kernel_size}, stride={p.stride}",
                f"  Transformer: blocks={p.num_blocks}, layers={p.num_layers}, d_model={p.d_model}",
                f"  Attention: heads={p.nhead}, d_ffn={p.d_ffn}, dropout={p.dropout}",
                f"  Positional encoding: {p.use_positional_encoding}",
                f"  Chunking: chunk={p.chunk_size}, hop={p.hop_size}",
                f"  Output: C={p.C}",
            ])
        elif mt == "mossformer2":
            p = self.model.mossformer2
            lines.extend([
                f"  Encoder: N={p.N}, kernel={p.kernel_size}, stride={p.kernel_size // 2}",
                f"  Backbone: MossFormer + gated-FSMN, blocks={p.num_blocks}, attn_dropout={p.attn_dropout}",
                f"  Output: C={p.C}",
            ])
        elif mt == "tf_mossformer":
            p = self.model.tf_mossformer
            lines.extend([
                f"  STFT: n_fft={p.n_fft}, hop_length={p.hop_length}, window=hann",
                f"  Backbone: TF-Locoformer blocks={p.num_blocks}, D={p.D}, ffn_hidden={p.ffn_hidden_dim}",
                f"  Attention: heads={p.n_heads}, windows w_T={p.window_t}/w_F={p.window_f}, "
                f"gate_kernel={p.gate_kernel_size}, attn_dropout={p.attn_dropout}",
                f"  Output: C={p.C}",
            ])

        # Training section
        amp_on = (runtime_info or {}).get("amp", self.training.use_amp)
        lines.extend([
            "",
            "Training:",
            f"  Epochs: {self.training.num_epochs}",
            f"  LR: {self.training.lr:.2e}",
            f"  Optimizer: {self.training.optimizer}"
            + (
                f" (linear warmup over {self.training.warmup_steps} steps)"
                if self.training.warmup_steps
                else ""
            ),
            f"  Weight decay: {self.training.weight_decay:.2e}",
            f"  Grad clip norm: {self.training.grad_clip_norm}",
            f"  LR scheduler: factor={self.training.lr_factor}, patience={self.training.lr_patience}",
            f"  Seed: {self.training.seed}",
            # Mirrors Trainer._setup_amp dispatch: the model types listed below
            # train in bf16 (no GradScaler), everything else
            # fp16 + GradScaler. runtime_info["amp"] (setup_device_and_amp) is
            # False on a non-CUDA device, where AMP is off whatever use_amp says.
            f"  AMP: {amp_on}"
            + (
                " (bf16, no GradScaler)"
                if amp_on
                and mt in (
                    "mossformer2", "tf_mossformer",
                )
                else " (fp16 + GradScaler)" if amp_on
                else " (use_amp is set, but AMP runs on CUDA only)" if self.training.use_amp
                else ""
            ),
        ])
        if runtime_info and "device" in runtime_info:
            lines.append(f"  Device: {runtime_info['device']}")
        if not self.training.torch_compile:
            lines.append("  torch.compile: off")

        if self.training.grad_accumulation_steps > 1:
            eff = self.data.batch_size * self.training.grad_accumulation_steps
            lines.append(
                f"  Grad accumulation: {self.training.grad_accumulation_steps} steps (effective batch={eff})"
            )

        if self.training.early_stopping_patience:
            lines.append(f"  Early stopping: patience={self.training.early_stopping_patience}")

        if self.training.resume_from:
            lines.append(f"  Resume from: {self.training.resume_from}")

        if self.training.curriculum_learning:
            lines.append(f"  Curriculum stages: {len(self.training.curriculum_learning)}")

        if self.training.validation_variants:
            lines.append(f"  Validation variants: {self.training.validation_variants}")

        if self.training.per_variant_validation:
            monitored = (
                f"mean SI-SDRi over {self.training.monitor_variants}"
                if self.training.monitor_variants
                else "avg SI-SDRi"
            )
            lines.append(f"  Per-variant validation: enabled (monitored metric = {monitored})")

        # Only surface determinism when it is non-default, so the default summary
        # output stays byte-identical to before this flag existed.
        if self.training.deterministic is not None:
            mode = (
                "strict (use_deterministic_algorithms + CUBLAS_WORKSPACE_CONFIG)"
                if self.training.deterministic
                else "relaxed (cudnn.benchmark=True)"
            )
            lines.append(f"  Determinism: {mode}")

        if self.training.use_wandb:
            lines.extend(["", "Logging (W&B):"])
            lines.append(f"  Project: {self.training.wandb_project}")
            if self.training.wandb_run_name:
                lines.append(f"  Run name: {self.training.wandb_run_name}")
            if self.training.wandb_entity:
                lines.append(f"  Entity: {self.training.wandb_entity}")

        lines.extend(["", "=" * 80])
        return "\n".join(lines)


def load_config_from_dict(config_dict: dict) -> Config:
    """Load configuration from a nested dict (same structure as YAML/checkpoint configs)."""
    data_dict = dict(config_dict.get("data", {}) or {})
    model_dict = dict(config_dict.get("model", {}) or {})
    training_dict = dict(config_dict.get("training", {}) or {})

    # Backward compat: a saved config (a YAML or a checkpoint's embedded config)
    # carries a params key for every model of the ModelConfig that wrote it.
    # Drop the keys of models this ModelConfig does not define, so that configs
    # written by a version of this code that had such a model still load;
    # otherwise the stray key trips ModelConfig(**model_dict). A model that is a
    # field here keeps its params. The list holds retired models and the models
    # that only some copies of this code contain.
    _model_field_names = {f.name for f in fields(ModelConfig)}
    for absent_model in ("resepformer", "spmamba3", "spmamba", "mamba_tasnet", "dpmamba"):
        if absent_model not in _model_field_names:
            model_dict.pop(absent_model, None)

    # Handle nested dataset-specific params
    polsess_dict = data_dict.pop("polsess", None)
    polsess_params = PolSESSParams(**polsess_dict) if polsess_dict else None

    # Handle nested model-specific params
    convtasnet_dict = model_dict.pop("convtasnet", None)
    convtasnet_params = ConvTasNetParams(**convtasnet_dict) if convtasnet_dict else None

    sepformer_dict = model_dict.pop("sepformer", None)
    sepformer_params = SepFormerParams(**sepformer_dict) if sepformer_dict else None

    mossformer2_dict = model_dict.pop("mossformer2", None)
    mossformer2_params = MossFormer2Params(**mossformer2_dict) if mossformer2_dict else None

    tf_mossformer_dict = model_dict.pop("tf_mossformer", None)
    tf_mossformer_params = TFMossFormerParams(**tf_mossformer_dict) if tf_mossformer_dict else None

    dprnn_dict = model_dict.pop("dprnn", None)
    dprnn_params = DPRNNParams(**dprnn_dict) if dprnn_dict else None


    data_config = DataConfig(**data_dict, polsess=polsess_params)
    model_config = ModelConfig(
        **model_dict,
        convtasnet=convtasnet_params,
        sepformer=sepformer_params,
        mossformer2=mossformer2_params,
        tf_mossformer=tf_mossformer_params,
        dprnn=dprnn_params,
    )
    training_config = TrainingConfig(**training_dict)

    return Config(data=data_config, model=model_config, training=training_config)


def load_config_from_yaml(yaml_path: str) -> Config:
    """Load configuration from YAML file."""
    yaml_path = Path(yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Config file not found: {yaml_path}")

    with open(yaml_path, "r") as f:
        config_dict = yaml.safe_load(f)

    return load_config_from_dict(config_dict)


def save_config_to_yaml(config: Config, yaml_path: str):
    """Save configuration to YAML file."""
    # Convert to dict with nested structure
    data_dict = {}
    for key, value in asdict(config.data).items():
        if key == "polsess" and value is not None:
            data_dict["polsess"] = value
        elif key != "polsess":
            data_dict[key] = value

    model_dict = {}
    for key, value in asdict(config.model).items():
        if key == "convtasnet" and value is not None:
            model_dict["convtasnet"] = value
        elif key == "sepformer" and value is not None:
            model_dict["sepformer"] = value
        elif key == "mossformer2" and value is not None:
            model_dict["mossformer2"] = value
        elif key == "tf_mossformer" and value is not None:
            model_dict["tf_mossformer"] = value
        elif key == "dprnn" and value is not None:
            model_dict["dprnn"] = value
        elif key not in [
            "convtasnet", "sepformer", "mossformer2", "tf_mossformer", "dprnn",
        ]:
            model_dict[key] = value

    config_dict = {
        "data": data_dict,
        "model": model_dict,
        "training": asdict(config.training),
    }

    yaml_path = Path(yaml_path)
    ensure_dir(yaml_path.parent)

    with open(yaml_path, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)


def create_config_parser() -> "argparse.ArgumentParser":
    """Create argument parser for config CLI.

    Returns:
        Configured ArgumentParser for training configuration.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Train speech separation models on various datasets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Config file (primary configuration method - use this!)
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (recommended)",
    )

    # Quick-switch arguments (common overrides)
    parser.add_argument(
        "--model-type",
        type=str,
        default=None,
        help="Override model architecture (convtasnet, sepformer, mossformer2, tf_mossformer, "
        "dprnn"
        "); a model without a block in the YAML "
        "gets its default parameters",
    )
    parser.add_argument(
        "--dataset-type",
        type=str,
        default=None,
        help="Override dataset type (training supports polsess only)",
    )
    parser.add_argument(
        "--data-root", type=str, default=None, help="Override data root directory"
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        choices=["ES", "EB", "SB"],
        help="Override task (ES=single speaker, EB=both speakers, SB=separate both)",
    )

    # Checkpointing
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Override checkpoint save directory",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from checkpoint",
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Fine-tune: initialise model weights (only) from this checkpoint; "
        "fresh optimizer, scheduler, epochs and W&B run. Requires --config.",
    )
    parser.add_argument(
        "--save-all-checkpoints",
        action="store_true",
        help="Save all best checkpoints instead of overwriting the best one",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="A fresh run whose checkpoint directory already holds *.pt files "
        "deletes the earlier run's own <model>_<task>_*.pt files instead of "
        "refusing to start (other files in the folder stay). They are deleted "
        "just before training starts (after the validation pre-flight, unless "
        "--no-preflight), so a launch that fails during training start-up leaves "
        "the folder without them. Not stored in the config.",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Train without torch.compile (sets training.torch_compile: false)",
    )
    parser.add_argument(
        "--no-preflight",
        action="store_true",
        help="Skip the pre-flight validation forward before epoch 1",
    )

    # Logging
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable W&B logging",
    )

    # Training overrides
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable automatic mixed precision (overrides YAML use_amp)",
    )

    # Reproducibility
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed for reproducibility",
    )

    return parser


def apply_cli_overrides(config: Config, args: "argparse.Namespace") -> Config:
    """Apply CLI argument overrides to config object.

    Args:
        config: Base configuration object.
        args: Parsed command-line arguments.

    Returns:
        Config object with CLI overrides applied.
    """
    # Apply CLI overrides (only if explicitly provided)
    if args.model_type:
        config.model.model_type = args.model_type
    if args.dataset_type:
        config.data.dataset_type = args.dataset_type
    if args.data_root:
        # Apply to dataset-specific params
        if config.data.dataset_type == "polsess":
            if config.data.polsess is None:
                config.data.polsess = PolSESSParams()
            config.data.polsess.data_root = args.data_root
    if args.task:
        config.data.task = args.task
    if args.save_dir:
        config.training.save_dir = args.save_dir
    if args.resume:
        config.training.resume_from = args.resume
        # A resumed fine-tune carries init_from in its config (YAML or the
        # checkpoint's own); the weights now come from the resumed checkpoint,
        # which records its parent itself, so drop it rather than trip the
        # init_from/resume_from exclusivity check.
        config.training.init_from = None
    if args.init_from:
        config.training.init_from = args.init_from
    if args.no_wandb:
        config.training.use_wandb = False
    if args.no_amp:
        config.training.use_amp = False
    if args.save_all_checkpoints:
        config.training.save_all_checkpoints = True
    if args.no_preflight:
        config.training.preflight_validation = False
    if args.no_compile:
        config.training.torch_compile = False
    if args.seed is not None:
        config.training.seed = args.seed

    return config


def get_config_from_args(args: Optional["argparse.Namespace"] = None) -> Config:
    """Parse command-line arguments and create configuration.

    ``args``: already parsed arguments (``create_config_parser().parse_args()``),
    for a caller that needs flags that are not part of the config
    (``--overwrite``); None parses ``sys.argv`` here.

    Main entry point that orchestrates config loading from CLI.
    Config priority: --config YAML > checkpoint config > defaults.

    Note: Most parameters should be set in YAML config files.
    CLI args are for quick switches and overrides only.
    W&B sweeps use load_config_for_run() instead, not these CLI args.

    Returns:
        Validated Config object with CLI overrides applied.
    """
    import torch as _torch

    parser = create_config_parser()
    if args is None:
        args = parser.parse_args()
    # --init-from takes only weights from the checkpoint, never its config (the
    # fine-tuning recipe differs from the parent's by design), so the recipe
    # must come from a YAML.
    if args.init_from and not args.config:
        parser.error("--init-from requires --config (the checkpoint's config is not used)")
    if args.init_from and args.resume:
        parser.error("--init-from and --resume are mutually exclusive")

    # Load from YAML if provided, otherwise use defaults
    if args.config:
        print(f"Loading config from: {args.config}")
        config = load_config_from_yaml(args.config)
    elif args.resume:
        # No --config but --resume: load config from checkpoint
        print(f"Loading config from checkpoint: {args.resume}")
        checkpoint = _torch.load(args.resume, map_location="cpu", weights_only=False)
        ckpt_config = checkpoint.get("config")
        if ckpt_config is None:
            raise ValueError(
                f"Checkpoint '{args.resume}' does not contain a config. "
                "Please provide --config explicitly."
            )
        config = load_config_from_dict(ckpt_config)
        del checkpoint  # free memory before training starts
        # The recorded data_root is a path on the machine that trained the run.
        # Resumed elsewhere without --data-root, fall back to POLSESS_DATA_ROOT.
        env_root = os.getenv("POLSESS_DATA_ROOT")
        if (
            not args.data_root
            and env_root
            and config.data.dataset_type == "polsess"
            and not Path(config.data.polsess.data_root).exists()
        ):
            print(
                f"The checkpoint's data root {config.data.polsess.data_root} does not exist here; "
                f"using POLSESS_DATA_ROOT={env_root}"
            )
            config.data.polsess.data_root = env_root
    else:
        config = Config()

    # Apply CLI overrides
    config = apply_cli_overrides(config, args)

    # Validate and return. validate_data_root() runs last, so --data-root (and a
    # --resume checkpoint recorded on another machine) can point the run at a
    # root that exists here.
    config.__post_init__()
    config.validate_data_root()
    return config


def load_config_for_run(sweep_config: Optional[dict] = None) -> Config:
    """Unified config loader for scripts and sweeps.

    If `sweep_config` is None the function parses CLI arguments via
    `get_config_from_args()` (so CLI and --config YAML are supported).

    If `sweep_config` is provided (for W&B sweeps), it loads the base YAML
    named by sweep_config['config'] (required) and then applies the sweep
    overrides found in the sweep config.

    Supported sweep override keys: the keys of OVERRIDE_MAP below (training,
    data and model_type fields under their own names), epochs (alias of
    num_epochs), model_B / model_H (ConvTasNet only), dropout, chunk_size,
    rnn_type. Note: dropout and chunk_size are routed to the active model's
    params (DPRNN, SepFormer, MossFormer2 or TF-MossFormer — where dropout
    maps to attn_dropout). A model_type without a block in the base YAML gets
    its default parameters.
    Any sweep key that isn't consumed by one of the mappings above (e.g. an
    architecture knob of a model without an override mapping) is reported via
    a warning rather than silently dropped.
    """
    if sweep_config is None:
        return get_config_from_args()

    if "config" not in sweep_config:
        raise ValueError(
            "The sweep config needs a 'config' parameter: the path of the base YAML "
            "(e.g. parameters: {config: {value: experiments/dprnn/dprnn_baseline.yaml}})."
        )
    config = load_config_from_yaml(sweep_config.get("config"))

    # Apply sweep overrides to config
    # Mapping: sweep_key -> (config_section, config_attr)
    OVERRIDE_MAP = {
        # Training hyperparameters
        "lr":                       (config.training, "lr"),
        "weight_decay":             (config.training, "weight_decay"),
        "grad_clip_norm":           (config.training, "grad_clip_norm"),
        "lr_factor":                (config.training, "lr_factor"),
        "lr_patience":              (config.training, "lr_patience"),
        "num_epochs":               (config.training, "num_epochs"),
        "seed":                     (config.training, "seed"),
        "use_amp":                  (config.training, "use_amp"),
        "optimizer":                (config.training, "optimizer"),
        "warmup_steps":             (config.training, "warmup_steps"),
        "early_stopping_patience":  (config.training, "early_stopping_patience"),
        "save_all_checkpoints":     (config.training, "save_all_checkpoints"),
        "curriculum_learning":      (config.training, "curriculum_learning"),
        "validation_variants":      (config.training, "validation_variants"),
        "per_variant_validation":   (config.training, "per_variant_validation"),
        "deterministic":            (config.training, "deterministic"),
        "device":                   (config.training, "device"),
        "torch_compile":            (config.training, "torch_compile"),
        "loss":                     (config.training, "loss"),
        "sa_tsdr_threshold_db":     (config.training, "sa_tsdr_threshold_db"),
        "sa_tsdr_equal_weight":     (config.training, "sa_tsdr_equal_weight"),
        "activity_patterns_start_epoch": (config.training, "activity_patterns_start_epoch"),
        "monitor_variants":         (config.training, "monitor_variants"),
        "save_every_epoch":         (config.training, "save_every_epoch"),
        "init_from":                (config.training, "init_from"),
        # Data
        "task":                     (config.data, "task"),
        "batch_size":               (config.data, "batch_size"),
        "sample_rate":              (config.data, "sample_rate"),
        "activity_patterns":        (config.data, "activity_patterns"),
        "level_imbalance_db":       (config.data, "level_imbalance_db"),
        # Model
        "model_type":               (config.model, "model_type"),
    }

    for key, (section, attr) in OVERRIDE_MAP.items():
        if key in sweep_config:
            setattr(section, attr, getattr(sweep_config, key))

    # A sweep's model_type may name a model without a block in the base YAML:
    # give it its default params before the nested overrides below look at it.
    config.model.__post_init__()

    # Special cases: "epochs" alias for "num_epochs"
    if "epochs" in sweep_config:
        config.training.num_epochs = sweep_config.epochs

    # Special cases: ConvTasNet architecture overrides (nested)
    if ("model_B" in sweep_config or "model_H" in sweep_config) and config.model.model_type != "convtasnet":
        raise ValueError(
            f"Sweep keys model_B / model_H set ConvTasNet's B / H, but model_type is "
            f"{config.model.model_type!r}."
        )
    if "model_B" in sweep_config:
        config.model.convtasnet.B = sweep_config.model_B
    if "model_H" in sweep_config:
        config.model.convtasnet.H = sweep_config.model_H

    # Special cases: DPRNN architecture overrides (nested)
    DPRNN_OVERRIDES = ["dropout", "chunk_size", "rnn_type"]
    for key in DPRNN_OVERRIDES:
        if key in sweep_config and config.model.dprnn is not None:
            setattr(config.model.dprnn, key, getattr(sweep_config, key))

    # Special cases: SepFormer architecture overrides (nested)
    # Note: hop_size is NOT set here even when chunk_size changes — it's an
    # inert field (SpeechBrain's Dual_Path_Model derives hop = K // 2
    # internally and never reads hop_size; see SepFormerParams).
    SEPFORMER_OVERRIDES = ["dropout", "chunk_size"]
    for key in SEPFORMER_OVERRIDES:
        if key in sweep_config and config.model.sepformer is not None:
            setattr(config.model.sepformer, key, getattr(sweep_config, key))

    # Special cases: MossFormer2 architecture overrides (nested)
    if "dropout" in sweep_config and config.model.mossformer2 is not None:
        config.model.mossformer2.attn_dropout = sweep_config.dropout

    # Special cases: TF-MossFormer architecture overrides (nested)
    if "dropout" in sweep_config and config.model.tf_mossformer is not None:
        config.model.tf_mossformer.attn_dropout = sweep_config.dropout

    # Warn on unconsumed sweep keys instead of silently dropping them (an
    # architecture knob without an override mapping above would otherwise
    # vanish with no error). "_"-prefixed keys are treated as
    # W&B-internal bookkeeping (e.g. "_wandb") and are not flagged.
    KNOWN_SWEEP_KEYS = (
        set(OVERRIDE_MAP)
        | {"config", "epochs", "model_B", "model_H"}
        | set(DPRNN_OVERRIDES)
        | set(SEPFORMER_OVERRIDES)
    )
    try:
        sweep_keys = set(sweep_config.keys())
    except (AttributeError, TypeError):
        sweep_keys = set()  # sweep_config doesn't support key iteration; nothing to check
    unconsumed = {k for k in sweep_keys if k not in KNOWN_SWEEP_KEYS and not k.startswith("_")}
    if unconsumed:
        warnings.warn(
            f"load_config_for_run: sweep config key(s) {sorted(unconsumed)} were not "
            "recognized by any override mapping and were silently ignored. If this is "
            "an architecture knob"
            ", add it to OVERRIDE_MAP or a model-specific "
            "overrides list in config.py.",
            UserWarning,
            stacklevel=2,
        )

    # Validate and return
    config.__post_init__()
    config.validate_data_root()
    return config
