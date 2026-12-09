# polsess-training

Training, evaluation, and export code for the speech separation models in:

> Michał Dębski, Mariusz Kleć, Krzysztof Szklanny, "Diarization-Guided Speech
> Separation for Improving Automatic Speech Recognition in Conversational Audio
> Recordings". Journal and DOI will be added on publication.

Includes the training loop, Pol-SESS (simulated two-speaker mixtures of Polish
and other-language speech) corpus loader, evaluation and model export scripts,
five separation architectures, and experiment configs (including the two paper
models).

Sibling repositories:

- [polsess-models](https://github.com/traktorex/polsess-models) — released
  model weights and Python inference package.
- [PolSESS-revised](https://github.com/traktorex/PolSESS-revised) — Pol-SESS
  corpus generator.

## Install

Tested on Linux with Python 3.12 (PyTorch 2.14 and CPU PyTorch 2.15); the
paper's models were trained on an RTX 3080.

System prerequisites: FFmpeg 4–9 shared libraries (used by TorchCodec /
torchaudio; on Ubuntu: `sudo apt-get install ffmpeg`) and a C compiler (to
build `pesq`).

```bash
git clone https://github.com/traktorex/polsess-training
cd polsess-training
python -m venv .venv && source .venv/bin/activate
# Without a GPU, first: pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio torchcodec
pip install -r requirements.txt
```

For exact pinned versions from a passing test environment, install
`requirements-tested.txt` (see its header command).

The paper's configs require **PyTorch >= 2.14** when compiled (`torch.compile`
fails on TF-MossFormer's 16 kHz validation graph in PyTorch 2.11). On older
PyTorch (or without compilation), disable compilation with `--no-compile` or
`training.torch_compile: false`.

## Getting the data

Generate the Pol-SESS corpus with
[PolSESS-revised](https://github.com/traktorex/PolSESS-revised) (MATLAB and
the source datasets listed in its README).

PolSESS-revised renders one subset (`train`, `val`, or `test`) per run, with
indoor (reverberant), outdoor (no added reverb), or both scene types; the paper
used separate indoor and outdoor runs per subset. Use
`scripts/prepare_corpus.py` once per subset to merge those runs into the single
directory and index CSV the loader expects (interleaves rows across runs, links
or copies audio into `<dest>/<subset>/`, writes the index CSV, and verifies all
referenced files exist):

```bash
python scripts/prepare_corpus.py --subset train --dest /data/MyPolSESS \
    --run <train indoor audio folder> <its csv> --run <train outdoor audio folder> <its csv>
python scripts/prepare_corpus.py --subset val --dest /data/MyPolSESS \
    --run <val indoor audio folder> <its csv> --run <val outdoor audio folder> <its csv> \
    --subsample <N> --seed 42
python scripts/prepare_corpus.py --subset test --dest /data/MyPolSESS \
    --run <test indoor audio folder> <its csv> --run <test outdoor audio folder> <its csv>
```

`--subsample N` draws `N` rows stratified across input runs (e.g., for a
smaller validation set). Pass the resulting corpus path via `--data-root` or
`POLSESS_DATA_ROOT`.

**Paper corpus recipe:** 16 kHz, merged from one indoor and one outdoor run per
subset (50/50 indoor/outdoor; alternating rows for train and test): 128,000
train, 1,000 validation (stratified-subsampled from a larger validation
render), and 12,800 test mixtures. New renders follow the same recipe rather
than reproducing the exact paper mixtures.

**Expected layout per subset** (`train/`, `val/`, `test/`): audio directories
`mix/`, `clean/`, `scene/`, `event/` (plus `sp1_reverb/`, `sp2_reverb/`,
`ev_reverb/` for indoor rows, identified by a non-empty `reverbForSpeaker1`
column) and index CSV `corpus_<folder>_<subset>_final.csv` (the loader also
accepts any unique `corpus_*_<subset>_final.csv`). `data.train_max_samples: N`
takes the first `N` training rows. The loader verifies the first mixture's
sampling rate against `data.sample_rate`.

**MM-IPC variants:** During training and evaluation, the loader builds
eight background conditions via Mix Modification by Inverted Phase Cancellation
(subtracting stored layers from the full mix): `SER`, `SR`, `ER`, `R`, `C` on
indoor rows and `SE`, `S`, `E`, `C` on outdoor rows (letters name the layers
kept: `S` = scene, `E` = event, `R` = reverb; `C` keeps clean speech only).

**Optional corpus checks** (CPU, `--data-root <corpus>`):

- `scripts/audit_mmipc.py` — verifies MM-IPC layer subtraction matches the
  mixture up to 16-bit rounding.
- `scripts/audit_split_leakage.py` — verifies no source recording is shared
  between `train` and `val`/`test` (expects the
  `corpus_<folder>_<subset>_final.csv` naming; exits non-zero on leakage or
  missing/mismatched metadata columns).

## Training the paper's models

| Released model (`polsess-models`) | Config |
|---|---|
| `tf-mossformer-s-16k` (main) | `experiments/tf_mossformer/s_128k_16kHz_css_imb10.yaml` |
| `tf-mossformer-s-16k-c-only` (clean variant `C` only) | `experiments/tf_mossformer/s_128k_16kHz_css_imb10_Conly_cval.yaml` |

```bash
python train.py --config experiments/tf_mossformer/s_128k_16kHz_css_imb10.yaml \
    --data-root /data/MyPolSESS --no-wandb
```

Both configs train TF-MossFormer S (5.92 M parameters) at 16 kHz on 128,000
training mixtures: SA-tSDR loss (Source-Aggregated thresholded SDR, 30 dB
threshold — handles silent targets where SI-SDR is undefined), speaker activity
patterns from epoch 3 (randomly gating speakers into `both_full` (both
throughout), `turn` (hand-over with overlap), `lone_core` (hand-over with a
gap), `single` (one speaker), or `none` (background only)), up to 10 dB level
imbalance (one speaker attenuated by up to 10 dB), AdamW (`lr: 2.5e-4`, 4,000
warm-up steps), batch size 1, seed 42. The comparison model trains on variant
`C` only (one-stage `curriculum_learning`) and monitors `C`
(`monitor_variants: [C]`).

Activity patterns `turn` and `lone_core` require clips >= 3.5 s (the loader
refuses shorter clips; `MIN_TURN_CLIP_S` in `datasets/polsess_dataset.py`;
generator default is 4 s).

**Runtime:** Batch size 2 exceeds 10 GB VRAM at 16 kHz, so training uses batch
size 1 (~6.5 hours per epoch on an RTX 3080 (10 GB) with `torch.compile`).
Per-epoch validation runs with `per_variant_validation` enabled (all eight
variants over the 50/50 split: 4,500 forward passes on a 1,000-item val set)
plus 1,000 CSS (continuous speech separation) diagnostic validation passes (see
[Code layout](#code-layout)); set `data.val_max_samples: N` to cap both.

**Checkpoints** are written to `checkpoints/<model_type>/<task>/<run_name>/`
(task codes: `SB` separate both speakers; `ES`/`EB` enhance one speaker or both
as a single output). Both paper configs set `save_every_epoch: true`, writing
`tf_mossformer_SB_epoch<N>.pt` (1-based), `tf_mossformer_SB_best.pt` (best
validation score), and `tf_mossformer_SB_last.pt` (overwritten after each
epoch, before validation). Checkpoint metadata and `separator.json` store
0-based epoch indices (printed by `evaluate.py` and the export script).

**Released checkpoints:** `tf-mossformer-s-16k` is epoch 36
(`tf_mossformer_SB_epoch36.pt`, stored `epoch: 35`);
`tf-mossformer-s-16k-c-only` is epoch 22 (`tf_mossformer_SB_epoch22.pt`,
stored `epoch: 21`).

*Metadata note:* checkpoints and `run_manifest.yaml` embed hostname, CLI
arguments, git commit, and library versions; `separator.json` records the
source checkpoint path and SHA-256.

**Optional arguments:**

- `--data-root <corpus>` (or `POLSESS_DATA_ROOT`): path to the Pol-SESS corpus
  root (required unless set in the config YAML).
- `--no-wandb`: disable [Weights & Biases](https://wandb.ai) logging (enabled
  by default; otherwise run `wandb login` first). Set `training.log_file` in
  the config to also append logs to a file.
- `--resume <checkpoint>`: resume training. Use `<model>_<task>_last.pt` to
  continue where a run stopped (validates that epoch first, then continues).
  `num_epochs` counts additional epochs. If `--config` is omitted, the
  checkpoint's config is reused.
- `--overwrite`: allow starting a fresh run in a directory that already holds
  checkpoints for the same model and task (deletes `<model_type>_<task>_*.pt`
  right before training starts, after the one-batch validation pre-flight
  check). Directories with checkpoints of another model or task are still
  refused.
- `--no-compile`, `--no-amp`, `--seed`, `--save-dir`: see `python train.py --help`.

CPU execution (`training.device: cpu`) is supported for testing.

## Evaluating

Evaluate a training checkpoint on all eight Pol-SESS test variants:

```bash
python evaluate.py --checkpoint checkpoints/tf_mossformer/SB/<run>/tf_mossformer_SB_epoch36.pt \
    --data-root /data/MyPolSESS --output results.csv
```

Evaluate a released model (pass the unpacked release directory from
[polsess-models releases](https://github.com/traktorex/polsess-models/releases),
containing `weights.safetensors` and `separator.json`):

```bash
python evaluate.py --bundle ./tf-mossformer-s-16k --data-root /data/MyPolSESS --output results.csv
```

Evaluation runs at batch size 1 in float32 and reports SI-SDR, SI-SDRi, PESQ,
and STOI per variant plus their unweighted mean (`SER`, `SR`, `ER`, `R` on
indoor rows; `SE`, `S`, `E` on outdoor rows; `C` on all rows). Sampling rate is
read from the checkpoint or bundle and must match the corpus.

Key flags:

- `--no-pesq --no-stoi`: skip perceptual metrics for faster evaluation.
- `--max-samples N`: cap evaluated rows per variant.
- `--device cpu`: run on CPU.
- `--output <csv>`: write per-variant means (overwrites).
- `--per-sample-output <csv>`: write one row per scored item (`run`, `source`,
  `variant`, `sample_idx`, `si_sdr`, `si_sdri`, `pesq`, `stoi`; overwrites).
  `sample_idx` is the 0-based index within the rows admitted by that variant in
  corpus CSV row order (shared across indoor variants, shared across outdoor
  variants, and equal to the corpus row index for `C`).
- `--dataset librimix --librimix-root <path>`: evaluate a two-speaker (`SB`)
  model on Libri2Mix (`<path>` is the root directory containing `wav8k/` or
  `wav16k/`).

`evaluate.py` also accepts `--config` for overrides such as DataLoader workers
(default 4 via `data.num_workers`; when passing `--config` alongside
`--checkpoint`, also pass `--task` or set `data.task` in that config).

**Interactive inspection:** `test_model_interactive.ipynb` loads a checkpoint
or bundle, separates a test mixture or custom audio file, and plots waveforms,
spectrograms, and scores. Extra packages:
`pip install jupyter ipywidgets matplotlib librosa`.

## Exporting a model for polsess-models

```bash
python scripts/export_separator.py --checkpoint <checkpoint.pt> --out <bundle_dir>
```

Writes `weights.safetensors` and `separator.json` (CPU by default; pass
`--device cuda` for GPU), reloads the bundle to verify exact output parity with
the checkpoint, and cleans up on failure. Load the bundle with
`polsess_models.load_separator`. Single-output models (`ES`, `EB`) record
`n_src: 1` and return `[batch, time]`.

## Other architectures

`train.py` also supports ConvTasNet, DPRNN, SepFormer (wrappers over
[SpeechBrain](https://github.com/speechbrain/speechbrain)), MossFormer2, and
TF-MossFormer. One reference config per architecture and size is included:

| Config | Architecture | Parameters | Sampling rate |
|---|---|---:|---|
| `experiments/tf_mossformer/s_128k_16kHz_final.yaml` | TF-MossFormer S, PIT SI-SDR, no activity patterns | 5.92 M | 16 kHz |
| `experiments/mossformer2/6-final-training/128k_matched_16kHz_final.yaml` | MossFormer2, 11 blocks | 26.43 M | 16 kHz |
| `experiments/mossformer2/6-final-training/128k_full_16kHz_final.yaml` | MossFormer2, 24 blocks | 55.75 M | 16 kHz |
| `experiments/tf_mossformer/s_8k.yaml` | TF-MossFormer S | 5.92 M | 8 kHz |
| `experiments/tf_mossformer/m_8k.yaml` | TF-MossFormer M | 17.34 M | 8 kHz |
| `experiments/tf_mossformer/l_8k.yaml` | TF-MossFormer L | 26.00 M | 8 kHz |
| `experiments/sepformer/sepformer_baseline_positionalenc.yaml` | SepFormer | 25.68 M | 8 kHz |
| `experiments/dprnn/dprnn_baseline.yaml` | DPRNN | 2.61 M | 8 kHz |
| `experiments/convtasnet/sb_task.yaml` | ConvTasNet | 8.71 M | 8 kHz |

Notes:

- Treat these as starting points, not tuned recipes for published numbers.
- The 8 kHz configs require an 8 kHz Pol-SESS corpus (encoder/STFT sizes are in
  samples; the loader rejects sample-rate mismatches).
- In config/run names (`16k_...`, `128k_...`, W&B project `...-real16k`),
  `16k`/`128k` denotes training mixtures (`data.train_max_samples`), while
  `16kHz`/`8k` denotes sampling rate.
- TF-MossFormer M and L are ~2.5% larger than the TF-MossFormer paper's stated
  counts (whose own table figures are internally inconsistent).
- Training reads only the Pol-SESS layout (Libri2Mix is evaluation-only).
- Sweeps: `train_sweep.py` runs a [W&B sweep](https://docs.wandb.ai/guides/sweeps)
  (example: `sweeps/1-baselines-SB/dprnn.yaml`; set the corpus via
  `data.polsess.data_root` or `POLSESS_DATA_ROOT`, as `train_sweep.py` has no
  `--data-root`).

## Code layout

- `config.py` — dataclass configs (`DataConfig`, `ModelConfig`,
  `TrainingConfig`). Precedence: defaults < `POLSESS_DATA_ROOT` < YAML < CLI.
- `datasets/polsess_dataset.py` — Pol-SESS loader, MM-IPC augmentation,
  activity patterns, and level imbalance.
- `datasets/css_validation.py`, `utils/css_metrics.py` — diagnostic CSS
  validation on turn/single/background windows when activity patterns are
  enabled (not used for model selection).
- `utils/losses.py`, `utils/metrics.py` — SA-tSDR loss, two-speaker PIT SI-SDR,
  and SI-SDRi.
- `training/trainer.py`, `training/setup.py` — training loop (AMP, gradient
  accumulation, warm-up, LR schedule, early stopping, checkpointing, resume)
  and loader/trainer builders.
- `models/` — architectures and `models/factory.py` (config-based builder).

## Tests

```bash
pytest
```

Requires no dataset or GPU. In the `requirements-tested.txt` environment
(Python 3.12, CPU PyTorch 2.15): 697 passed, 3 skipped (2 CUDA, 1 requiring
`POLSESS_DATA_ROOT`).

## Relation to polsess-models

[polsess-models](https://github.com/traktorex/polsess-models) is the
pip-installable inference package for released models; `polsess-training` is
run directly from a clone. This repository's `models/` directory matches
polsess-models version 0.1.4 file for file, plus `models/factory.py`.

## Known behaviours

Preserved to match the code that trained the released models:

- **Best checkpoint vs. LR schedule:** `*_best.pt` updates on any validation
  score increase; `ReduceLROnPlateau` requires a relative improvement `> 1e-4`
  (default threshold), so `*_best.pt` can update on an epoch the scheduler
  counts as non-improving.
- **Per-epoch re-seeding:** The training stream (order, variant, and
  activity-pattern draws) re-seeds each epoch from `(seed, epoch)` so resumed
  runs match uninterrupted runs.
- **Provenance:** The released models were trained from a working copy with
  uncommitted local edits; this repository holds that code as committed
  afterwards (reproducing their logged training behaviour), not a bit-exact
  training record.

## Licence

Code: Apache License 2.0 ([LICENSE](LICENSE)); vendored third-party code keeps
its own licence ([THIRD_PARTY.md](THIRD_PARTY.md)). Released model weights live
in `polsess-models` under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Citation

Please cite the paper listed at the top of this page. A BibTeX entry will be
added on publication.

## Maintenance

Published export of an internal development repository. Issues are welcome;
accepted PR changes are applied upstream and included in the next export.
