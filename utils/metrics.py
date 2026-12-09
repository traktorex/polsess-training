"""Shared SI-SDR / SI-SDRi computation for one batch.

Single source of truth for the SI-SDRi mixture-baseline logic of
``evaluate.evaluate_model`` and ``Trainer._compute_sisdri``: both call this
helper, so ``val_sisdr`` and the evaluation numbers cannot drift apart.

The metric objects are passed in by the caller so this stays framework-light
and reuses the caller's already-instantiated (and correctly-placed) metrics:
``evaluate.py`` and the trainer each keep one ``ScaleInvariantSignalDistortionRatio``
and, for the SB task, one ``utils.losses.TwoSpeakerPITSISDR``.

Convention: SI-SDR as defined by Le Roux et al. (2019), i.e. both signals are
made zero-mean before the projection. ``TwoSpeakerPITSISDR`` does this;
torchmetrics' ``ScaleInvariantSignalDistortionRatio`` does not
(``zero_mean=False``). The helper refuses a metric constructed with
``zero_mean=False`` so the two terms cannot drift apart (with a non-zero-mean
mixture baseline, SI-SDRi on PolSESS comes out about 0.07 dB higher).
"""


def _require_zero_mean(si_sdr_metric):
    if not getattr(si_sdr_metric, "zero_mean", False):
        raise ValueError(
            "si_sdr_metric must be ScaleInvariantSignalDistortionRatio(zero_mean=True): "
            "the PIT loss zero-means its inputs, so the mixture baseline must too "
            "(see utils/metrics.py)."
        )


def compute_sisdr_and_sisdri(estimates, clean, mix, task, si_sdr_metric, pit_loss=None):
    """Compute batch-mean SI-SDR and SI-SDRi for one batch.

    Args:
        estimates: model output. [B, C, T] for SB, [B, T] or [B, 1, T] otherwise.
        clean: target(s). [B, C, T] for SB, [B, T] or [B, 1, T] otherwise.
        mix: input mixture, [B, T].
        task: "SB" (speaker separation, PIT) or "ES"/"EB" (enhancement).
        si_sdr_metric: a ``ScaleInvariantSignalDistortionRatio`` instance on the
            same device as the tensors.
        pit_loss: a ``TwoSpeakerPITSISDR`` instance; required for
            ``task == "SB"``, ignored otherwise.

    Returns:
        (si_sdr, si_sdri, reordered):
          - si_sdr (float): batch-mean SI-SDR of the estimate vs clean (dB).
          - si_sdri (float): si_sdr minus the mixture baseline (dB). The baseline
            is the per-speaker-averaged SI-SDR(mix, clean_spk) for SB, or
            SI-SDR(mix, clean) for enhancement.
          - reordered: for SB, the PIT-aligned estimates (aligned to ``clean``)
            so the caller can score PESQ/STOI on the matched permutation; for
            enhancement, the (possibly channel-squeezed) estimates unchanged.

    Inputs are trimmed to a common time length first (matches evaluate.py).
    """
    _require_zero_mean(si_sdr_metric)
    min_len = min(estimates.shape[-1], clean.shape[-1])
    estimates = estimates[..., :min_len]
    clean = clean[..., :min_len]
    mix = mix[..., :min_len]

    if task == "SB":
        if pit_loss is None:
            raise ValueError("pit_loss is required for task='SB'")
        loss, reordered = pit_loss(estimates, clean, return_est=True)
        si_sdr = -loss.item()

        mix_baseline = 0.0
        for spk in range(clean.shape[1]):
            mix_baseline += si_sdr_metric(mix, clean[:, spk]).item()
        mix_baseline /= clean.shape[1]

        si_sdri = si_sdr - mix_baseline
        return si_sdr, si_sdri, reordered

    # Enhancement (ES / EB): standard SI-SDR against the single target.
    if clean.dim() == 3 and clean.shape[1] == 1:
        clean = clean.squeeze(1)
    if estimates.dim() == 3 and estimates.shape[1] == 1:
        estimates = estimates.squeeze(1)

    si_sdr = si_sdr_metric(estimates, clean).item()
    si_sdr_mix = si_sdr_metric(mix, clean).item()
    si_sdri = si_sdr - si_sdr_mix
    return si_sdr, si_sdri, estimates


def compute_active_slot_sisdr_and_sisdri(result, clean, mix, si_sdr_metric):
    """SB training metrics under the SA-tSDR loss (``utils.losses.sa_tsdr_loss``).

    The loss result already holds the PIT assignment and the SI-SDR of every
    ACTIVE target slot (a removed speaker's slot has no SI-SDR). SI-SDRi needs
    the mixture baseline over the same slots, computed here one slot at a time
    so a silent slot never enters the torchmetrics batch mean.

    Each item with at least one active slot contributes the mean over its
    active slots; the batch values are the mean over those items, so a batch's
    numbers can be weighted by the returned item count and an epoch mean is a
    mean over items whatever the batch size. On a batch where every item has
    two speakers the two numbers equal those of
    ``compute_sisdr_and_sisdri(task="SB")`` up to float summation order.

    Args:
        result: ``SATSDRResult`` for this batch.
        clean: targets, [B, 2, T].
        mix: input mixture, [B, T].
        si_sdr_metric: ``ScaleInvariantSignalDistortionRatio(zero_mean=True)``.

    Returns:
        (si_sdr, si_sdri, n_items): n_items = items with an active slot; the
        means are None when there is none.
    """
    _require_zero_mean(si_sdr_metric)
    item_sisdr, item_sisdri = [], []
    for b in range(result.active.shape[0]):
        slots = result.active[b].nonzero().flatten().tolist()
        if not slots:
            continue
        si_sdr = result.si_sdr[b, slots].mean().item()
        baseline_sum = 0.0
        for j in slots:
            baseline_sum += si_sdr_metric(mix[b : b + 1], clean[b : b + 1, j]).item()
        item_sisdr.append(si_sdr)
        item_sisdri.append(si_sdr - baseline_sum / len(slots))
    if not item_sisdr:
        return None, None, 0
    n_items = len(item_sisdr)
    return sum(item_sisdr) / n_items, sum(item_sisdri) / n_items, n_items
