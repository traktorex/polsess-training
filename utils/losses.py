"""SA-tSDR: source-aggregated, thresholded SDR loss for SB training with 0/1/2 active speakers.

Why not PIT SI-SDR. With activity-pattern augmentation (``data.activity_patterns``)
an SB training item may carry one active speaker (the other target slot is
all-zero) or none (background only). SI-SDR is undefined for a zero reference,
and it is scale-invariant on the active slots, so any term that rewards a
*quiet* spare output can be satisfied by a constant gain on one output slot that
the two-speaker items never penalise: a model trained with such a term can
learn a constant gain on one output slot instead of deciding whether a speaker
is present. Continuous speech separation (CSS) work uses scale-anchored losses for this
reason.

The loss here follows von Neumann et al., "SA-SDR: A novel loss function for
separation of meeting style data", ICASSP 2022 (arXiv:2110.15581), thresholded
variant. Per sample, with estimates e_i, targets t_j and a permutation p:

    SA-tSDR(p) = 10·log10( Σ_j ||t_j||² / ( Σ_j ||t_j − e_{p(j)}||² + τ·Σ_j ||t_j||² ) )
    loss       = − max_p SA-tSDR(p),      τ = 10^(−threshold_db / 10)

Energies are summed over the two slots BEFORE the ratio, so:
- a silent slot adds its output's energy to the error without needing a
  reference of its own: silence is rewarded until the spare output is roughly
  ``threshold_db`` below the active speech (the τ term caps the reward, as in
  MixIT's thresholded SNR);
- the loss is scale-dependent: an output at the wrong level costs on every
  item, so a slot-wise gain cannot hide.

Zero active targets (the ``none`` pattern: background only; also the corpus
rows whose two speaker files are both below the silence threshold, 89 of the
128,000 training rows of the paper's corpus) have no
reference energy at all, so the mixture stands in for it, following the
zero-reference term of Wisdom et al. (MixIT, NeurIPS 2020; FUSS, ICASSP 2021):

    loss_none = 10·log10( Σ_i ||e_i||² + τ·||x||² ) − 10·log10( τ·||x||² )

which is 0 for perfect silence and ``threshold_db`` for outputs at mixture
level. Only the loss uses it; SI-SDR-type metrics are undefined there.

Everything is computed in float32 with autocast disabled (the log of an energy
ratio is where bf16 hurts), on raw signals (no zero-mean, as in the paper).
"""

from typing import NamedTuple

import torch

# A target slot whose RMS is at or below this level (dB re full scale 1.0) is
# "silent": removed speakers are exact zeros; a few corpus rows hold defective
# near-silent speaker files, which must not become references. A scan of every
# training row of the paper's corpus found 101 of the 128,000 rows with a
# speaker file at or below this level as stored (both speakers in 89 rows, one
# in 12; 12 of the files are digital zero); every speaker file of its
# validation set is above −56 dBFS.
SILENT_RMS_DBFS = -60.0

DEFAULT_THRESHOLD_DB = 30.0

_EPS = 1e-8


class SATSDRResult(NamedTuple):
    """Outputs of ``sa_tsdr_loss`` (float32 tensors).

    loss:          scalar, batch mean of the per-sample loss (differentiable).
    perm:          [B, 2] long; perm[b, j] = index of the output assigned to
                   target slot j (for 1-active items the spare output goes to
                   the silent slot; for 0-active items the identity).
    active:        [B, 2] bool, target slots that carry speech.
    si_sdr:        [B, 2] SI-SDR (dB, zero-mean) of the assigned output per
                   ACTIVE slot, NaN elsewhere -- a metric, detached.
    spare_rel_db:  [B] for 1-active items: energy of the spare output relative
                   to the assigned speech output, dB; for 0-active items: total
                   output energy relative to the mixture; NaN for 2-active items.
    """

    loss: torch.Tensor
    perm: torch.Tensor
    active: torch.Tensor
    si_sdr: torch.Tensor
    spare_rel_db: torch.Tensor


def _energy(x: torch.Tensor) -> torch.Tensor:
    return (x**2).sum(dim=-1)


def _si_sdr(est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Zero-mean SI-SDR in dB over the last axis (Le Roux et al. 2019)."""
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)
    alpha = (est * ref).sum(-1, keepdim=True) / (_energy(ref).unsqueeze(-1) + _EPS)
    target = alpha * ref
    noise = est - target
    return 10 * torch.log10((_energy(target) + _EPS) / (_energy(noise) + _EPS))


def sa_tsdr_loss(
    estimates: torch.Tensor,
    targets: torch.Tensor,
    mixture: torch.Tensor,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    equal_weight: bool = False,
) -> SATSDRResult:
    """Source-aggregated thresholded SDR loss with PIT over two outputs.

    Args:
        estimates: model output, [B, 2, T].
        targets: references, [B, 2, T]; a removed speaker is an all-zero slot.
        mixture: model input, [B, T] (reference energy for 0-active items).
        threshold_db: τ = 10^(−threshold_db/10); the reward for making an
            output quieter saturates this many dB below the target energy.
        equal_weight: project variant (not in the paper). Each active slot is
            normalised by its target's RMS before aggregating, so a speaker 15 dB
            down weighs as much as the loud one instead of ~3 % of the target
            energy; still scale-dependent (not SI-SDR). False = the paper's loss.

    Returns:
        ``SATSDRResult`` (see its docstring).
    """
    if estimates.ndim != 3 or estimates.shape[1] != 2 or targets.shape != estimates.shape:
        raise ValueError(
            "sa_tsdr_loss expects estimates and targets of shape [B, 2, T], "
            f"got {tuple(estimates.shape)} and {tuple(targets.shape)}"
        )
    if mixture.shape != (estimates.shape[0], estimates.shape[2]):
        raise ValueError(
            f"mixture must be [B, T] = {(estimates.shape[0], estimates.shape[2])}, got {tuple(mixture.shape)}"
        )
    tau = 10.0 ** (-threshold_db / 10.0)

    with torch.autocast(device_type=estimates.device.type, enabled=False):
        est = estimates.float()
        tgt = targets.float()
        mix = mixture.float()
        B = est.shape[0]
        device = est.device

        active = (tgt**2).mean(dim=-1) > 10.0 ** (SILENT_RMS_DBFS / 10.0)  # [B, 2]
        n_active = active.sum(dim=1)  # [B]

        if equal_weight:
            # Each active target slot (and whatever output is assigned to it) is
            # divided by that target's RMS, so every speaker enters the aggregate
            # at unit energy; a silent slot is divided by the mean active RMS, so
            # the spare-output penalty stays relative to the speech level.
            rms = (tgt**2).mean(dim=-1).sqrt()  # [B, 2]
            n_act = n_active.clamp(min=1).to(rms.dtype)
            mean_act_rms = (rms * active).sum(dim=1) / n_act  # [B]
            slot_rms = torch.where(active, rms, mean_act_rms.unsqueeze(1))
            w2 = 1.0 / (slot_rms**2 + _EPS)  # [B, 2] squared weights per target slot
        else:
            w2 = torch.ones_like(tgt[..., 0])

        tgt_energy = (w2 * _energy(tgt)).sum(dim=1)  # [B]
        # Error energy for the two permutations: identity and swap.
        err_id = (w2 * _energy(tgt - est)).sum(dim=1)
        err_sw = (w2 * _energy(tgt - est.flip(1))).sum(dim=1)
        err = torch.stack([err_id, err_sw], dim=1)  # [B, 2]
        sa_tsdr = 10 * torch.log10((tgt_energy.unsqueeze(1) + _EPS) / (err + tau * tgt_energy.unsqueeze(1) + _EPS))
        best = sa_tsdr.argmax(dim=1)  # 0 = identity, 1 = swap
        loss_sdr = -sa_tsdr.gather(1, best.unsqueeze(1)).squeeze(1)  # [B]

        # Zero-active items: mixture-anchored silence penalty (FUSS L0).
        out_energy = _energy(est)  # [B, 2]
        mix_energy = _energy(mix)  # [B]
        loss_none = 10 * torch.log10(out_energy.sum(1) + tau * mix_energy + _EPS) - 10 * torch.log10(
            tau * mix_energy + _EPS
        )
        is_none = n_active == 0
        per_sample = torch.where(is_none, loss_none, loss_sdr)
        loss = per_sample.mean()

        # Assignment: perm[b, j] = output index for target slot j.
        swap = best == 1
        perm = torch.stack([swap.long(), 1 - swap.long()], dim=1)  # identity -> [0, 1], swap -> [1, 0]
        perm = torch.where(is_none.unsqueeze(1), torch.arange(2, device=device).expand(B, 2), perm)

        assigned = est.gather(1, perm.unsqueeze(-1).expand(-1, -1, est.shape[-1]))  # [B, 2, T] aligned to tgt
        si_sdr = _si_sdr(assigned, tgt).detach()
        si_sdr = torch.where(active, si_sdr, torch.full_like(si_sdr, float("nan")))

        assigned_energy = _energy(assigned).detach()  # [B, 2] in target-slot order
        spare_rel_db = torch.full((B,), float("nan"), device=device)
        one = n_active == 1
        if one.any():
            act_e = (assigned_energy * active).sum(1)
            spare_e = (assigned_energy * ~active).sum(1)
            spare_rel_db = torch.where(one, 10 * torch.log10((spare_e + _EPS) / (act_e + _EPS)), spare_rel_db)
        if is_none.any():
            spare_rel_db = torch.where(
                is_none, 10 * torch.log10((out_energy.sum(1).detach() + _EPS) / (mix_energy + _EPS)), spare_rel_db
            )

    return SATSDRResult(loss, perm, active, si_sdr, spare_rel_db)


def reorder_to_targets(estimates: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Permute [B, 2, T] estimates so that slot j holds the output assigned to target j."""
    return estimates.gather(1, perm.unsqueeze(-1).expand(-1, -1, estimates.shape[-1]))



class TwoSpeakerPITSISDR(torch.nn.Module):
    """PIT negative SI-SDR for two sources.

    Zero-mean SI-SDR as defined by Le Roux et al. (2019), eps 1e-8: mean over
    the batch of the better of the identity and swap assignments, ties to
    identity. Computed with element-wise ops only, like ``sa_tsdr_loss``.
    The PIT wrapper this replaces (an index table, an ``einsum`` over the
    pairwise matrix and ``scatter_``) was the last step before each of a series
    of GPU hangs on one of the machines that trained the paper's models (a
    10 GB desktop GPU under WSL2), in training and validation alike, while
    SA-tSDR training on the same machine never hung. Computed in float32 with
    autocast off.
    """

    EPS = 1e-8

    def _neg_sisdr(self, est, ref):
        est = est - est.mean(-1, keepdim=True)
        ref = ref - ref.mean(-1, keepdim=True)
        proj = (est * ref).sum(-1, keepdim=True) * ref / ((ref**2).sum(-1, keepdim=True) + self.EPS)
        ratio = (proj**2).sum(-1) / (((est - proj) ** 2).sum(-1) + self.EPS)
        return -10 * torch.log10(ratio + self.EPS)

    def forward(self, est_targets, targets, return_est=False):
        if est_targets.shape != targets.shape or targets.ndim != 3 or targets.shape[1] != 2:
            raise ValueError(f"expected [batch, 2, time] inputs, got {tuple(est_targets.shape)} and {tuple(targets.shape)}")
        with torch.autocast(device_type=est_targets.device.type, enabled=False):
            est, tgt = est_targets.float(), targets.float()
            identity = (self._neg_sisdr(est[:, 0], tgt[:, 0]) + self._neg_sisdr(est[:, 1], tgt[:, 1])) / 2
            swap = (self._neg_sisdr(est[:, 1], tgt[:, 0]) + self._neg_sisdr(est[:, 0], tgt[:, 1])) / 2
            swapped = swap < identity
            loss = torch.where(swapped, swap, identity).mean()
        if not return_est:
            return loss
        reordered = torch.where(swapped[:, None, None], est_targets.flip(1), est_targets)
        return loss, reordered
