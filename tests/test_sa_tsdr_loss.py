"""Tests for the SA-tSDR loss (utils/losses.py): PIT over two outputs with
0, 1 or 2 active target slots. Hand-computed values follow the formula in the
module docstring. CPU-only."""

import math

import pytest
import torch

from utils.losses import (
    DEFAULT_THRESHOLD_DB,
    SILENT_RMS_DBFS,
    TwoSpeakerPITSISDR,
    reorder_to_targets,
    sa_tsdr_loss,
)

T = 1600


def _noise(*shape, seed=0, scale=0.3):
    g = torch.Generator().manual_seed(seed)
    return scale * torch.randn(*shape, generator=g)


def _energy(x):
    return float((x.double() ** 2).sum())


def _hand_sa_tsdr(est, tgt, perm, threshold_db=DEFAULT_THRESHOLD_DB):
    """-SA-tSDR of one item for a given assignment perm[j] = output for target j."""
    tau = 10 ** (-threshold_db / 10)
    e_t = sum(_energy(tgt[j]) for j in range(2))
    err = sum(_energy(tgt[j] - est[perm[j]]) for j in range(2))
    return -10 * math.log10(e_t / (err + tau * e_t))


def _one_active_item(gain, seed=0, speech_noise=0.1):
    """Target speech in slot 0 (slot 1 silent); the model puts the speech (plus a
    little noise) on output 1 and ``gain`` * noise on the spare output 0."""
    speech = _noise(T, seed=seed)
    tgt = torch.stack([speech, torch.zeros(T)])
    est = torch.stack([gain * _noise(T, seed=seed + 1), speech + speech_noise * _noise(T, seed=seed + 2)])
    mix = speech + _noise(T, seed=seed + 3)
    return est, tgt, mix


# ---------------------------------------------------------------------------
# Shapes / validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("est_shape,tgt_shape,mix_shape", [
    ((2, 3, T), (2, 3, T), (2, T)),   # three outputs
    ((2, T), (2, T), (2, T)),         # 2-D
    ((2, 2, T), (2, 2, T - 1), (2, T)),  # target length mismatch
    ((2, 2, T), (2, 2, T), (2, 1, T)),   # mixture not [B, T]
    ((2, 2, T), (2, 2, T), (3, T)),      # mixture batch mismatch
])
def test_shape_validation(est_shape, tgt_shape, mix_shape):
    with pytest.raises(ValueError):
        sa_tsdr_loss(torch.randn(est_shape), torch.randn(tgt_shape), torch.randn(mix_shape))


def test_output_shapes_and_dtypes():
    est, tgt = torch.randn(3, 2, T), torch.randn(3, 2, T)
    r = sa_tsdr_loss(est, tgt, tgt.sum(1))
    assert r.loss.shape == () and r.loss.dtype == torch.float32
    assert r.perm.shape == (3, 2) and r.perm.dtype == torch.long
    assert r.active.shape == (3, 2) and r.active.dtype == torch.bool
    assert r.si_sdr.shape == (3, 2)
    assert r.spare_rel_db.shape == (3,)


# ---------------------------------------------------------------------------
# Two active speakers
# ---------------------------------------------------------------------------

def test_two_active_picks_permutation_and_matches_hand_formula():
    tgt = _noise(2, 2, T, seed=1)
    est = tgt.clone() + 0.1 * _noise(2, 2, T, seed=2)
    est[0] = est[0].flip(0)  # item 0: outputs swapped
    mix = tgt.sum(1)
    r = sa_tsdr_loss(est, tgt, mix)
    assert r.perm.tolist() == [[1, 0], [0, 1]]
    assert r.active.all()
    assert torch.isnan(r.spare_rel_db).all()
    expected = (_hand_sa_tsdr(est[0], tgt[0], [1, 0]) + _hand_sa_tsdr(est[1], tgt[1], [0, 1])) / 2
    assert r.loss.item() == pytest.approx(expected, abs=1e-4)
    # The chosen permutation is the better one.
    assert _hand_sa_tsdr(est[0], tgt[0], [1, 0]) < _hand_sa_tsdr(est[0], tgt[0], [0, 1])


def test_two_active_scale_dependent_but_si_sdr_is_not():
    tgt = _noise(1, 2, T, seed=3)
    est = tgt + 0.05 * _noise(1, 2, T, seed=4)
    mix = tgt.sum(1)
    base = sa_tsdr_loss(est, tgt, mix)
    quieter = est.clone()
    quieter[:, 0] *= 0.5
    scaled = sa_tsdr_loss(quieter, tgt, mix)
    assert scaled.loss.item() > base.loss.item() + 1.0  # a wrong level costs
    torch.testing.assert_close(scaled.si_sdr, base.si_sdr, atol=1e-3, rtol=0)
    assert torch.equal(scaled.perm, base.perm)


def test_perfect_estimate_saturates_at_threshold():
    tgt = _noise(1, 2, T, seed=5)
    for thr in (20.0, 30.0):
        r = sa_tsdr_loss(tgt.clone(), tgt, tgt.sum(1), threshold_db=thr)
        assert r.loss.item() == pytest.approx(-thr, abs=1e-3)


# ---------------------------------------------------------------------------
# One active speaker
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("active_slot", [0, 1])
def test_one_active_assignment_and_metrics(active_slot):
    est, tgt, mix = _one_active_item(gain=0.1)
    if active_slot == 1:
        tgt = tgt.flip(0)
    r = sa_tsdr_loss(est.unsqueeze(0), tgt.unsqueeze(0), mix.unsqueeze(0))
    # The speech output (index 1) goes to the active slot, the spare to the silent one.
    assert r.perm[0, active_slot].item() == 1
    assert r.perm[0, 1 - active_slot].item() == 0
    assert r.active[0].tolist() == [active_slot == 0, active_slot == 1]
    assert math.isnan(r.si_sdr[0, 1 - active_slot].item())
    assert r.si_sdr[0, active_slot].item() > 15
    expected_rel = 10 * math.log10(_energy(est[0]) / _energy(est[1]))
    assert r.spare_rel_db[0].item() == pytest.approx(expected_rel, abs=1e-3)
    perm = r.perm[0].tolist()
    assert r.loss.item() == pytest.approx(_hand_sa_tsdr(est, tgt, perm), abs=1e-4)


def test_one_active_loss_decreases_as_spare_goes_silent_and_saturates():
    losses = []
    for gain in (1.0, 0.3, 0.1, 0.03, 0.01, 0.0):
        est, tgt, mix = _one_active_item(gain)
        losses.append(sa_tsdr_loss(est.unsqueeze(0), tgt.unsqueeze(0), mix.unsqueeze(0)).loss.item())
    assert all(a > b for a, b in zip(losses, losses[1:])), losses
    assert losses[-2] - losses[-1] < 0.1  # the threshold caps the reward

    # A perfect speech output with a silent spare sits exactly at -threshold_db.
    est, tgt, mix = _one_active_item(0.0, speech_noise=0.0)
    r = sa_tsdr_loss(est.unsqueeze(0), tgt.unsqueeze(0), mix.unsqueeze(0))
    assert r.loss.item() == pytest.approx(-DEFAULT_THRESHOLD_DB, abs=1e-3)


def test_near_silent_target_counts_as_silent():
    est, tgt, mix = _one_active_item(gain=0.1)
    tgt = tgt.clone()
    # -70 dBFS RMS: below SILENT_RMS_DBFS, not speech.
    level = 10 ** (-70 / 20)
    tgt[1] = level * torch.sign(_noise(T, seed=9))
    assert 10 * math.log10(float((tgt[1] ** 2).mean())) < SILENT_RMS_DBFS
    r = sa_tsdr_loss(est.unsqueeze(0), tgt.unsqueeze(0), mix.unsqueeze(0))
    assert r.active[0].tolist() == [True, False]
    assert math.isfinite(r.spare_rel_db[0].item())
    # -50 dBFS is above the floor: active.
    tgt[1] = 10 ** (-50 / 20) * torch.sign(_noise(T, seed=9))
    assert sa_tsdr_loss(est.unsqueeze(0), tgt.unsqueeze(0), mix.unsqueeze(0)).active[0].tolist() == [True, True]


# ---------------------------------------------------------------------------
# Zero active speakers
# ---------------------------------------------------------------------------

def test_zero_active_loss_and_spare_rel():
    mix = _noise(1, T, seed=11)
    tgt = torch.zeros(1, 2, T)

    silent = sa_tsdr_loss(torch.zeros(1, 2, T), tgt, mix)
    assert silent.loss.item() == pytest.approx(0.0, abs=1e-4)
    assert silent.perm.tolist() == [[0, 1]]
    assert not silent.active.any()
    assert torch.isnan(silent.si_sdr).all()

    at_mix = sa_tsdr_loss(torch.stack([mix[0], torch.zeros(T)]).unsqueeze(0), tgt, mix)
    tau = 10 ** (-DEFAULT_THRESHOLD_DB / 10)
    assert at_mix.loss.item() == pytest.approx(10 * math.log10((1 + tau) / tau), abs=1e-3)  # ~threshold_db
    assert at_mix.loss.item() == pytest.approx(DEFAULT_THRESHOLD_DB, abs=0.01)
    assert at_mix.spare_rel_db[0].item() == pytest.approx(0.0, abs=1e-4)

    halves = sa_tsdr_loss(torch.stack([mix[0] / 2, mix[0] / 2]).unsqueeze(0), tgt, mix)
    assert halves.spare_rel_db[0].item() == pytest.approx(10 * math.log10(0.5), abs=1e-4)


def test_mixed_batch_is_mean_of_per_sample_losses():
    two_tgt = _noise(2, T, seed=20)
    two_est = two_tgt + 0.2 * _noise(2, T, seed=21)
    one_est, one_tgt, one_mix = _one_active_item(gain=0.2, seed=30)
    zero_mix = _noise(T, seed=40)
    zero_est = 0.1 * _noise(2, T, seed=41)
    est = torch.stack([two_est, one_est, zero_est])
    tgt = torch.stack([two_tgt, one_tgt, torch.zeros(2, T)])
    mix = torch.stack([two_tgt.sum(0), one_mix, zero_mix])

    r = sa_tsdr_loss(est, tgt, mix)
    singles = [sa_tsdr_loss(est[i : i + 1], tgt[i : i + 1], mix[i : i + 1]).loss for i in range(3)]
    assert r.loss.item() == pytest.approx(sum(s.item() for s in singles) / 3, abs=1e-4)
    assert r.active.sum(1).tolist() == [2, 1, 0]
    assert math.isnan(r.spare_rel_db[0].item())
    assert math.isfinite(r.spare_rel_db[1].item()) and math.isfinite(r.spare_rel_db[2].item())


# ---------------------------------------------------------------------------
# Gradients, autocast, reorder
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("equal_weight", [False, True])
def test_gradients_finite_including_exact_silence(equal_weight):
    one_est, one_tgt, one_mix = _one_active_item(gain=0.0)
    est = torch.stack([one_est, torch.zeros(2, T), _noise(2, T, seed=50)]).requires_grad_(True)
    tgt = torch.stack([one_tgt, torch.zeros(2, T), _noise(2, T, seed=51)])
    mix = torch.stack([one_mix, _noise(T, seed=52), tgt[2].sum(0)])
    r = sa_tsdr_loss(est, tgt, mix, equal_weight=equal_weight)
    assert torch.isfinite(r.loss)
    r.loss.backward()
    assert torch.isfinite(est.grad).all()
    assert est.grad.abs().sum() > 0


def test_bf16_autocast_on_cpu_computes_in_float32():
    est, tgt, mix = _one_active_item(gain=0.1)
    est_bf16 = est.unsqueeze(0).bfloat16().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        r = sa_tsdr_loss(est_bf16, tgt.unsqueeze(0).bfloat16(), mix.unsqueeze(0).bfloat16())
    assert r.loss.dtype == torch.float32
    assert r.si_sdr.dtype == torch.float32 and r.spare_rel_db.dtype == torch.float32
    assert torch.isfinite(r.loss)
    ref = sa_tsdr_loss(est_bf16.detach().float(), tgt.unsqueeze(0).bfloat16().float(), mix.unsqueeze(0).bfloat16().float())
    assert r.loss.item() == pytest.approx(ref.loss.item(), abs=1e-4)
    r.loss.backward()
    assert est_bf16.grad is not None and torch.isfinite(est_bf16.grad.float()).all()


def test_reorder_to_targets_aligns_outputs():
    est = torch.arange(2 * 2 * 3, dtype=torch.float32).reshape(2, 2, 3)
    perm = torch.tensor([[1, 0], [0, 1]])
    out = reorder_to_targets(est, perm)
    assert torch.equal(out[0, 0], est[0, 1]) and torch.equal(out[0, 1], est[0, 0])
    assert torch.equal(out[1], est[1])

    # With the loss's own perm the reordered outputs line up with the targets.
    tgt = _noise(1, 2, T, seed=60)
    swapped = tgt.flip(1) + 0.05 * _noise(1, 2, T, seed=61)
    r = sa_tsdr_loss(swapped, tgt, tgt.sum(1))
    aligned = reorder_to_targets(swapped, r.perm)
    assert _energy(aligned - tgt) < _energy(swapped - tgt) / 100


# ---------------------------------------------------------------------------
# equal_weight (project variant)
# ---------------------------------------------------------------------------

def test_equal_weight_false_is_the_default():
    est, tgt = _noise(3, 2, T, seed=70), _noise(3, 2, T, seed=71)
    tgt[1, 1] = 0.0  # one 1-active item
    a = sa_tsdr_loss(est, tgt, tgt.sum(1))
    b = sa_tsdr_loss(est, tgt, tgt.sum(1), equal_weight=False)
    assert torch.equal(a.loss, b.loss) and torch.equal(a.perm, b.perm)


def test_equal_weight_matches_hand_formula_on_unit_rms_targets():
    # Targets normalised to unit RMS: the weights are 1, so both forms agree.
    tgt = _noise(1, 2, T, seed=72)
    tgt = tgt / (tgt**2).mean(-1, keepdim=True).sqrt()
    est = tgt + 0.2 * _noise(1, 2, T, seed=73)
    a = sa_tsdr_loss(est, tgt, tgt.sum(1))
    b = sa_tsdr_loss(est, tgt, tgt.sum(1), equal_weight=True)
    assert b.loss.item() == pytest.approx(a.loss.item(), abs=1e-4)


def test_equal_weight_makes_a_quiet_speaker_count():
    # Speaker B 20 dB down; the model drops B entirely. The paper's aggregate
    # barely notices (B is ~1 % of the target energy), the equal-weight form does.
    tgt = _noise(1, 2, T, seed=74)
    tgt[:, 1] *= 0.1
    est = tgt.clone()
    est[:, 0] += 0.3 * _noise(1, T, seed=75)  # A at ~10 dB, the realistic regime
    dropped = est.clone()
    dropped[:, 1] = 0.0
    mix = tgt.sum(1)
    d_paper = sa_tsdr_loss(dropped, tgt, mix).loss - sa_tsdr_loss(est, tgt, mix).loss
    d_equal = (sa_tsdr_loss(dropped, tgt, mix, equal_weight=True).loss
               - sa_tsdr_loss(est, tgt, mix, equal_weight=True).loss)
    assert d_paper.item() < 1.0
    assert d_equal.item() > 5.0


def test_equal_weight_one_active_spare_penalty_is_level_relative():
    # Scaling the whole item (speech, spare output) by a constant leaves the loss unchanged.
    est, tgt, mix = _one_active_item(gain=0.1)
    a = sa_tsdr_loss(est[None], tgt[None], mix[None], equal_weight=True)
    b = sa_tsdr_loss(10 * est[None], 10 * tgt[None], 10 * mix[None], equal_weight=True)
    assert b.loss.item() == pytest.approx(a.loss.item(), abs=1e-3)
    assert a.perm.tolist() == [[1, 0]]


def test_two_speaker_pit_matches_torchmetrics_pit():
    """TwoSpeakerPITSISDR reproduces the torchmetrics PIT SI-SDR: loss and reordering."""
    from torchmetrics.functional.audio import (
        permutation_invariant_training,
        pit_permutate,
        scale_invariant_signal_distortion_ratio,
    )

    torch.manual_seed(0)
    targets = torch.randn(8, 2, 1600)
    estimates = targets.clone()
    estimates[::2] = estimates[::2].flip(1)  # half the batch needs the swap
    estimates = 0.7 * estimates + 0.4 * torch.randn_like(estimates) + 0.05

    # torchmetrics PIT: [batch, spk, time] in, per-item best SI-SDR and its
    # permutation out. zero_mean=True is the Le Roux et al. (2019) convention.
    ref_loss, ref_perm = permutation_invariant_training(
        estimates, targets, scale_invariant_signal_distortion_ratio,
        mode="speaker-wise", eval_func="max", zero_mean=True,
    )
    ref_est = pit_permutate(estimates, ref_perm)

    new = TwoSpeakerPITSISDR()
    new_loss, new_est = new(estimates, targets, return_est=True)
    assert torch.allclose(-new_loss, ref_loss.mean(), atol=1e-5)
    assert torch.equal(new_est, ref_est)
    assert torch.allclose(-new(estimates, targets), ref_loss.mean(), atol=1e-5)
    # bf16 inputs are scored in float32
    assert new(estimates.bfloat16(), targets.bfloat16()).dtype == torch.float32


def test_two_speaker_pit_breaks_ties_to_identity():
    """An exact identity/swap tie keeps the estimate order (no gratuitous swap)."""
    torch.manual_seed(1)
    t0 = torch.randn(4, 1, 1600)
    # Identical targets with distinct estimates: identity and swap score bitwise
    # identically (addition commutes), while a swap visibly changes the output.
    targets = t0.expand(4, 2, 1600).contiguous()
    estimates = 0.7 * targets + 0.3 * torch.randn_like(targets)
    assert not torch.equal(estimates, estimates.flip(1))

    _, reordered = TwoSpeakerPITSISDR()(estimates, targets, return_est=True)
    assert torch.equal(reordered, estimates)
