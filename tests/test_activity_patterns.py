"""Tests for SB speaker-activity patterns in PolSESSDataset (datasets/polsess_dataset.py).

Runs on the synthetic corpus of tests/synthetic_polsess.py: 4 s float32 clips
whose mix file is the exact sum of its layers, so every expected mixture is
rebuilt from the layers. For turn / lone_core the envelopes the dataset draws
are captured with a spy on ``apply_envelopes`` and the whole layer algebra
(dry AND reverb part) is checked exactly against them. CPU-only.
"""

import math
import random

import pandas as pd
import pytest
import torch

from datasets.polsess_dataset import (
    PolSESSDataset,
    lowest_energy_time,
    polsess_collate_fn,
    raised_cosine_step,
    speech_pauses,
)
from tests.synthetic_polsess import (
    CORPUS,
    DURATION_S,
    N_ROWS,
    SPK1_PAUSES,
    SR,
    T,
    build_corpus,
    contribution,
    is_indoor,
    layers_of,
    variant_mix,
)

ALL_SHARES = {"both_full": 0.2, "turn": 0.2, "lone_core": 0.2, "single": 0.2, "none": 0.2}
FRAME_S = 0.02  # speech_pauses / lowest_energy_time default frame


@pytest.fixture
def corpus(tmp_path):
    data_root = tmp_path / CORPUS
    return data_root, build_corpus(data_root)


def _first_index(ds, indoor):
    return next(i for i in range(len(ds)) if is_indoor(ds, i) == indoor)


def _spy_envelopes(ds):
    """Record every ``envelopes`` dict passed to ds.apply_envelopes."""
    calls = []
    original = ds.apply_envelopes

    def spy(item, envelopes):
        calls.append({k: (g_dry.clone(), g_rev.clone()) for k, (g_dry, g_rev) in envelopes.items()})
        return original(item, envelopes)

    ds.apply_envelopes = spy
    return calls


def _zero_slots(clean):
    return [k for k in (1, 2) if torch.all(clean[k - 1] == 0)]


# ---------------------------------------------------------------------------
# Defaults: behaviour and RNG stream unchanged
# ---------------------------------------------------------------------------

def test_defaults_match_plain_mmipc_and_consume_no_extra_randomness(corpus):
    data_root, _ = corpus
    ds = PolSESSDataset(data_root, subset="train", task="SB", sample_rate=SR)
    assert ds.activity_patterns is None

    for idx in (0, 1):
        random.seed(123)
        item = ds[idx]
        after_item = random.random()

        # Control: the only draw a default training item may make is the variant.
        random.seed(123)
        row = ds.metadata.iloc[idx]
        has_reverb = pd.notna(row["reverbForSpeaker1"])
        variant = ds._choose_variant(has_reverb, idx)
        after_control = random.random()
        assert after_item == after_control
        assert item["background_complexity"] == variant
        assert item["activity_pattern"] == "both_full"

        audio = ds._lazy_load(ds._build_paths(row, has_reverb), variant, has_reverb)
        assert torch.equal(item["mix"], ds._apply_mmipc(audio, has_reverb))
        assert torch.equal(item["clean"], ds._compute_clean(audio))


def test_patterns_disabled_yields_plain_item(corpus):
    data_root, _ = corpus
    plain = PolSESSDataset(data_root, subset="train", task="SB")
    patterned = PolSESSDataset(data_root, subset="train", task="SB", activity_patterns={"single": 1.0})
    patterned.patterns_enabled = False
    for idx in (0, 1):
        random.seed(5)
        a = plain[idx]
        after_a = random.random()
        random.seed(5)
        b = patterned[idx]
        after_b = random.random()
        assert after_a == after_b
        assert b["activity_pattern"] == "both_full"
        assert torch.equal(a["mix"], b["mix"])
        assert torch.equal(a["clean"], b["clean"])


def test_val_with_patterns_consumes_no_global_randomness(corpus):
    data_root, _ = corpus
    ds = PolSESSDataset(data_root, subset="val", task="SB", activity_patterns=ALL_SHARES, level_imbalance_db=10.0)
    random.seed(7)
    for idx in range(4):
        ds[idx]
    got = random.random()
    random.seed(7)
    assert got == random.random()


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shares,match", [
    ({"both_full": 0.5, "monologue": 0.5}, "Unknown activity pattern"),
    ({"both_full": 1.2, "single": -0.2}, "sum to 1"),
    ({"both_full": 0.5, "single": 0.3}, "sum to 1"),
])
def test_invalid_shares_rejected(corpus, shares, match):
    data_root, _ = corpus
    with pytest.raises(ValueError, match=match):
        PolSESSDataset(data_root, subset="train", task="SB", activity_patterns=shares)


@pytest.mark.parametrize("task", ["ES", "EB"])
def test_non_sb_task_rejected(corpus, task):
    data_root, _ = corpus
    with pytest.raises(ValueError, match="task='SB'"):
        PolSESSDataset(data_root, subset="train", task=task, activity_patterns={"both_full": 1.0})
    with pytest.raises(ValueError, match="task='SB'"):
        PolSESSDataset(data_root, subset="train", task=task, level_imbalance_db=6.0)
    PolSESSDataset(data_root, subset="train", task=task)  # off (default) is valid for every task


def test_negative_level_imbalance_rejected(corpus):
    data_root, _ = corpus
    with pytest.raises(ValueError, match="level_imbalance_db"):
        PolSESSDataset(data_root, subset="train", task="SB", activity_patterns={"both_full": 1.0},
                       level_imbalance_db=-1.0)


def test_partial_share_dict_is_valid(corpus):
    data_root, _ = corpus
    ds = PolSESSDataset(data_root, subset="train", task="SB", activity_patterns={"turn": 0.25, "single": 0.75})
    assert ds.activity_patterns == {"turn": 0.25, "single": 0.75}


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rising", [True, False])
def test_raised_cosine_step_shape_and_flat_regions(rising):
    n, t_cut, fade_s = SR, 0.5, 0.1  # 1 s
    env = raised_cosine_step(n, SR, t_cut, fade_s, rising=rising)
    cut, fade = int(t_cut * SR), int(fade_s * SR)
    assert env.shape == (n,)
    assert torch.all(env >= 0) and torch.all(env <= 1)
    diffs = env[1:] - env[:-1]
    assert torch.all(diffs >= 0) if rising else torch.all(diffs <= 0)
    in_ramp = (env > 0) & (env < 1)
    assert int(in_ramp.sum()) == fade  # ramp length honoured, strictly inside (0, 1)
    if rising:  # ramp sits BEFORE the cut
        assert torch.all(env[: cut - fade] == 0)
        assert torch.all(in_ramp[cut - fade : cut])
        assert torch.all(env[cut:] == 1)
    else:  # ramp sits AFTER the cut
        assert torch.all(env[:cut] == 1)
        assert torch.all(in_ramp[cut : cut + fade])
        assert torch.all(env[cut + fade :] == 0)


def test_raised_cosine_step_rising_and_falling_are_mirror_images():
    up = raised_cosine_step(SR, SR, 0.5, 0.1, rising=True)
    down = raised_cosine_step(SR, SR, 0.4, 0.1, rising=False)
    cut = int(0.4 * SR)
    torch.testing.assert_close(up[cut : cut + 800], down[cut : cut + 800].flip(0))


def test_raised_cosine_step_edge_cases():
    # Rising cut inside the first fade: the ramp is truncated at the start.
    env = raised_cosine_step(SR, SR, 0.05, 0.1, rising=True)
    assert 0 < env[0] < 1 and torch.all(env[400:] == 1)
    assert torch.all(env[1:] >= env[:-1])
    # Cut at 0: rising is all ones, falling is the bare ramp then zeros.
    assert torch.all(raised_cosine_step(SR, SR, 0.0, 0.1, rising=True) == 1)
    falling0 = raised_cosine_step(SR, SR, 0.0, 0.1, rising=False)
    assert falling0[0] < 1 and torch.all(falling0[800:] == 0)
    # Falling cut near the end: the ramp is truncated, no zero region.
    env = raised_cosine_step(SR, SR, 0.95, 0.1, rising=False)
    assert torch.all(env[:7600] == 1) and env[-1] > 0 and torch.all(env > 0)
    # Cut at/after the end: falling is all ones, rising ramps up to the very end.
    assert torch.all(raised_cosine_step(SR, SR, 1.0, 0.1, rising=False) == 1)
    rising_end = raised_cosine_step(SR, SR, 1.0, 0.1, rising=True)
    assert torch.all(rising_end[:7200] == 0) and rising_end[-1] < 1
    # A zero fade still yields a valid step (one-sample ramp).
    step = raised_cosine_step(SR, SR, 0.5, 0.0, rising=True)
    assert int(((step > 0) & (step < 1)).sum()) == 1


def _signal_with_gaps(duration_s, gaps, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = 0.3 * torch.randn(int(duration_s * SR), generator=g)
    for start, end in gaps:
        x[int(round(start * SR)) : int(round(end * SR))] = 0.0
    return x


def test_speech_pauses_finds_planted_pauses_and_edges():
    gaps = [(0.0, 0.2), (0.6, 1.0), (1.3, 1.4), (1.8, 2.0)]  # leading, pause, too short, trailing
    x = _signal_with_gaps(2.0, gaps)
    pauses = speech_pauses(x, SR, min_pause_s=0.2)
    expected = [(0.0, 0.2), (0.6, 1.0), (1.8, 2.0)]
    assert len(pauses) == len(expected)
    for (s, e), (es, ee) in zip(pauses, expected):
        assert s == pytest.approx(es, abs=FRAME_S)
        assert e == pytest.approx(ee, abs=FRAME_S)
    # Raising min_pause_s drops the 0.2 s edges but keeps the 0.4 s pause.
    long_only = speech_pauses(x, SR, min_pause_s=0.3)
    assert len(long_only) == 1 and long_only[0][0] == pytest.approx(0.6, abs=FRAME_S)


def test_speech_pauses_on_corpus_speaker(corpus):
    _, layers = corpus
    dry1 = layers["train"][0]["speaker1"]
    pauses = speech_pauses(dry1, SR, min_pause_s=0.2)
    assert len(pauses) == len(SPK1_PAUSES)  # the 0.1 s gap is ignored
    for (s, e), (es, ee) in zip(pauses, SPK1_PAUSES):
        assert s == pytest.approx(es, abs=FRAME_S) and e == pytest.approx(ee, abs=FRAME_S)
    assert speech_pauses(torch.zeros(10), SR) == []  # shorter than one frame


def test_lowest_energy_time_lands_in_pause(corpus):
    _, layers = corpus
    dry1 = layers["train"][0]["speaker1"]
    t = lowest_energy_time(dry1, SR, 1.0, 0.3)  # window [0.7, 1.3] overlaps the pause from 1.2
    assert 1.2 <= t <= 1.3


# ---------------------------------------------------------------------------
# single / none: exact layer algebra
# ---------------------------------------------------------------------------

VARIANT_CASES = [("SER", True), ("R", True), ("C", True), ("SE", False), ("S", False), ("C", False)]


@pytest.mark.parametrize("variant,indoor", VARIANT_CASES)
def test_single_mix_and_target(corpus, variant, indoor):
    data_root, layers = corpus
    ds = PolSESSDataset(data_root, subset="train", task="SB", allowed_variants=[variant],
                        activity_patterns={"single": 1.0}, sample_rate=SR)
    i = _first_index(ds, indoor)
    lay = layers_of(ds, i, layers["train"])
    dropped_seen = set()
    for seed in range(12):
        random.seed(seed)
        item = ds[i]
        assert item["activity_pattern"] == "single"
        assert item["background_complexity"] == variant
        [k] = _zero_slots(item["clean"])
        dropped_seen.add(k)
        other = 3 - k
        assert torch.equal(item["clean"][other - 1], lay[f"speaker{other}"])
        expected = variant_mix(lay, variant, indoor) - contribution(lay, k, variant, indoor)
        torch.testing.assert_close(item["mix"], expected, atol=1e-6, rtol=0)
    assert dropped_seen == {1, 2}


@pytest.mark.parametrize("variant,indoor", VARIANT_CASES)
def test_none_mix_and_target(corpus, variant, indoor):
    data_root, layers = corpus
    ds = PolSESSDataset(data_root, subset="train", task="SB", allowed_variants=[variant],
                        activity_patterns={"none": 1.0}, sample_rate=SR)
    i = _first_index(ds, indoor)
    lay = layers_of(ds, i, layers["train"])
    for seed in range(4):
        random.seed(seed)
        item = ds[i]
        full = variant_mix(lay, variant, indoor)
        if variant == "C":
            # C has no background: 'none' would be digital silence, so it becomes 'single'.
            assert item["activity_pattern"] == "single"
            [k] = _zero_slots(item["clean"])
            expected = full - contribution(lay, k, variant, indoor)
        else:
            assert item["activity_pattern"] == "none"
            assert _zero_slots(item["clean"]) == [1, 2]
            expected = full - contribution(lay, 1, variant, indoor) - contribution(lay, 2, variant, indoor)
        torch.testing.assert_close(item["mix"], expected, atol=1e-6, rtol=0)


# ---------------------------------------------------------------------------
# turn / lone_core: envelopes, geometry and algebra
# ---------------------------------------------------------------------------

def _overlap_s(g_a, g_b):
    return float(torch.minimum(g_a, g_b).sum()) / SR


@pytest.mark.parametrize("pattern", ["turn", "lone_core"])
@pytest.mark.parametrize("variant,indoor", [("SER", True), ("R", True), ("C", True), ("SE", False), ("C", False)])
def test_turn_and_lone_core(corpus, pattern, variant, indoor):
    data_root, layers = corpus
    ds = PolSESSDataset(data_root, subset="train", task="SB", allowed_variants=[variant],
                        activity_patterns={pattern: 1.0}, sample_rate=SR)
    calls = _spy_envelopes(ds)
    i = _first_index(ds, indoor)
    lay = layers_of(ds, i, layers["train"])
    reverb_bearing = indoor and variant != "C"
    leaders, overlaps = set(), []

    for seed in range(12):
        random.seed(seed)
        item = ds[i]
        assert item["activity_pattern"] == pattern
        env = calls[-1]
        assert set(env) == {1, 2}
        # A (leading) starts at full gain, B (trailing) starts muted.
        [a] = [k for k in (1, 2) if env[k][0][0] == 1]
        b = 3 - a
        leaders.add(a)
        g_a, g_b = env[a][0], env[b][0]
        assert g_b[0] == 0

        for k, g in ((a, g_a), (b, g_b)):
            dry = lay[f"speaker{k}"]
            assert torch.all(g >= 0) and torch.all(g <= 1)
            assert torch.equal(item["clean"][k - 1], g * dry)
            # g recovered from target / dry where the dry file is non-zero.
            nz = dry != 0
            torch.testing.assert_close(item["clean"][k - 1][nz] / dry[nz], g[nz], atol=1e-6, rtol=0)

        # Leader: monotone offset, silent by the end of the clip (cut <= T - SOLO_MIN_S).
        assert torch.all(g_a[1:] <= g_a[:-1])
        end_a = int((DURATION_S - ds.SOLO_MIN_S + ds.FALLBACK_FADE_S + 2 * FRAME_S) * SR)
        assert torch.all(g_a[end_a:] == 0)
        # Trailer: monotone onset, at full gain by the end.
        assert torch.all(g_b[1:] >= g_b[:-1]) and g_b[-1] == 1
        # Targets: the leader's only before its cut, the trailer's only after its cut.
        off_a = int(torch.nonzero(g_a > 0).max()) + 1
        on_b = int(torch.nonzero(g_b > 0).min())
        assert torch.all(item["clean"][a - 1][off_a:] == 0)
        assert torch.all(item["clean"][b - 1][:on_b] == 0)
        overlaps.append(_overlap_s(g_a, g_b))

        # Exact layer algebra, dry and reverb part, with the drawn envelopes.
        expected = variant_mix(lay, variant, indoor)
        for k in (1, 2):
            g_dry, g_rev = env[k]
            expected = expected - (1 - g_dry) * lay[f"speaker{k}"]
            if reverb_bearing:
                expected = expected - (1 - g_rev) * lay[f"sp{k}_reverb"]
        torch.testing.assert_close(item["mix"], expected, atol=1e-5, rtol=0)

        if reverb_bearing:
            # Offset: the reverb releases after the dry cut; onset: it never leads the dry.
            assert torch.all(env[a][1] >= env[a][0] - 1e-6)
            assert torch.all(env[b][1] <= env[b][0] + 1e-6)
            # Residual (reverb part) is exactly zero where both reverb layers are untouched.
            residual = (variant_mix(lay, variant, indoor)
                        - sum((1 - env[k][0]) * lay[f"speaker{k}"] for k in (1, 2)) - item["mix"])
            untouched = (env[a][1] == 1) & (env[b][1] == 1)
            assert torch.all(residual[untouched].abs() < 1e-5)

    assert leaders == {1, 2}, "which corpus speaker leads should vary"
    if pattern == "turn":
        assert min(overlaps) > 0.04  # core >= TURN_CORE_MIN_S minus snapping slack
        assert max(overlaps) > 0.3
    else:
        assert max(overlaps) < 0.03  # a gap, not an overlap (only fade tails may touch)


# ---------------------------------------------------------------------------
# Pause snapping and the reverb rules (envelope methods called directly)
# ---------------------------------------------------------------------------

@pytest.fixture
def ds_and_dry(corpus):
    data_root, layers = corpus
    ds = PolSESSDataset(data_root, subset="train", task="SB", activity_patterns={"turn": 1.0})
    lay = layers["train"][0]  # indoor row
    return ds, lay["speaker1"], lay["speaker2"]


def test_offset_snaps_to_pause_start_with_reverb_release(ds_and_dry):
    ds, dry1, _ = ds_and_dry
    g_dry, g_rev, t_cut = ds._offset_envelopes(dry1, SR, 1.4, 1.0, 3.0)  # pause [1.2, 1.8)
    assert t_cut == pytest.approx(1.2, abs=1e-6)
    cut = int(round(1.2 * SR))
    snap_fade = int(round(ds.SNAP_FADE_S * SR))
    release = int(round(ds.REVERB_RELEASE_S * SR))
    assert torch.all(g_dry[:cut] == 1) and torch.all(g_dry[cut + snap_fade :] == 0)
    # Reverb release: decays over REVERB_RELEASE_S while the dry is already 0.
    assert torch.all(g_rev[:cut] == 1)
    assert torch.all((g_rev[cut + snap_fade : cut + release] > 0) & (g_rev[cut + snap_fade : cut + release] < 1))
    assert torch.all(g_rev[cut + release :] == 0)
    assert torch.all(g_rev[1:] <= g_rev[:-1])
    mid = cut + release // 2
    assert g_dry[mid] == 0 and g_rev[mid] == pytest.approx(0.5, abs=0.01)


def test_offset_respects_bounds_without_pause(ds_and_dry):
    ds, dry1, _ = ds_and_dry
    # The pause start (1.2) lies below lo, so no snap: fallback near t with the long fade.
    g_dry, _, t_cut = ds._offset_envelopes(dry1, SR, 1.4, 1.3, 3.0)
    assert t_cut != pytest.approx(1.2, abs=1e-6)
    assert 1.3 - FRAME_S <= t_cut <= 1.5 + FRAME_S
    in_ramp = int(((g_dry > 0) & (g_dry < 1)).sum())
    assert in_ramp == int(round(ds.FALLBACK_FADE_S * SR))


def test_onset_snaps_to_pause_end_and_shares_envelope(ds_and_dry):
    ds, dry1, _ = ds_and_dry
    # Reverb-bearing: the 0.6 s pause [1.2, 1.8) qualifies (>= ONSET_PAUSE_MIN_REVERB_S).
    g_dry, g_rev, t_cut = ds._onset_envelopes(dry1, SR, 2.0, reverb_bearing=True)
    assert t_cut == pytest.approx(1.8, abs=1e-6)
    assert torch.equal(g_dry, g_rev)
    cut = int(round(1.8 * SR))
    snap_fade = int(round(ds.SNAP_FADE_S * SR))
    assert torch.all(g_dry[: cut - snap_fade] == 0) and torch.all(g_dry[cut:] == 1)
    # Without reverb the 0.3 s pause [2.6, 2.9) is long enough.
    _, _, t_cut = ds._onset_envelopes(dry1, SR, 2.7, reverb_bearing=False)
    assert t_cut == pytest.approx(2.9, abs=1e-6)


@pytest.mark.parametrize("which,t", [("dry1", 2.7), ("dry2", 1.5), ("dry2", 2.4)])
def test_onset_reverb_ramp_in_without_long_pause(ds_and_dry, which, t):
    ds, dry1, dry2 = ds_and_dry
    dry = dry1 if which == "dry1" else dry2
    # No pause >= 0.5 s ends within the snap radius: fallback cut, reverb ramps in.
    g_dry, g_rev, t_cut = ds._onset_envelopes(dry, SR, t, reverb_bearing=True)
    assert abs(t_cut - t) <= ds.FALLBACK_SEARCH_RADIUS_S + ds.FALLBACK_FADE_S
    cut = int(round(t_cut * SR))
    attack = int(round(ds.REVERB_ATTACK_S * SR))
    assert torch.all(g_dry[cut:] == 1)
    assert torch.all(g_rev <= g_dry + 1e-7)  # the reverb lags the dry envelope
    assert torch.all(g_rev[:cut] == 0)
    assert torch.all(g_rev[cut : cut + attack] > 0)  # (float32 rounds the last ramp samples to 1)
    assert torch.all(g_rev[cut : cut + attack // 2] < 1)
    assert torch.all(g_rev[cut + attack :] == 1)
    assert g_rev[cut + attack // 2] == pytest.approx(0.5, abs=0.01)
    # Not reverb-bearing: one shared envelope.
    g_dry_nr, g_rev_nr, _ = ds._onset_envelopes(dry, SR, t, reverb_bearing=False)
    assert torch.equal(g_dry_nr, g_rev_nr)


def test_short_pause_qualifies_only_without_reverb(ds_and_dry):
    ds, _, dry2 = ds_and_dry  # speaker 2's only pause: [2.0, 2.3), 0.3 s
    _, _, t_plain = ds._onset_envelopes(dry2, SR, 2.4, reverb_bearing=False)
    assert t_plain == pytest.approx(2.3, abs=1e-6)
    g_dry, g_rev, t_rev = ds._onset_envelopes(dry2, SR, 2.4, reverb_bearing=True)
    assert t_rev != pytest.approx(2.3, abs=1e-6)
    assert not torch.equal(g_dry, g_rev)


# ---------------------------------------------------------------------------
# Level imbalance
# ---------------------------------------------------------------------------

def test_level_imbalance_scales_one_speaker_by_a_constant(corpus):
    data_root, layers = corpus
    x_db = 12.0
    floor = 10.0 ** (-x_db / 20.0)
    ds = PolSESSDataset(data_root, subset="train", task="SB", activity_patterns={"both_full": 1.0},
                        level_imbalance_db=x_db, sample_rate=SR)
    n_scaled = 0
    n_items = 40
    for seed in range(n_items):
        random.seed(seed)
        i = seed % 2  # indoor and outdoor
        item = ds[i]
        assert item["activity_pattern"] == "both_full"
        lay = layers_of(ds, i, layers["train"])
        gains = {}
        for k in (1, 2):
            dry = lay[f"speaker{k}"]
            nz = dry != 0
            ratio = item["clean"][k - 1][nz] / dry[nz]
            assert float(ratio.max() - ratio.min()) < 1e-5  # constant over the clip
            gains[k] = float(ratio.mean())
            assert floor - 1e-6 <= gains[k] <= 1 + 1e-6  # never above 1
        scaled = [k for k in (1, 2) if gains[k] < 1 - 1e-6]
        assert len(scaled) <= 1
        expected = variant_mix(lay, item["background_complexity"], is_indoor(ds, i))
        if scaled:
            n_scaled += 1
            k = scaled[0]
            expected = expected - (1 - gains[k]) * contribution(lay, k, item["background_complexity"], is_indoor(ds, i))
        torch.testing.assert_close(item["mix"], expected, atol=1e-5, rtol=0)
    # LEVEL_IMBALANCE_PROB = 0.5: some items scaled, some not.
    assert 0.2 * n_items <= n_scaled <= 0.8 * n_items


def test_level_imbalance_not_applied_to_single(corpus):
    data_root, layers = corpus
    ds = PolSESSDataset(data_root, subset="train", task="SB", activity_patterns={"single": 1.0},
                        level_imbalance_db=20.0)
    for seed in range(10):
        random.seed(seed)
        item = ds[1]
        lay = layers_of(ds, 1, layers["train"])
        [k] = _zero_slots(item["clean"])
        assert torch.equal(item["clean"][2 - k], lay[f"speaker{3 - k}"])


# ---------------------------------------------------------------------------
# Determinism, collate, shares
# ---------------------------------------------------------------------------

def test_val_patterns_deterministic_and_varied(corpus):
    data_root, _ = corpus
    a = PolSESSDataset(data_root, subset="val", task="SB", activity_patterns=ALL_SHARES)
    b = PolSESSDataset(data_root, subset="val", task="SB", activity_patterns=ALL_SHARES)
    patterns = []
    for idx in range(len(a)):
        random.seed(idx)  # the global stream must not matter on val
        item_a = a[idx]
        random.seed(idx + 1000)
        item_b = b[idx]
        assert item_a["activity_pattern"] == item_b["activity_pattern"]
        assert item_a["background_complexity"] == item_b["background_complexity"]
        assert torch.equal(item_a["mix"], item_b["mix"])
        assert torch.equal(item_a["clean"], item_b["clean"])
        patterns.append(item_a["activity_pattern"])
    assert len(set(patterns)) >= 2


def test_train_patterns_vary(corpus):
    data_root, _ = corpus
    ds = PolSESSDataset(data_root, subset="train", task="SB", activity_patterns=ALL_SHARES)
    seen = set()
    for seed in range(30):
        random.seed(seed)
        seen.add(ds[0]["activity_pattern"])
    assert len(seen) >= 3


def test_collate_carries_activity_pattern(corpus):
    data_root, _ = corpus
    ds = PolSESSDataset(data_root, subset="val", task="SB", activity_patterns=ALL_SHARES)
    batch = polsess_collate_fn([ds[i] for i in range(4)])
    assert batch["mix"].shape == (4, T)
    assert batch["clean"].shape == (4, 2, T)
    assert isinstance(batch["activity_pattern"], list) and len(batch["activity_pattern"]) == 4
    assert all(p in PolSESSDataset.ACTIVITY_PATTERNS for p in batch["activity_pattern"])
    # Samples from other datasets carry no pattern: the key is left out.
    stripped = [{k: v for k, v in ds[i].items() if k != "activity_pattern"} for i in range(2)]
    assert "activity_pattern" not in polsess_collate_fn(stripped)


def test_shares_roughly_respected(corpus):
    data_root, _ = corpus
    shares = {"both_full": 0.4, "turn": 0.2, "lone_core": 0.1, "single": 0.2, "none": 0.1}
    # No C variant, so 'none' is never converted to 'single'.
    ds = PolSESSDataset(data_root, subset="train", task="SB", activity_patterns=shares,
                        allowed_variants=["SER", "SR", "ER", "R", "SE", "S", "E"])
    random.seed(0)
    n = 400
    counts = {name: 0 for name in PolSESSDataset.ACTIVITY_PATTERNS}
    for start in range(0, n, 16):
        batch = polsess_collate_fn([ds[i % N_ROWS] for i in range(start, min(start + 16, n))])
        for name in batch["activity_pattern"]:
            counts[name] += 1
    assert sum(counts.values()) == n
    for name, share in shares.items():
        assert counts[name] / n == pytest.approx(share, abs=0.08), counts


# --- guards: clip length (turn / lone_core geometry), imbalance without patterns ----

def _truncate_corpus(data_root, seconds):
    """Cut every WAV of the synthetic corpus to its first ``seconds``."""
    import soundfile as sf

    for wav in data_root.rglob("*.wav"):
        audio, sr = sf.read(str(wav), dtype="float32")
        sf.write(str(wav), audio[: int(seconds * sr)], sr, subtype="FLOAT")


@pytest.mark.parametrize("pattern", ["turn", "lone_core"])
def test_turn_geometry_on_short_clips_is_refused_at_construction(corpus, pattern):
    data_root, _ = corpus
    _truncate_corpus(data_root, 3.0)
    with pytest.raises(ValueError, match="at least 3.5 s"):
        PolSESSDataset(data_root, subset="train", task="SB", activity_patterns={pattern: 0.5, "both_full": 0.5})
    # Patterns without that geometry are fine on short clips.
    PolSESSDataset(data_root, subset="train", task="SB", activity_patterns={"single": 0.5, "both_full": 0.5})


def test_turn_geometry_on_a_short_item_is_refused_when_drawn(corpus):
    data_root, _ = corpus
    ds = PolSESSDataset(data_root, subset="val", task="SB", activity_patterns={"turn": 1.0})
    _truncate_corpus(data_root, 3.0)
    with pytest.raises(ValueError, match="at least 3.5 s"):
        ds[0]


def test_level_imbalance_without_patterns_is_refused(corpus):
    data_root, _ = corpus
    with pytest.raises(ValueError, match="needs activity_patterns"):
        PolSESSDataset(data_root, subset="train", task="SB", level_imbalance_db=6.0)
