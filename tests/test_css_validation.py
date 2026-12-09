"""Tests for the fixed-geometry val_css set (datasets/css_validation.py) and its
metrics (utils/css_metrics.py). The dataset runs on the synthetic corpus of
tests/synthetic_polsess.py (4 s clips, mix = exact sum of layers); the metrics
on hand-built signals. CPU-only."""

import math

import pytest
import torch

from datasets.css_validation import (
    CSS_CONDITIONS,
    FADE_S,
    IMBALANCE_DB,
    LONE_GAP_S,
    LONE_SOLO_S,
    TURN_CONDITIONS,
    CSSValidationDataset,
    css_collate_fn,
)
from datasets.polsess_dataset import PolSESSDataset, raised_cosine_step
from tests.synthetic_polsess import (
    CORPUS,
    DURATION_S,
    N_ROWS,
    SR,
    T,
    build_corpus,
    contribution,
    is_indoor,
    layers_of,
    variant_mix,
)
from utils.css_metrics import aggregate_css_metrics, css_item_metrics

C = DURATION_S / 2  # clip centre


@pytest.fixture
def corpus(tmp_path):
    data_root = tmp_path / CORPUS
    return data_root, build_corpus(data_root, subsets=("val",))


def _css(data_root, variants):
    base = PolSESSDataset(data_root, subset="val", task="SB", allowed_variants=variants, sample_rate=SR)
    return CSSValidationDataset(base), base


def _sample(t_s):
    return int(round(t_s * SR))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def test_rejects_non_sb_or_patterned_base(corpus):
    data_root, _ = corpus
    with pytest.raises(ValueError, match="SB"):
        CSSValidationDataset(PolSESSDataset(data_root, subset="val", task="ES"))
    with pytest.raises(ValueError, match="activity_patterns"):
        CSSValidationDataset(PolSESSDataset(data_root, subset="val", task="SB", activity_patterns={"turn": 1.0}))


def test_condition_rotation_and_item_fields(corpus):
    data_root, _ = corpus
    ds, base = _css(data_root, ["SER", "SE"])  # no C: no fallback
    assert len(ds) == len(base) == N_ROWS
    expected_active = {"single": 1, "none": 0}
    for idx in range(len(ds)):
        item = ds[idx]
        cond = CSS_CONDITIONS[idx % len(CSS_CONDITIONS)]
        assert CSSValidationDataset.condition_of(idx) == cond
        assert item["condition"] == cond
        assert item["n_active"] == expected_active.get(cond, 2)
        assert item["speaker_a"] == (1 if idx % 2 == 0 else 2)
        assert item["background_complexity"] == ("SER" if is_indoor(base, idx) else "SE")
        assert item["mix"].shape == (T,) and item["clean"].shape == (2, T)


def test_none_on_variant_c_falls_back_to_single(corpus):
    data_root, _ = corpus
    ds, _ = _css(data_root, ["C"])
    idx = CSS_CONDITIONS.index("none")
    item = ds[idx]
    assert item["condition"] == "single"
    assert item["n_active"] == 1
    assert item["background_complexity"] == "C"


def test_deterministic_across_passes(corpus):
    data_root, _ = corpus
    ds, _ = _css(data_root, None)
    for idx in range(len(ds)):
        a, b = ds[idx], ds[idx]
        assert a["condition"] == b["condition"]
        assert torch.equal(a["mix"], b["mix"]) and torch.equal(a["clean"], b["clean"])


def _expected_envelopes(cond, n):
    """(g_A, g_B) as the dataset builds them; core bounds."""
    ones = torch.ones(n)
    if cond in ("full",):
        return ones, ones, (0.0, DURATION_S)
    if cond == "imb10":
        return ones, ones * 10 ** (-IMBALANCE_DB / 20), (0.0, DURATION_S)
    if cond in TURN_CONDITIONS:
        L = float(cond.split("_")[1])
        return (raised_cosine_step(n, SR, C + L / 2, FADE_S, rising=False),
                raised_cosine_step(n, SR, C - L / 2, FADE_S, rising=True),
                (C - L / 2, C + L / 2))
    if cond == "lone_core":
        return (raised_cosine_step(n, SR, C + LONE_SOLO_S, FADE_S, rising=False),
                raised_cosine_step(n, SR, C + LONE_SOLO_S + LONE_GAP_S, FADE_S, rising=True),
                (C, C + LONE_SOLO_S))
    if cond == "single":
        return ones, torch.zeros(n), (0.0, DURATION_S)
    if cond == "none":
        return torch.zeros(n), torch.zeros(n), (0.0, DURATION_S)
    raise AssertionError(cond)


@pytest.mark.parametrize("variants", [["SER", "SE"], ["R", "S"], ["C"]])
def test_geometry_core_and_exact_algebra(corpus, variants):
    data_root, layers = corpus
    ds, base = _css(data_root, variants)
    for idx in range(len(ds)):
        item = ds[idx]
        cond = item["condition"]
        lay = layers_of(base, idx, layers["val"])
        indoor = is_indoor(base, idx)
        variant = item["background_complexity"]
        a = item["speaker_a"]
        b = 3 - a
        g_a, g_b, core = _expected_envelopes(cond, T)
        assert item["core"] == pytest.approx(core)

        # Targets: g * dry, zero outside the active spans.
        torch.testing.assert_close(item["clean"][a - 1], g_a * lay[f"speaker{a}"], atol=1e-7, rtol=0)
        torch.testing.assert_close(item["clean"][b - 1], g_b * lay[f"speaker{b}"], atol=1e-7, rtol=0)
        if cond in TURN_CONDITIONS or cond == "lone_core":
            a_end = core[1] if cond in TURN_CONDITIONS else C + LONE_SOLO_S
            b_start = core[0] if cond in TURN_CONDITIONS else C + LONE_SOLO_S + LONE_GAP_S
            assert torch.all(item["clean"][a - 1][_sample(a_end + FADE_S) :] == 0)
            assert torch.all(item["clean"][b - 1][: _sample(b_start - FADE_S)] == 0)
            # Untouched inside the spans.
            assert torch.equal(item["clean"][a - 1][: _sample(a_end)], lay[f"speaker{a}"][: _sample(a_end)])
            assert torch.equal(item["clean"][b - 1][_sample(b_start) :], lay[f"speaker{b}"][_sample(b_start) :])
        if cond == "lone_core":
            # B is silent on the whole core: A speaks alone there.
            assert torch.all(item["clean"][b - 1][_sample(core[0]) : _sample(core[1])] == 0)

        # Mix: variant mix minus (1 - g) of each speaker's layers (reverb follows dry).
        expected = (variant_mix(lay, variant, indoor)
                    - (1 - g_a) * contribution(lay, a, variant, indoor)
                    - (1 - g_b) * contribution(lay, b, variant, indoor))
        torch.testing.assert_close(item["mix"], expected, atol=1e-5, rtol=0)

        if cond == "full":
            plain = base[idx]
            assert torch.equal(item["mix"], plain["mix"]) and torch.equal(item["clean"], plain["clean"])
        if cond == "imb10":
            ratio = item["clean"][b - 1] / lay[f"speaker{b}"]
            nz = lay[f"speaker{b}"] != 0
            torch.testing.assert_close(ratio[nz], torch.full_like(ratio[nz], 10 ** (-0.5)), atol=1e-6, rtol=0)


def test_css_collate_fn_keys(corpus):
    data_root, _ = corpus
    ds, _ = _css(data_root, None)
    batch = css_collate_fn([ds[i] for i in range(3)])
    assert set(batch) == {"mix", "clean", "background_complexity", "condition", "core", "n_active", "speaker_a"}
    assert batch["mix"].shape == (3, T) and batch["clean"].shape == (3, 2, T)
    assert batch["condition"] == list(CSS_CONDITIONS[:3])
    assert batch["n_active"] == [2, 2, 2]
    assert batch["speaker_a"] == [1, 2, 1]
    assert all(isinstance(c, tuple) and len(c) == 2 for c in batch["core"])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

N = SR  # 1 s signals for the metric cases
CORE = (0.25, 0.75)


def _sig(seed, scale=0.3):
    g = torch.Generator().manual_seed(seed)
    return scale * torch.randn(N, generator=g)


def _core_level_db(x):
    c0, c1 = int(CORE[0] * SR), int(CORE[1] * SR)
    return 10 * math.log10(float((x[c0:c1].double() ** 2).mean()))


@pytest.mark.parametrize("swap", [False, True])
def test_two_speakers_perfectly_separated(swap):
    s1, s2 = _sig(1), _sig(2, scale=0.15)  # ~6 dB level gap
    tgt = torch.stack([s1, s2])
    est = tgt.flip(0) if swap else tgt.clone()
    m = css_item_metrics(est, tgt, s1 + s2, CORE, SR, n_active=2)
    assert m["n_active"] == 2
    assert m["kept"] is True and m["n_core_active"] == 2
    expected_gap = _core_level_db(s2) - _core_level_db(s1)
    assert m["gap_db"] == pytest.approx(expected_gap, abs=1e-4)
    assert m["gap_db"] == pytest.approx(-6.0, abs=0.5)
    assert len(m["core_sisdr"]) == 2 and min(m["core_sisdr"]) > 50
    assert all(abs(e) < 1e-4 for e in m["level_err_db"])
    assert "split" not in m


def test_two_speakers_muted_output_not_kept():
    s1, s2 = _sig(1), _sig(2)
    tgt = torch.stack([s1, s2])
    est = torch.stack([s1, 0.01 * s2])
    m = css_item_metrics(est, tgt, s1 + s2, CORE, SR, n_active=2)
    assert m["kept"] is False
    assert m["gap_db"] == pytest.approx(-40.0, abs=0.5)
    assert m["level_err_db"][1] == pytest.approx(-40.0, abs=1e-3)
    # An all-zero output: gap is -inf, still not kept.
    m0 = css_item_metrics(torch.stack([s1, torch.zeros(N)]), tgt, s1 + s2, CORE, SR, n_active=2)
    assert m0["gap_db"] == -math.inf and m0["kept"] is False


@pytest.mark.parametrize("active_slot", [0, 1])
def test_lone_voice_split_detection(active_slot):
    s = _sig(3)
    tgt = torch.zeros(2, N)
    tgt[active_slot] = s
    both = css_item_metrics(torch.stack([s, s]), tgt, s, CORE, SR, n_active=1)
    assert both["split"] is True and both["gap_db"] == pytest.approx(0.0, abs=1e-6)
    assert "kept" not in both

    one = torch.zeros(2, N)
    one[1 - active_slot] = s  # on the "wrong" output: assignment follows the speech
    m = css_item_metrics(one, tgt, s, CORE, SR, n_active=1)
    assert m["split"] is False and m["gap_db"] == -math.inf
    assert len(m["core_sisdr"]) == 1 and m["core_sisdr"][0] > 50
    assert m["level_err_db"] == [pytest.approx(0.0, abs=1e-4)]

    leak = css_item_metrics(torch.stack([s, 0.1 * s]) if active_slot == 0 else torch.stack([0.1 * s, s]),
                            tgt, s, CORE, SR, n_active=1)
    assert leak["split"] is False and leak["gap_db"] == pytest.approx(-20.0, abs=1e-3)


def test_lone_core_reads_split_from_core_activity():
    """lone_core items have two window-active speakers (n_active=2) but only A on
    the core: the reading is ``split``, not ``kept``."""
    s_a, s_b = _sig(5), _sig(6)
    c0, c1 = int(CORE[0] * SR), int(CORE[1] * SR)
    s_b[: c1 + 400] = 0.0  # B starts after the core
    tgt = torch.stack([s_a, s_b])
    m = css_item_metrics(tgt.clone(), tgt, s_a + s_b, CORE, SR, n_active=2)
    assert m["n_core_active"] == 1
    assert "kept" not in m and m["split"] is False  # perfect outputs: B's output silent on the core
    assert m["core_sisdr"][0] > 50 and m["core_sisdr"][1] is None
    assert len(m["level_err_db"]) == 2 and all(abs(e) < 1e-4 for e in m["level_err_db"])
    # A copied into B's output on the core: split.
    leaky = tgt.clone()
    leaky[1, c0:c1] = s_a[c0:c1]
    assert css_item_metrics(leaky, tgt, s_a + s_b, CORE, SR, n_active=2)["split"] is True


def test_no_active_speaker_out_rel_mix():
    mix = _sig(4)
    tgt = torch.zeros(2, N)
    halves = css_item_metrics(torch.stack([mix / 2, mix / 2]), tgt, mix, CORE, SR, n_active=0)
    # Two outputs at half amplitude: total energy 2 * 1/4 = 1/2 of the mixture.
    assert halves["out_rel_mix_db"] == pytest.approx(10 * math.log10(0.5), abs=1e-6)
    assert set(halves) == {"n_active", "out_rel_mix_db"}
    full = css_item_metrics(torch.stack([mix, torch.zeros(N)]), tgt, mix, CORE, SR, n_active=0)
    assert full["out_rel_mix_db"] == pytest.approx(0.0, abs=1e-6)
    silent = css_item_metrics(torch.zeros(2, N), tgt, mix, CORE, SR, n_active=0)
    assert silent["out_rel_mix_db"] < -80


def test_aggregate_per_condition_and_headline_keys():
    def two(kept, gap, sisdr, errs):
        return {"n_active": 2, "gap_db": gap, "kept": kept, "core_sisdr": [sisdr, sisdr], "level_err_db": errs}

    def one(split, gap, err):
        return {"n_active": 1, "gap_db": gap, "split": split, "core_sisdr": [10.0], "level_err_db": [err]}

    records = [
        ("full", two(True, -2.0, 12.0, [0.5, -1.0])),
        ("full", two(True, -4.0, 14.0, [0.0, 0.0])),
        ("turn_0.25", two(False, -20.0, 1.0, [3.0, 3.0])),  # excluded from kept_ovl
        ("turn_0.5", two(True, -3.0, 8.0, [0.0, 0.0])),
        ("turn_1.0", two(False, -math.inf, 5.0, [0.0, -2.0])),
        ("turn_2.0", two(True, -1.0, 9.0, [0.0, 0.0])),
        ("lone_core", one(True, -1.0, 0.0)),
        ("lone_core", one(False, -30.0, 0.0)),
        ("single", one(False, -40.0, -4.0)),
        ("none", {"n_active": 0, "out_rel_mix_db": -20.0}),
        ("none", {"n_active": 0, "out_rel_mix_db": -30.0}),
    ]
    out = aggregate_css_metrics(records)

    assert out["full_kept"] == 1.0
    assert out["full_gap_med"] == pytest.approx(-3.0)
    assert out["full_core_sisdr"] == pytest.approx(13.0)
    assert out["full_level_err_abs_med"] == pytest.approx(0.25)
    assert out["turn_0.25_kept"] == 0.0
    assert "turn_1.0_gap_med" not in out  # only -inf gaps: no finite median
    assert out["lone_core_split"] == 0.5
    assert out["none_out_rel_mix_db"] == pytest.approx(-25.0)
    assert "none_kept" not in out and "none_split" not in out

    # Headline keys.
    assert out["kept_ovl"] == pytest.approx((1.0 + 1.0 + 0.0 + 1.0) / 4)  # full, turn_0.5, 1.0, 2.0
    assert out["split_lone"] == 0.5
    assert out["split_single"] == 0.0
    all_errs = [0.5, 1.0, 0, 0, 3, 3, 0, 0, 0, 2, 0, 0, 0, 0, 4]
    assert out["level_err_abs_med"] == pytest.approx(sorted(all_errs)[len(all_errs) // 2])
    assert out["none_out_rel_mix_db"] == pytest.approx(-25.0)


def test_aggregate_on_real_items_end_to_end(corpus):
    """Targets as estimates: every overlap kept, no split, level error 0."""
    data_root, _ = corpus
    ds, _ = _css(data_root, ["SER", "SE"])
    records = []
    for idx in range(len(ds)):
        item = ds[idx]
        est = item["clean"].clone()
        if item["n_active"] == 0:
            est = torch.zeros(2, T)
        m = css_item_metrics(est, item["clean"], item["mix"], item["core"], SR, item["n_active"])
        records.append((item["condition"], m))
    out = aggregate_css_metrics(records)
    assert out["kept_ovl"] == 1.0
    assert out["split_lone"] == 0.0 and out["split_single"] == 0.0
    assert out["level_err_abs_med"] == pytest.approx(0.0, abs=1e-4)
    assert out["none_out_rel_mix_db"] < -80


def test_item_metrics_accept_an_output_one_sample_short():
    """A model that returns a few samples fewer than its input must not crash
    the val_css reading; the metrics are those of the common length."""
    g = torch.Generator().manual_seed(0)
    s1, s2 = torch.randn(N, generator=g), torch.randn(N, generator=g)
    tgt = torch.stack([s1, s2])
    short = css_item_metrics(tgt[:, :-1].clone(), tgt, s1 + s2, CORE, SR, n_active=2)
    full = css_item_metrics(tgt[:, :-1].clone(), tgt[:, :-1], (s1 + s2)[:-1], CORE, SR, n_active=2)
    assert short == full


# --- activity by the loss's silence level (not exact zero) ------------------

def _quiet(seed, dbfs=-85.0):
    """A pause as 16-bit audio has it: quantised noise far below speech, never
    exactly zero (the synthetic corpus's exact-zero pauses hid this case)."""
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(N, generator=g)
    noise = noise / noise.pow(2).mean().sqrt() * 10 ** (dbfs / 20)
    return torch.round(noise * 32767) / 32767


def _pause_on_core(signal, seed):
    c0, c1 = int(CORE[0] * SR), int(CORE[1] * SR)
    signal = signal.clone()
    signal[c0:c1] = _quiet(seed)[c0:c1]
    return signal


def test_turn_whose_core_falls_in_a_pause_is_left_out():
    """A turn core inside one speaker's (non-zero) pause has one speaker on the
    core, not two: neither kept nor split, counted as excluded."""
    s_a, s_b = _sig(11), _pause_on_core(_sig(12), seed=13)
    assert float((s_b[int(CORE[0] * SR):int(CORE[1] * SR)] ** 2).sum()) > 0  # not exactly zero
    tgt = torch.stack([s_a, s_b])
    m = css_item_metrics(tgt.clone(), tgt, s_a + s_b, CORE, SR, n_active=2, condition="turn_0.5")
    assert m["excluded"] == "core_mismatch" and m["n_core_active"] == 1
    assert not {"kept", "split", "gap_db", "core_sisdr"} & set(m)
    assert len(m["level_err_db"]) == 2  # the whole-clip reading stays

    out = aggregate_css_metrics([("turn_0.5", m), ("full", css_item_metrics(
        tgt.clone(), torch.stack([s_a, _sig(14)]), s_a + _sig(14), CORE, SR, n_active=2, condition="full"))])
    assert out["turn_0.5_n_excluded"] == 1 and "turn_0.5_kept" not in out
    assert out["kept_ovl_n_excluded"] == 1


def test_lone_core_whose_speaker_pauses_on_the_core_is_left_out():
    c1 = int(CORE[1] * SR)
    s_a = _pause_on_core(_sig(15), seed=16)  # A should speak alone on the core, but pauses
    s_b = _sig(17)
    s_b[: c1 + 400] = _quiet(18)[: c1 + 400]  # B starts after the core (quiet, not zero, before)
    tgt = torch.stack([s_a, s_b])
    m = css_item_metrics(tgt.clone(), tgt, s_a + s_b, CORE, SR, n_active=2, condition="lone_core")
    assert m["excluded"] == "core_mismatch" and m["n_core_active"] == 0
    assert "split" not in m
    assert aggregate_css_metrics([("lone_core", m)])["split_lone_n_excluded"] == 1


def test_lone_core_reading_with_quiet_pauses_still_applies():
    """The ordinary lone_core item, with B's pre-onset stretch as quiet noise
    rather than zeros: one speaker on the core, read as split / not split."""
    c1 = int(CORE[1] * SR)
    s_a, s_b = _sig(5), _sig(6)
    s_b[: c1 + 400] = _quiet(19)[: c1 + 400]
    tgt = torch.stack([s_a, s_b])
    m = css_item_metrics(tgt.clone(), tgt, s_a + s_b, CORE, SR, n_active=2, condition="lone_core")
    assert "excluded" not in m and m["n_core_active"] == 1 and m["split"] is False


def test_a_target_silent_over_the_clip_is_not_read_as_a_speaker():
    """Nominally two speakers, one of them below the silence level over the
    whole clip: dispatched as one active target (single-speaker assignment,
    one level error), not through two-speaker PIT."""
    s_a, quiet = _sig(20), _quiet(21)
    tgt = torch.stack([quiet, s_a])
    m = css_item_metrics(torch.stack([s_a, quiet]), tgt, s_a + quiet, CORE, SR, n_active=2)
    assert m["level_err_db"] == [pytest.approx(0.0, abs=1e-4)]
    assert m["core_sisdr"][0] > 50
    assert m["n_core_active"] == 1 and m["split"] is False


def test_none_item_with_a_silent_mixture_is_left_out():
    """A no-speaker item whose mixture is itself near silence (indoor variant R
    with both speakers gated) would only measure the ratio's epsilon."""
    tgt = torch.zeros(2, N)
    silent_mix = _quiet(22)
    m = css_item_metrics(torch.zeros(2, N), tgt, silent_mix, CORE, SR, n_active=0, condition="none")
    assert m == {"n_active": 0, "excluded": "silent_mixture"}
    real = css_item_metrics(torch.zeros(2, N), tgt, _sig(23), CORE, SR, n_active=0, condition="none")
    out = aggregate_css_metrics([("none", m), ("none", real)])
    assert out["none_out_rel_mix_db"] == pytest.approx(real["out_rel_mix_db"])
    assert out["none_out_rel_mix_db_n_excluded"] == 1
