"""Metrics for the fixed-geometry validation set (datasets/css_validation.py).

They read what a downstream ASR pipeline cares about on a separator's two
outputs, per item, on the item's core (the window its condition is about):

- gap_db:     level of the quieter output minus the louder one over the core
              (dB, <= 0). Joint rescaling of both outputs leaves it unchanged,
              so a later volume normalisation cannot fix it.
- kept:       two speakers active on the core and gap_db > -10 dB: both voices
              survive a level gate.
- split:      one speaker active on the core (lone_core, single) and
              gap_db > -10 dB: the lone voice occupies both outputs.
- core_sisdr: SI-SDR of the PIT-assigned output against each target that is
              active on the core (None for an active target silent there).
- level_err_db: 10*log10(E_est / E_tgt) of each assigned output over the whole
              clip, for every active target (0 = at target level). The quantity
              SI-SDR is blind to: a constant gain on one output slot.
- out_rel_mix_db: with no active speaker, total output energy relative to the
              mixture (how silent "silent" is).

"Active" means an RMS above utils.losses.SILENT_RMS_DBFS (-60 dBFS), the
silence level of the SA-tSDR training loss, over the whole clip (which
targets are read) or over the core (which reading applies). 16-bit audio is
never exactly zero in a pause, so an exact-zero test would count a speaker
pausing over the core as active.

Items left out (counted in ``<condition>_n_excluded`` and in
``<headline>_n_excluded`` by aggregate_css_metrics):
- core_mismatch: the number of targets active on the core differs from what
  the item's condition puts there (two for full, imb10 and the turns, one for
  lone_core and single, none for none), e.g. a turn whose short core falls in
  one speaker's pause. Such an item would be read in the wrong class, so it
  enters none of gap_db, kept, split and core_sisdr; level_err_db (a
  whole-clip reading) is kept.
- silent_mixture: a none item whose mixture is itself at or below the silence
  level (an indoor R item has no background left once both speakers are
  gated). out_rel_mix_db would only measure the epsilon of its ratio there.

PIT assignment is by whole-clip SI-SDR (two active targets) or by the better
output (one active target), decided on the measured number of active targets.
"""

import math
from statistics import mean, median
from typing import Any, Dict, List, Optional, Tuple

import torch

from datasets.css_validation import TURN_CONDITIONS
from utils.losses import SILENT_RMS_DBFS

SPLIT_THRESHOLD_DB = -10.0
_EPS = 1e-8
# Mean-square level at and below which a signal counts as silent.
_SILENT_MEAN_SQUARE = 10.0 ** (SILENT_RMS_DBFS / 10.0)
# Targets active on the core, by condition (see css_validation.CSS_CONDITIONS).
_CORE_SPEAKERS = {"lone_core": 1, "single": 1, "none": 0}


def expected_core_speakers(condition: str) -> int:
    """Number of targets a val_css condition puts on its core."""
    return _CORE_SPEAKERS.get(condition, 2)


def _active(x: torch.Tensor) -> bool:
    """True when the RMS of ``x`` is above the silence level."""
    return float((x.float() ** 2).mean()) > _SILENT_MEAN_SQUARE


def _sisdr(est: torch.Tensor, ref: torch.Tensor) -> float:
    est = est - est.mean()
    ref = ref - ref.mean()
    alpha = torch.dot(est, ref) / (torch.dot(ref, ref) + _EPS)
    target = alpha * ref
    noise = est - target
    return float(10 * torch.log10((torch.dot(target, target) + _EPS) / (torch.dot(noise, noise) + _EPS)))


def _level_db(x: torch.Tensor) -> Optional[float]:
    ms = float((x.double() ** 2).mean())
    return None if ms <= 0 else 10 * math.log10(ms)


def css_item_metrics(
    est: torch.Tensor,
    tgt: torch.Tensor,
    mix: torch.Tensor,
    core: Tuple[float, float],
    sample_rate: int,
    n_active: int,
    split_threshold_db: float = SPLIT_THRESHOLD_DB,
    condition: Optional[str] = None,
) -> Dict[str, Any]:
    """Metrics for one item. ``est``/``tgt`` are [2, T] float tensors on the CPU,
    ``mix`` is [T]; ``core`` is (start_s, end_s). If the model returned a
    different length than its input, all three are cut to the shortest.

    ``n_active`` is the item's nominal number of speakers (recorded as given);
    the readings follow the measured activity (module docstring). With
    ``condition`` the core activity is checked against it and a mismatching
    item is marked ``excluded: "core_mismatch"``; without it nothing is
    checked. A no-speaker item whose mixture is silent is marked
    ``excluded: "silent_mixture"``."""
    est, tgt, mix = est.float(), tgt.float(), mix.float()
    n = min(est.shape[-1], tgt.shape[-1], mix.shape[-1])
    est, tgt, mix = est[..., :n], tgt[..., :n], mix[..., :n]
    c0, c1 = int(round(core[0] * sample_rate)), int(round(core[1] * sample_rate))
    out: Dict[str, Any] = {"n_active": n_active}

    active = [j for j in (0, 1) if _active(tgt[j])]
    core_active = [j for j in active if _active(tgt[j, c0:c1])]
    mismatch = condition is not None and len(core_active) != expected_core_speakers(condition)

    if not active:
        if mismatch:
            out["excluded"] = "core_mismatch"
        elif not _active(mix):
            out["excluded"] = "silent_mixture"
        else:
            e_out = float((est.double() ** 2).sum())
            e_mix = float((mix.double() ** 2).sum())
            out["out_rel_mix_db"] = 10 * math.log10((e_out + _EPS) / (e_mix + _EPS))
        return out

    if len(active) == 2:
        straight = _sisdr(est[0], tgt[0]) + _sisdr(est[1], tgt[1])
        swapped = _sisdr(est[1], tgt[0]) + _sisdr(est[0], tgt[1])
        assigned = est if straight >= swapped else est.flip(0)
    else:
        j = active[0]
        best = 0 if _sisdr(est[0], tgt[j]) >= _sisdr(est[1], tgt[j]) else 1
        assigned = torch.stack([est[best], est[1 - best]]) if j == 0 else torch.stack([est[1 - best], est[best]])
    out["n_core_active"] = len(core_active)
    out["level_err_db"] = [
        10 * math.log10((float((assigned[j].double() ** 2).sum()) + _EPS) / (float((tgt[j].double() ** 2).sum()) + _EPS))
        for j in active
    ]
    if mismatch:
        out["excluded"] = "core_mismatch"
        return out

    # Which targets carry speech ON THE CORE decides the reading: two -> "kept"
    # (both voices must survive), one -> "split" (the lone voice must not occupy
    # both outputs; this is the lone_core and single case).
    levels = [_level_db(assigned[0, c0:c1]), _level_db(assigned[1, c0:c1])]
    if None in levels:
        gap = -math.inf
    else:
        gap = min(levels) - max(levels)
    out["gap_db"] = gap
    if len(core_active) == 2:
        out["kept"] = gap > split_threshold_db
    elif len(core_active) == 1:
        out["split"] = gap > split_threshold_db
    out["core_sisdr"] = [
        _sisdr(assigned[j, c0:c1], tgt[j, c0:c1]) if j in core_active else None
        for j in active
    ]
    return out


def aggregate_css_metrics(records: List[Tuple[str, Dict[str, Any]]]) -> Dict[str, float]:
    """Aggregate per-item records ``(condition, metrics)`` into flat W&B-ready
    keys (``<condition>_<metric>`` plus the headline keys below). Items marked
    ``excluded`` (css_item_metrics) enter no mean of their condition; they are
    counted in ``<condition>_n_excluded``.

    Headline keys:
      kept_ovl          mean ``kept`` over full and the turn conditions of 0.5 s
                        and longer (both voices kept on cores >= 0.5 s)
      split_lone        mean ``split`` on lone_core
      split_single      mean ``split`` on single
      level_err_abs_med median |level_err_db| over all assigned active outputs
      none_out_rel_mix_db  mean out_rel_mix_db on none
    and, for the four headline means, ``<headline>_n_excluded``: the items of
    their conditions that were left out.
    """
    by_cond: Dict[str, List[Dict[str, Any]]] = {}
    for cond, rec in records:
        by_cond.setdefault(cond, []).append(rec)

    out: Dict[str, float] = {}
    all_level_errs: List[float] = []
    excluded: Dict[str, int] = {}
    for cond, recs in sorted(by_cond.items()):
        excluded[cond] = sum(1 for r in recs if "excluded" in r)
        out[f"{cond}_n_excluded"] = excluded[cond]
        gaps = [r["gap_db"] for r in recs if "gap_db" in r and math.isfinite(r["gap_db"])]
        if gaps:
            out[f"{cond}_gap_med"] = median(gaps)
        if any("kept" in r for r in recs):
            out[f"{cond}_kept"] = mean(float(r["kept"]) for r in recs if "kept" in r)
        if any("split" in r for r in recs):
            out[f"{cond}_split"] = mean(float(r["split"]) for r in recs if "split" in r)
        sisdrs = [v for r in recs for v in r.get("core_sisdr", []) if v is not None]
        if sisdrs:
            out[f"{cond}_core_sisdr"] = mean(sisdrs)
        errs = [v for r in recs for v in r.get("level_err_db", [])]
        if errs:
            out[f"{cond}_level_err_abs_med"] = median(abs(v) for v in errs)
            all_level_errs.extend(errs)
        rel = [r["out_rel_mix_db"] for r in recs if "out_rel_mix_db" in r]
        if rel:
            out[f"{cond}_out_rel_mix_db"] = mean(rel)

    kept_conds = ["full"] + [c for c in TURN_CONDITIONS if float(c.split("_")[1]) >= 0.5]
    kept_vals = [out[f"{c}_kept"] for c in kept_conds if f"{c}_kept" in out]
    if kept_vals:
        out["kept_ovl"] = mean(kept_vals)
    if "lone_core_split" in out:
        out["split_lone"] = out["lone_core_split"]
    if "single_split" in out:
        out["split_single"] = out["single_split"]
    if all_level_errs:
        out["level_err_abs_med"] = median(abs(v) for v in all_level_errs)
    out["kept_ovl_n_excluded"] = sum(excluded.get(c, 0) for c in kept_conds)
    out["split_lone_n_excluded"] = excluded.get("lone_core", 0)
    out["split_single_n_excluded"] = excluded.get("single", 0)
    out["none_out_rel_mix_db_n_excluded"] = excluded.get("none", 0)
    return out
