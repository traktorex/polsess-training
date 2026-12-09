"""Fixed-geometry validation set for speaker-activity patterns ("val_css").

The regular PolSESS validation set keeps both speakers active over the whole 4 s
clip, so it cannot see what a separator does on the windows a continuous or
diarization-routed pipeline presents: a short overlap core between two solo
stretches, a lone voice with the other speaker elsewhere in the window, one
speaker only, or no speech at all. Nor can a scale-invariant SI-SDR see an
output that is right in content but wrong in level. This dataset builds those
windows from the val split with fixed geometry, one condition per item in
rotation, so every epoch and every run scores the same items.

Conditions (A = speaker 1 on even items, speaker 2 on odd; c = clip centre):
    full        both speakers over the whole clip (the plain variant mixture)
    imb10       as full, speaker B 10 dB down (its target too)
    turn_L      A active [0, c + L/2], B active [c - L/2, T]; core = the overlap,
                L in {0.25, 0.5, 1.0, 2.0} s
    lone_core   A active [0, c + 0.6], B active [c + 1.0, T]; core = [c, c + 0.6],
                where A speaks alone while B is elsewhere in the window
    single      A only
    none        background only (falls back to ``single`` on the C variant,
                which has no background)

Cuts are raised-cosine fades of 100 ms at the nominal times (no pause snapping:
the geometry must be fixed, and the reverb layer follows the dry envelope).
The item carries the core bounds in seconds and the number of active speakers;
utils/css_metrics.py reads the outputs on the core.
"""

from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import Dataset

from .polsess_dataset import PolSESSDataset, raised_cosine_step

CSS_CONDITIONS = (
    "full", "imb10", "turn_0.25", "turn_0.5", "turn_1.0", "turn_2.0", "lone_core", "single", "none",
)
TURN_CONDITIONS = ("turn_0.25", "turn_0.5", "turn_1.0", "turn_2.0")
FADE_S = 0.1
IMBALANCE_DB = 10.0
LONE_SOLO_S = 0.6   # A speaks alone this long after the clip centre ...
LONE_GAP_S = 0.4    # ... then a gap of this length before B starts


class CSSValidationDataset(Dataset):
    """Wraps a val/test ``PolSESSDataset`` (task SB, no activity patterns) and
    applies one fixed condition per item (``CSS_CONDITIONS[i % 9]``)."""

    def __init__(self, base: PolSESSDataset):
        if base.task != "SB":
            raise ValueError("CSSValidationDataset needs an SB base dataset")
        if base.activity_patterns:
            raise ValueError("CSSValidationDataset applies its own patterns: build the base without activity_patterns")
        self.base = base

    def __len__(self):
        return len(self.base)

    @staticmethod
    def condition_of(idx: int) -> str:
        return CSS_CONDITIONS[idx % len(CSS_CONDITIONS)]

    def __getitem__(self, idx) -> Dict[str, Any]:
        item = self.base.load_item_layers(idx)
        condition = self.condition_of(idx)
        if condition == "none" and item["variant"] == "C":
            condition = "single"
        sr = self.base.item_sample_rate(item)
        n = item["mix"].shape[-1]
        duration = n / sr
        c = duration / 2
        a, b = (1, 2) if idx % 2 == 0 else (2, 1)
        ones, zeros = torch.ones(n), torch.zeros(n)
        envelopes: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        core = (0.0, duration)
        n_active = 2

        if condition == "imb10":
            g = ones * 10.0 ** (-IMBALANCE_DB / 20.0)
            envelopes[b] = (g, g)
        elif condition in TURN_CONDITIONS:
            length = float(condition.split("_")[1])
            g_a = raised_cosine_step(n, sr, c + length / 2, FADE_S, rising=False)
            g_b = raised_cosine_step(n, sr, c - length / 2, FADE_S, rising=True)
            envelopes = {a: (g_a, g_a), b: (g_b, g_b)}
            core = (c - length / 2, c + length / 2)
        elif condition == "lone_core":
            g_a = raised_cosine_step(n, sr, c + LONE_SOLO_S, FADE_S, rising=False)
            g_b = raised_cosine_step(n, sr, c + LONE_SOLO_S + LONE_GAP_S, FADE_S, rising=True)
            envelopes = {a: (g_a, g_a), b: (g_b, g_b)}
            core = (c, c + LONE_SOLO_S)
        elif condition == "single":
            envelopes[b] = (zeros, zeros)
            n_active = 1
        elif condition == "none":
            envelopes = {1: (zeros, zeros), 2: (zeros, zeros)}
            n_active = 0

        if envelopes:
            mix, clean = self.base.apply_envelopes(item, envelopes)
        else:
            mix, clean = item["mix"], item["clean"]
        return {
            "mix": mix,
            "clean": clean,
            "background_complexity": item["variant"],
            "condition": condition,
            "core": core,
            "n_active": n_active,
            "speaker_a": a,
        }


def css_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "mix": torch.stack([s["mix"] for s in batch]),
        "clean": torch.stack([s["clean"] for s in batch]),
        "background_complexity": [s["background_complexity"] for s in batch],
        "condition": [s["condition"] for s in batch],
        "core": [s["core"] for s in batch],
        "n_active": [s["n_active"] for s in batch],
        "speaker_a": [s["speaker_a"] for s in batch],
    }
