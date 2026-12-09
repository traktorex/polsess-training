"""Tiny synthetic PolSESS corpus shared by the activity-pattern and val_css tests.

Float32 WAVs whose mix file is the exact sum of its layer files, so every
expected mixture can be rebuilt from the layers and compared to the dataset
output (CPU-only, no real corpus).

Geometry (SR = 8 kHz, 4 s clips, so the turn/lone_core EDGE_MARGIN_S = 1 s fits):
- speaker 1 (every row): positive noise with planted zero pauses at
  SPK1_PAUSES = [1.2, 1.8) (0.6 s) and [2.6, 2.9) (0.3 s), plus a 0.1 s gap at
  [3.3, 3.4) that is shorter than PolSESSDataset.PAUSE_MIN_S;
- speaker 2 (every row): positive noise with only a 0.3 s pause at [2.0, 2.3),
  so it has no pause >= ONSET_PAUSE_MIN_REVERB_S (0.5 s): the reverb ramp-in path.
Rows alternate indoor (even, with reverb layers) / outdoor (odd).
"""

import numpy as np
import pandas as pd
import soundfile as sf
import torch

SR = 8000
DURATION_S = 4.0
T = int(SR * DURATION_S)
CORPUS = "PolSESS_SYN"
N_ROWS = 10

SPK1_PAUSES = [(1.2, 1.8), (2.6, 2.9)]
SPK1_SHORT_GAP = (3.3, 3.4)
SPK2_PAUSES = [(2.0, 2.3)]


def _silence(signal, spans):
    for start, end in spans:
        signal[int(round(start * SR)) : int(round(end * SR))] = 0.0
    return signal


def _write(path, signal):
    sf.write(str(path), signal, SR, subtype="FLOAT")


def build_corpus(data_root, subsets=("train", "val")):
    """Write the corpus under ``data_root``; return layers[subset][row] -> dict of tensors."""
    rng = np.random.default_rng(0)
    layers = {}
    for subset in subsets:
        base = data_root / subset
        for folder in ("mix", "clean", "scene", "event", "sp1_reverb", "sp2_reverb", "ev_reverb"):
            (base / folder).mkdir(parents=True, exist_ok=True)
        rows, subset_layers = [], []
        for i in range(N_ROWS):
            indoor = i % 2 == 0
            # Positive dry speakers so g = target / dry is defined outside the pauses.
            s1 = (0.05 + 0.05 * rng.random(T)).astype(np.float32)
            s2 = (0.05 + 0.05 * rng.random(T)).astype(np.float32)
            lay = {
                "speaker1": _silence(s1, SPK1_PAUSES + [SPK1_SHORT_GAP]),
                "speaker2": _silence(s2, SPK2_PAUSES),
                "scene": (0.05 * rng.standard_normal(T)).astype(np.float32),
                "event": (0.05 * rng.standard_normal(T)).astype(np.float32),
            }
            if indoor:
                for key in ("sp1_reverb", "sp2_reverb", "ev_reverb"):
                    lay[key] = (0.02 * rng.standard_normal(T)).astype(np.float32)
            lay["mix"] = sum(lay.values()).astype(np.float32)

            row = {
                "mixFile": f"mix_{i}.wav",
                "speaker1File": f"s1_{i}.wav",
                "speaker2File": f"s2_{i}.wav",
                "sceneFile": f"scene_{i}.wav",
                "eventFile": f"event_{i}.wav",
                "reverbForSpeaker1": f"r1_{i}.wav" if indoor else None,
                "reverbForSpeaker2": f"r2_{i}.wav" if indoor else None,
                "reverbForEvent": f"rev_{i}.wav" if indoor else None,
            }
            _write(base / "mix" / row["mixFile"], lay["mix"])
            _write(base / "clean" / row["speaker1File"], lay["speaker1"])
            _write(base / "clean" / row["speaker2File"], lay["speaker2"])
            _write(base / "scene" / row["sceneFile"], lay["scene"])
            _write(base / "event" / row["eventFile"], lay["event"])
            if indoor:
                _write(base / "sp1_reverb" / row["reverbForSpeaker1"], lay["sp1_reverb"])
                _write(base / "sp2_reverb" / row["reverbForSpeaker2"], lay["sp2_reverb"])
                _write(base / "ev_reverb" / row["reverbForEvent"], lay["ev_reverb"])
            rows.append(row)
            subset_layers.append({k: torch.from_numpy(v) for k, v in lay.items()})
        pd.DataFrame(rows).to_csv(base / f"corpus_{CORPUS}_{subset}_final.csv", index=False)
        layers[subset] = subset_layers
    return layers


def variant_mix(lay, variant, indoor):
    """Expected two-speaker SB mix for a variant, rebuilt from the layer files."""
    mix = lay["speaker1"] + lay["speaker2"]
    if indoor and variant != "C":
        mix = mix + lay["sp1_reverb"] + lay["sp2_reverb"]
    if "S" in variant:
        mix = mix + lay["scene"]
    if "E" in variant:
        mix = mix + lay["event"]
        if indoor:
            mix = mix + lay["ev_reverb"]
    return mix


def contribution(lay, k, variant, indoor):
    """Speaker k's layers still present in the variant mix."""
    contrib = lay[f"speaker{k}"]
    if indoor and variant != "C":
        contrib = contrib + lay[f"sp{k}_reverb"]
    return contrib


def layers_of(ds, i, subset_layers):
    """Layers of dataset item i, matched by mix file name (variant filtering
    can drop rows, so the dataset index is not always the row index)."""
    mix_file = ds.metadata.iloc[i]["mixFile"]  # "mix_<row>.wav"
    return subset_layers[int(mix_file[len("mix_") : -len(".wav")])]


def is_indoor(ds, i):
    return pd.notna(ds.metadata.iloc[i]["reverbForSpeaker1"])
