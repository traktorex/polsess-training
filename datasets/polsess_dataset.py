"""PolSESS Dataset for Speech Enhancement/Separation with MM-IPC augmentation."""

import math

import pandas as pd
import soundfile as sf
import torch
import torchaudio
import random
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple


# ----------------------------------------------------------------------------
# Envelope and pause helpers (module level so datasets/css_validation.py can
# build the same envelopes with fixed geometry).
# ----------------------------------------------------------------------------

def raised_cosine_step(num_samples: int, sample_rate: int, t_cut: float, fade_s: float, rising: bool) -> torch.Tensor:
    """Envelope in [0, 1]: a raised-cosine ramp of ``fade_s`` seconds ending (rising)
    or starting (falling) at ``t_cut`` seconds, flat elsewhere.

    rising:  0 before ``t_cut - fade_s``, ramps 0 -> 1, 1 from ``t_cut`` on
             (the ramp sits BEFORE the cut, inside the silence that precedes the speech).
    falling: 1 before ``t_cut``, ramps 1 -> 0 over [t_cut, t_cut + fade_s), 0 after
             (the ramp sits AFTER the cut, inside the silence that follows the speech).
    """
    env = torch.zeros(num_samples) if rising else torch.ones(num_samples)
    cut = int(round(t_cut * sample_rate))
    fade = max(1, int(round(fade_s * sample_rate)))
    n = torch.arange(fade, dtype=torch.float32)
    ramp_up = 0.5 * (1.0 - torch.cos(math.pi * (n + 0.5) / fade))  # 0 -> 1, strictly inside (0, 1)
    if rising:
        start = cut - fade
        lo, hi = max(start, 0), min(cut, num_samples)
        if hi > lo:
            env[lo:hi] = ramp_up[lo - start : hi - start]
        env[max(cut, 0):] = 1.0
    else:
        lo, hi = max(cut, 0), min(cut + fade, num_samples)
        if hi > lo:
            env[lo:hi] = ramp_up.flip(0)[lo - cut : hi - cut]
        env[max(cut + fade, 0):] = 0.0
    return env


def speech_pauses(dry: torch.Tensor, sample_rate: int, frame_s: float = 0.02, threshold_db: float = -40.0,
                  min_pause_s: float = 0.2) -> List[Tuple[float, float]]:
    """Pauses of a dry speaker file: runs of ``frame_s`` frames whose energy is
    more than ``threshold_db`` below the loudest frame, lasting ``min_pause_s`` or
    longer. Returned as (start_s, end_s), including leading and trailing silence.
    """
    frame = max(1, int(round(frame_s * sample_rate)))
    n_frames = dry.shape[-1] // frame
    if n_frames == 0:
        return []
    energy = (dry[: n_frames * frame].reshape(n_frames, frame) ** 2).mean(dim=1)
    energy_db = 10 * torch.log10(energy + 1e-12)
    inactive = energy_db <= energy_db.max() - abs(threshold_db)
    pauses = []
    i = 0
    while i < n_frames:
        if inactive[i]:
            j = i
            while j < n_frames and inactive[j]:
                j += 1
            if (j - i) * frame_s >= min_pause_s:
                pauses.append((i * frame_s, j * frame_s))
            i = j
        else:
            i += 1
    return pauses


def lowest_energy_time(dry: torch.Tensor, sample_rate: int, t: float, radius_s: float, frame_s: float = 0.02) -> float:
    """Centre time of the lowest-energy ``frame_s`` frame within ``t ± radius_s``."""
    frame = max(1, int(round(frame_s * sample_rate)))
    n_frames = dry.shape[-1] // frame
    lo = max(0, int((t - radius_s) / frame_s))
    hi = min(n_frames, int((t + radius_s) / frame_s) + 1)
    if hi <= lo:
        return t
    energy = (dry[lo * frame : hi * frame].reshape(hi - lo, frame) ** 2).mean(dim=1)
    return (lo + int(energy.argmin()) + 0.5) * frame_s


class PolSESSDataset(Dataset):
    """
    Dataset for PolSESS with MM-IPC augmentation.

    Args:
        data_root: Root directory containing train/val/test folders
        subset: 'train', 'val', or 'test'
        task: 'ES' (enhance one speaker), 'EB' (enhance both speakers, one
            output) or 'SB' (separate both speakers, two outputs)
        allowed_variants: MM-IPC variants (None = all, ['SER'] = specific, ['SER','SR'] = subset)
        max_samples: Maximum number of samples to load (None = all samples)
        sample_rate: Expected sampling rate of the corpus files in Hz (None =
            don't check). The loader itself is rate-agnostic — it returns the
            files as stored — so this is purely a guard: the first mix file's
            header is compared against it at construction and a mismatch raises,
            because a model trained on the wrong rate fails silently otherwise.
        activity_patterns: SB only. Mapping pattern name -> share (shares sum
            to 1) of the per-item speaker-activity patterns drawn on top of the
            MM-IPC variant; see ACTIVITY_PATTERNS and the activity-pattern rules
            in the algebra comment above ``_apply_mmipc``. None (default) = off,
            every item is the ordinary two-speaker mixture and the dataset draws
            no extra random numbers, so runs without patterns draw the same
            stream as a dataset built without this option.
        level_imbalance_db: SB only, with activity_patterns. With probability
            LEVEL_IMBALANCE_PROB one speaker's layers (and its target) are scaled
            by a uniform random attenuation in [-level_imbalance_db, 0] dB on top
            of the corpus's own ±5 dB SSR. 0.0 (default) = off.
    """

    INDOOR_VARIANTS = ["SER", "SR", "ER", "R", "C"]
    OUTDOOR_VARIANTS = ["SE", "S", "E", "C"]

    # Speaker-activity patterns (SB only). Speaker A keeps the leading role in
    # every pattern, speaker B the trailing one; which corpus speaker is A is a
    # 50/50 draw per item.
    #   both_full  both speakers active over the whole clip (the plain corpus item)
    #   turn       A active [0, c + L/2], B active [c - L/2, T]: a speaker turn
    #              with an overlap core of L seconds
    #   lone_core  A active [0, a], B active [a + G, T]: a turn with a gap of G
    #              seconds, no overlap
    #   single     A only (B's layers cancelled, B's target all-zero)
    #   none       background only (both cancelled, both targets all-zero)
    ACTIVITY_PATTERNS = ("both_full", "turn", "lone_core", "single", "none")

    TURN_CORE_MIN_S, TURN_CORE_MAX_S = 0.1, 2.0   # L, log-uniform
    LONE_GAP_MIN_S, LONE_GAP_MAX_S = 0.2, 1.5     # G, uniform
    EDGE_MARGIN_S = 1.0                            # a turn's cuts stay this far from the clip edges
    SOLO_MIN_S = 0.5                               # the leading speaker's cut stays this far from the clip end
    # Shortest clip on which turn and lone_core keep their geometry (3.5 s): a
    # turn's onset stays EDGE_MARGIN_S from the start and its offset, up to
    # TURN_CORE_MAX_S later, SOLO_MIN_S from the end; a lone core's onset, up to
    # LONE_GAP_MAX_S after the offset, stays EDGE_MARGIN_S from both edges.
    MIN_TURN_CLIP_S = max(EDGE_MARGIN_S + TURN_CORE_MAX_S + SOLO_MIN_S, 2 * EDGE_MARGIN_S + LONE_GAP_MAX_S)

    # Cuts snap to pauses of the dry speaker file (energy VAD), so the gated
    # speaker is muted at a natural boundary rather than mid-word.
    PAUSE_SNAP_RADIUS_S = 0.5      # a pause boundary within this radius of the requested cut is used
    PAUSE_MIN_S = 0.2              # shortest run of silence that counts as a pause
    ONSET_PAUSE_MIN_REVERB_S = 0.5 # an onset cut on a reverb-bearing variant needs this much pause before it
    SNAP_FADE_S = 0.02             # fade used when the cut sits inside a pause
    FALLBACK_FADE_S = 0.1          # fade used when no pause is near (cut at the local energy minimum)
    FALLBACK_SEARCH_RADIUS_S = 0.3
    REVERB_RELEASE_S = 0.5         # after an offset cut, the speaker's reverb layer decays over this long
    REVERB_ATTACK_S = 0.5          # after a non-snapped onset cut on a reverb-bearing item, its reverb layer ramps in over this long
    LEVEL_IMBALANCE_PROB = 0.5

    def __init__(
        self,
        data_root,
        subset="train",
        task="ES",
        allowed_variants=None,
        max_samples=None,
        sample_rate: Optional[int] = None,
        activity_patterns: Optional[Dict[str, float]] = None,
        level_imbalance_db: float = 0.0,
    ):
        self.data_root = Path(data_root)
        self.subset = subset
        self.task = task
        self.max_samples = max_samples
        self.sample_rate = sample_rate

        if activity_patterns is not None:
            self._validate_activity_patterns(activity_patterns, task)
        if level_imbalance_db < 0:
            raise ValueError(f"level_imbalance_db must be >= 0, got {level_imbalance_db}")
        if level_imbalance_db > 0 and task != "SB":
            raise ValueError(f"level_imbalance_db requires task='SB' (got task={task!r}).")
        if level_imbalance_db > 0 and not activity_patterns:
            raise ValueError(
                "level_imbalance_db is applied by the activity-pattern draw, so it needs "
                "activity_patterns (use {'both_full': 1.0} for imbalance on plain items)."
            )
        self.activity_patterns = dict(activity_patterns) if activity_patterns else None
        self.level_imbalance_db = float(level_imbalance_db)
        # The Trainer clears this for warm-up epochs (training.activity_patterns_start_epoch);
        # with it False the item is the plain variant mixture.
        self.patterns_enabled = True
        self._allowed_variants = None  # Private attribute

        # Load full metadata (unfiltered)
        csv_path = self._metadata_csv(subset)
        try:
            self.full_metadata = pd.read_csv(csv_path)
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"No metadata CSV for the {subset!r} split of {self.data_root}: expected {csv_path}. "
                f"PolSESSDataset reads <data_root>/<subset>/corpus_<name>_<subset>_final.csv, "
                f"where <name> is normally the data_root folder's name."
            ) from e

        # Apply filtering via property setter
        self.allowed_variants = allowed_variants

        if sample_rate is not None:
            self._check_sample_rate(sample_rate)
        if self.activity_patterns and any(self.activity_patterns.get(p, 0) > 0 for p in ("turn", "lone_core")):
            self._check_pattern_clip_length()

    def _metadata_csv(self, subset: str) -> Path:
        """The split's metadata CSV, ``<data_root>/<subset>/corpus_<name>_<subset>_final.csv``.

        ``<name>`` is the corpus name the generator gives the CSV, normally the
        data_root folder's name. If the folder was renamed, the only
        ``corpus_*_<subset>_final.csv`` in the split folder is used. Returns the
        expected path when there is no candidate at all (reading it then fails
        with an explanation, see __init__).
        """
        expected = self.data_root / subset / f"corpus_{self.data_root.name}_{subset}_final.csv"
        if expected.exists():
            return expected
        candidates = sorted((self.data_root / subset).glob(f"corpus_*_{subset}_final.csv"))
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            raise FileNotFoundError(
                f"No metadata CSV named {expected.name} in {expected.parent}, and several "
                f"candidates, so none is chosen: {[c.name for c in candidates]}."
            )
        return expected

    @classmethod
    def _validate_activity_patterns(cls, shares: Dict[str, float], task: str):
        unknown = set(shares) - set(cls.ACTIVITY_PATTERNS)
        if unknown:
            raise ValueError(
                f"Unknown activity pattern(s) {sorted(unknown)}; allowed: {list(cls.ACTIVITY_PATTERNS)}"
            )
        if any(v < 0 for v in shares.values()) or abs(sum(shares.values()) - 1.0) > 1e-6:
            raise ValueError(f"activity_patterns shares must be >= 0 and sum to 1, got {shares}")
        if task != "SB":
            raise ValueError(f"activity_patterns require task='SB' (got task={task!r}).")

    def _check_sample_rate(self, expected: int):
        """Raise if the corpus files are not stored at ``expected`` Hz.

        Reads only the header of the first mix file in the (unfiltered) split —
        every file in a PolSESS render shares one rate, so one probe suffices.
        """
        if len(self.full_metadata) == 0:
            return
        first_mix = self.data_root / self.subset / "mix" / self.full_metadata.iloc[0]["mixFile"]
        actual = sf.info(str(first_mix)).samplerate
        if actual != expected:
            raise ValueError(
                f"PolSESS corpus at {self.data_root} is stored at {actual} Hz but the "
                f"config says data.sample_rate={expected}. Point data_root "
                f"(--data-root, or data.polsess.data_root in the YAML) at a corpus "
                f"rendered at {expected} Hz. A corpus at {actual} Hz needs a config "
                f"made for that rate: kernel and STFT sizes are in samples."
            )

    def _check_pattern_clip_length(self):
        """Raise if the clips are too short for the turn / lone_core geometry.

        Reads only the header of the first mix file of the split, like
        _check_sample_rate (a PolSESS render has one clip length);
        _apply_activity_pattern checks every item it gates as well.
        """
        if len(self.full_metadata) == 0:
            return
        first_mix = self.data_root / self.subset / "mix" / self.full_metadata.iloc[0]["mixFile"]
        info = sf.info(str(first_mix))
        self._require_pattern_clip_length(info.frames / info.samplerate)

    def _require_pattern_clip_length(self, duration: float):
        if duration < self.MIN_TURN_CLIP_S:
            raise ValueError(
                f"The turn and lone_core activity patterns need clips of at least "
                f"{self.MIN_TURN_CLIP_S:g} s; this corpus has {duration:.2f} s clips "
                f"({self.data_root}). Give those patterns a share of 0, or use longer clips."
            )

    @property
    def allowed_variants(self):
        """Get currently allowed MM-IPC variants."""
        return self._allowed_variants

    @allowed_variants.setter
    def allowed_variants(self, variants):
        """Set allowed variants and re-filter metadata."""
        self._allowed_variants = variants
        self._filter_metadata()

    def _filter_metadata(self):
        """Filter metadata based on allowed_variants and max_samples."""
        # Start with full metadata
        self.metadata = self.full_metadata.copy()

        # Filter by variants if specified
        if self._allowed_variants:
            needs_reverb = any(v in self.INDOOR_VARIANTS for v in self._allowed_variants)
            needs_no_reverb = any(
                v in self.OUTDOOR_VARIANTS for v in self._allowed_variants
            )

            if needs_reverb and not needs_no_reverb:
                self.metadata = self.metadata[
                    self.metadata["reverbForSpeaker1"].notna()
                ].reset_index(drop=True)
            elif needs_no_reverb and not needs_reverb:
                self.metadata = self.metadata[
                    self.metadata["reverbForSpeaker1"].isna()
                ].reset_index(drop=True)

        # Limit dataset size if specified
        if self.max_samples is not None:
            self.metadata = self.metadata.head(self.max_samples).reset_index(drop=True)

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        item = self.load_item_layers(idx)
        mix, clean = item["mix"], item["clean"]
        pattern = "both_full"
        if self.task == "SB" and self.activity_patterns and self.patterns_enabled:
            rng = self._pattern_rng(idx)
            mix, clean, pattern = self._apply_activity_pattern(item, rng)
        return {
            "mix": mix,
            "clean": clean,
            "background_complexity": item["variant"],
            "activity_pattern": pattern,
        }

    def load_item_layers(self, idx) -> Dict[str, Any]:
        """The MM-IPC variant mixture of item ``idx`` together with what is
        needed to gate a speaker afterwards (used by __getitem__ and by
        datasets/css_validation.py).

        Returns a dict with ``mix`` [T], ``clean`` (task target), ``audio``
        (the lazily loaded layers), ``paths``, ``variant``, ``has_reverb`` and
        ``sample_rate``.
        """
        row = self.metadata.iloc[idx]
        has_reverb = pd.notna(row["reverbForSpeaker1"])

        paths = self._build_paths(row, has_reverb)
        variant = self._choose_variant(has_reverb, idx)
        audio = self._lazy_load(paths, variant, has_reverb)
        mix = self._apply_mmipc(audio, has_reverb)
        clean = self._compute_clean(audio)
        return {
            "mix": mix,
            "clean": clean,
            "audio": audio,
            "paths": paths,
            "variant": variant,
            "has_reverb": has_reverb,
            "sample_rate": self.sample_rate,  # None when unchecked; see item_sample_rate
        }

    @staticmethod
    def item_sample_rate(item: Dict[str, Any]) -> int:
        """The item's sampling rate: the configured one, else read from the mix
        file header (only patterns need it, so the header is read lazily)."""
        if item["sample_rate"] is None:
            item["sample_rate"] = sf.info(str(item["paths"]["mix"])).samplerate
        return item["sample_rate"]

    def _build_paths(self, row, has_reverb):
        """Build dictionary of file paths."""
        paths = {
            "mix": self.data_root / self.subset / "mix" / row["mixFile"],
            "speaker1": self.data_root / self.subset / "clean" / row["speaker1File"],
            "speaker2": self.data_root / self.subset / "clean" / row["speaker2File"],
            "scene": self.data_root / self.subset / "scene" / row["sceneFile"],
            "event": self.data_root / self.subset / "event" / row["eventFile"],
        }

        if has_reverb:
            paths["sp1_reverb"] = (
                self.data_root / self.subset / "sp1_reverb" / row["reverbForSpeaker1"]
            )
            paths["sp2_reverb"] = (
                self.data_root / self.subset / "sp2_reverb" / row["reverbForSpeaker2"]
            )
            paths["ev_reverb"] = (
                self.data_root / self.subset / "ev_reverb" / row["reverbForEvent"]
            )

        return paths

    def _choose_variant(self, has_reverb, idx):
        """Choose MM-IPC variant, respecting reverb compatibility.

        For the val and test subsets, selection is deterministic (seeded by idx)
        so each sample gets the same variant across epochs and across runs
        (reproducible evaluation). Only training draws randomly.
        """
        # Get compatible variants
        if self.allowed_variants:
            compatible = [
                v
                for v in self.allowed_variants
                if v in (self.INDOOR_VARIANTS if has_reverb else self.OUTDOOR_VARIANTS)
            ]
            if not compatible:
                raise ValueError(
                    f"No compatible variant in {self.allowed_variants} for has_reverb={has_reverb}"
                )
        else:
            compatible = self.INDOOR_VARIANTS if has_reverb else self.OUTDOOR_VARIANTS

        # For val/test, use deterministic selection (seeded by sample index)
        if self.subset in ("val", "test"):
            rng = random.Random(idx)
            return rng.choice(compatible)

        # For training, use random selection
        return random.choice(compatible)

    def _lazy_load(self, paths, variant, has_reverb):
        """Load only files needed for this task and variant.

        Variant letters indicate which components to KEEP:
        - "S" = keep Scene
        - "E" = keep Event
        - "R" = keep Reverb
        - "C" = Clean (remove all: scene, event, reverb)
        """
        audio = {}

        # Always load mix and speakers
        audio["mix"], _ = torchaudio.load(paths["mix"])
        audio["speaker1"], _ = torchaudio.load(paths["speaker1"])
        audio["speaker2"], _ = torchaudio.load(paths["speaker2"])

        # Load components to remove based on variant
        if "S" not in variant:
            audio["scene"], _ = torchaudio.load(paths["scene"])

        if "E" not in variant:
            audio["event"], _ = torchaudio.load(paths["event"])
            if has_reverb:
                audio["ev_reverb"], _ = torchaudio.load(paths["ev_reverb"])

        # Load speaker reverbs to remove (indoor samples only)
        if has_reverb:
            if variant == "C":
                # C variant: remove ALL reverb (cleanest output)
                audio["sp1_reverb"], _ = torchaudio.load(paths["sp1_reverb"])
                audio["sp2_reverb"], _ = torchaudio.load(paths["sp2_reverb"])
            elif self.task == "ES":
                # ES task: always remove sp2_reverb (along with speaker2)
                audio["sp2_reverb"], _ = torchaudio.load(paths["sp2_reverb"])

        for key in audio:
            audio[key] = self._ensure_1d(audio[key])

        return audio

    def _ensure_1d(self, tensor):
        while tensor.dim() > 1 and tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        return tensor

    # ------------------------------------------------------------------
    # MM-IPC variant algebra (executable proof: scripts/audit_mmipc.py)
    # ------------------------------------------------------------------
    # Every mixture is rendered from an additive layer decomposition
    # (Klec et al., "A Solution for Developing Corpora for Polish Speech
    # Enhancement in Complex Acoustic Environments", Eq. 1):
    #
    #   indoor  (has_reverb):
    #     mix = sp1_dry + sp1_reverb + sp2_dry + sp2_reverb
    #           + scene + event_dry + event_reverb
    #   outdoor (no reverb):
    #     mix = sp1_dry + sp2_dry + scene + event_dry
    #
    # The scene layer carries no separate reverb tail (it is ambient
    # background rendered directly into the room). Layer -> stored file:
    #     sp1_dry      = clean/speaker1File          sp2_dry      = clean/speaker2File
    #     scene        = scene/sceneFile             event_dry    = event/eventFile
    #     sp1_reverb   = sp1_reverb/reverbForSpeaker1  (indoor only)
    #     sp2_reverb   = sp2_reverb/reverbForSpeaker2  (indoor only)
    #     event_reverb = ev_reverb/reverbForEvent      (indoor only)
    #
    # MM-IPC removes a layer by subtracting its stored file (subtraction ==
    # adding the phase-inverted signal). Variant letters name what is KEPT
    # (S=scene, E=event, R=speaker reverb tail; C=clean, keep none).
    #
    #   Background layers REMOVED per variant (task-independent):
    #     indoor   SER -> (none)
    #              SR  -> event_dry + event_reverb
    #              ER  -> scene
    #              R   -> scene + event_dry + event_reverb
    #              C   -> scene + event_dry + event_reverb + sp1_reverb + sp2_reverb
    #     outdoor  SE  -> (none)
    #              S   -> event_dry
    #              E   -> scene
    #              C   -> scene + event_dry
    #
    #   Speaker layers removed by TASK, on top of the variant removal:
    #     ES      -> also remove sp2_dry (speaker2) and, indoor, sp2_reverb
    #                (speaker 2 is cancelled tail-and-all — never a half-removal)
    #     EB / SB -> keep both speakers (no speaker removal)
    #
    #   Target (_compute_clean):
    #     ES -> sp1_dry     EB -> sp1_dry + sp2_dry     SB -> [sp1_dry, sp2_dry]
    #
    # Key identity: under ES, the C variant cancels every non-sp1 layer, so the
    # mix collapses to exactly sp1_dry (the dry speaker-1 target). That the
    # augmentation is thus numerically lossless — and that every OTHER variant's
    # retained-layer reconstruction is exact too — is verified end-to-end on real
    # data by scripts/audit_mmipc.py (residual vs. the 16-bit PCM floor, ~1e-4 RMS).
    #
    # Not a double subtraction: for ES indoor non-C variants, speaker 2 is removed
    # via BOTH sp2_dry (task rule) and sp2_reverb (task rule) — correct additive
    # algebra, because reverberated speaker 2 = sp2_dry + sp2_reverb.
    #
    #   Activity patterns (SB only; _apply_activity_pattern), applied AFTER the
    #   variant removal above. Speaker k's layers still present in the variant
    #   mix are its dry file and, indoor with variant != C, its reverb file.
    #   Each gets a gain envelope in [0, 1] (g_dry, g_rev; 1 = untouched):
    #     mix      -= (1 - g_dry) * spk_dry  +  (1 - g_rev) * spk_reverb
    #     target_k  = g_dry * spk_dry
    #   Exact layer algebra wherever g is 0 or 1. An offset cut (the speaker
    #   stops) lets g_rev release over REVERB_RELEASE_S so the natural tail
    #   stays in the mixture; the target is the dry signal, so this costs
    #   nothing. An onset cut (the speaker starts late) removes the layers
    #   before the cut; what remains of the reverb file right after the cut is
    #   the tail of speech that is no longer in the mix ("ghost reverb"), so on
    #   reverb-bearing variants an onset cut is placed at the end of a pause of
    #   at least ONSET_PAUSE_MIN_REVERB_S when one is near (the stored tail
    #   decays by 13 dB or more over 0.5 s, 90th percentile; measured on the
    #   validation set of the paper's corpus). Without such a pause -- most
    #   items: the median longest pause in a 4 s file of that set is 0.2 s --
    #   the dry layer is cut at a local
    #   energy minimum and the reverb layer ramps in over REVERB_ATTACK_S, so
    #   the ghost is attenuated while it decays (product of ramp and decay:
    #   about -25 dB at 0.1 s, -18 dB at 0.25 s re the pre-cut reverb level).
    #   The room "fades in" for half a second on those items; the target is
    #   unaffected.
    #   Level imbalance multiplies one speaker's envelopes (and target) by a
    #   constant a < 1: also exact layer algebra. The MATLAB-generated corpus
    #   has fully overlapped speakers at ±5 dB SSR; this is how training shows
    #   it turns, lone cores and quieter talkers without a new corpus render.
    def _apply_mmipc(self, audio, has_reverb):
        """Apply MM-IPC by removing components from mix.

        See the variant-algebra comment block directly above this method for the
        full mix decomposition and per-variant removed-layers truth table;
        scripts/audit_mmipc.py is the executable proof that this reconstruction
        is lossless to the 16-bit PCM quantization floor.
        """
        mix = audio["mix"]
        if has_reverb and "sp1_reverb" in audio:
            mix = mix - audio["sp1_reverb"]
        if has_reverb and "sp2_reverb" in audio:
            mix = mix - audio["sp2_reverb"]

        if self.task == "ES":
            mix = mix - audio["speaker2"]

        if "scene" in audio:
            mix = mix - audio["scene"]
        if "event" in audio:
            mix = mix - audio["event"]
        if "ev_reverb" in audio:
            mix = mix - audio["ev_reverb"]

        return mix

    # ------------------------------------------------------------------
    # Activity patterns
    # ------------------------------------------------------------------
    def _pattern_rng(self, idx):
        """RNG for the activity-pattern draw of item ``idx``: the ``random``
        module for training (seeded per worker by training/setup.py's
        seed_worker), a per-item ``random.Random`` for val/test so the pattern
        is fixed across epochs and runs. The string seed keeps it independent
        of ``_choose_variant``'s ``random.Random(idx)`` stream."""
        if self.subset in ("val", "test"):
            return random.Random(f"pattern-{idx}")
        return random

    def speaker_layers(self, item: Dict[str, Any], k: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Speaker ``k``'s layers still present in the variant mix of ``item``:
        (dry, reverb) with reverb None outdoors and in the C variant. The reverb
        file is loaded here, lazily, only when it is needed."""
        dry = item["audio"][f"speaker{k}"]
        if item["has_reverb"] and item["variant"] != "C":
            reverb, _ = torchaudio.load(item["paths"][f"sp{k}_reverb"])
            return dry, self._ensure_1d(reverb)
        return dry, None

    def apply_envelopes(self, item: Dict[str, Any], envelopes: Dict[int, Tuple[torch.Tensor, torch.Tensor]]):
        """Gate speakers in the variant mix and the SB target.

        ``envelopes`` maps speaker k in {1, 2} -> (g_dry, g_rev), each [T] in
        [0, 1]; speakers not in the dict stay untouched. Returns (mix, clean).
        """
        mix = item["mix"]
        clean = item["clean"].clone()
        for k, (g_dry, g_rev) in envelopes.items():
            dry, reverb = self.speaker_layers(item, k)
            mix = mix - (1.0 - g_dry) * dry
            if reverb is not None:
                mix = mix - (1.0 - g_rev) * reverb
            clean[k - 1] = g_dry * dry
        return mix, clean

    def _draw_pattern(self, rng) -> str:
        u = rng.random()
        acc = 0.0
        for name in self.ACTIVITY_PATTERNS:
            acc += self.activity_patterns.get(name, 0.0)
            if u < acc:
                return name
        return self.ACTIVITY_PATTERNS[0]

    def _offset_envelopes(self, dry, sample_rate, t, lo, hi):
        """Envelopes for a speaker that STOPS around ``t`` seconds. The cut snaps
        to the start of the nearest pause within PAUSE_SNAP_RADIUS_S, else to the
        lowest-energy frame near ``t`` with a FALLBACK_FADE_S fade; either way it
        stays inside [lo, hi] so the realised geometry keeps the drawn pattern.
        The reverb envelope releases over REVERB_RELEASE_S after the cut (the
        natural tail stays in the mixture). Returns (g_dry, g_rev, t_cut)."""
        n = dry.shape[-1]
        starts = [p[0] for p in speech_pauses(dry, sample_rate, min_pause_s=self.PAUSE_MIN_S)
                  if abs(p[0] - t) <= self.PAUSE_SNAP_RADIUS_S and lo <= p[0] <= hi]
        if starts:
            t_cut, fade = min(starts, key=lambda s: abs(s - t)), self.SNAP_FADE_S
        else:
            radius = min(self.FALLBACK_SEARCH_RADIUS_S, t - lo, hi - t)
            t_cut, fade = lowest_energy_time(dry, sample_rate, t, max(radius, 0.0)), self.FALLBACK_FADE_S
        g_dry = raised_cosine_step(n, sample_rate, t_cut, fade, rising=False)
        g_rev = raised_cosine_step(n, sample_rate, t_cut, self.REVERB_RELEASE_S, rising=False)
        return g_dry, g_rev, t_cut

    def _onset_envelopes(self, dry, sample_rate, t, reverb_bearing):
        """Envelopes for a speaker that STARTS around ``t`` seconds.

        Exact case: a pause ends within PAUSE_SNAP_RADIUS_S of ``t`` (on a
        reverb-bearing item it must be at least ONSET_PAUSE_MIN_REVERB_S long, so
        the stored reverb tail of the removed speech has decayed by the time
        speech resumes); the cut is the pause end, both layers share the
        envelope. Otherwise the cut is the lowest-energy frame near ``t`` with a
        FALLBACK_FADE_S fade, and on a reverb-bearing item the reverb layer ramps
        in over REVERB_ATTACK_S instead of stepping: the ghost tail is attenuated
        while it decays (bounded to about -18 dB of the pre-cut reverb level, see
        the algebra comment). Returns (g_dry, g_rev, t_cut)."""
        n = dry.shape[-1]
        min_pause = self.ONSET_PAUSE_MIN_REVERB_S if reverb_bearing else self.PAUSE_MIN_S
        ends = [p[1] for p in speech_pauses(dry, sample_rate, min_pause_s=min_pause)
                if abs(p[1] - t) <= self.PAUSE_SNAP_RADIUS_S]
        if ends:
            t_cut = min(ends, key=lambda e: abs(e - t))
            g = raised_cosine_step(n, sample_rate, t_cut, self.SNAP_FADE_S, rising=True)
            return g, g, t_cut
        t_cut = lowest_energy_time(dry, sample_rate, t, self.FALLBACK_SEARCH_RADIUS_S) + self.FALLBACK_FADE_S / 2
        g_dry = raised_cosine_step(n, sample_rate, t_cut, self.FALLBACK_FADE_S, rising=True)
        if reverb_bearing:
            g_rev = raised_cosine_step(n, sample_rate, t_cut + self.REVERB_ATTACK_S, self.REVERB_ATTACK_S, rising=True)
        else:
            g_rev = g_dry
        return g_dry, g_rev, t_cut

    def _apply_activity_pattern(self, item, rng):
        """Draw a pattern for ``item`` and apply it. Returns (mix, clean, pattern name)."""
        name = self._draw_pattern(rng)
        variant = item["variant"]
        if name == "none" and variant == "C":
            name = "single"  # C has no background: 'none' would be digital silence
        sample_rate = self.item_sample_rate(item)
        n = item["mix"].shape[-1]
        duration = n / sample_rate
        a, b = (1, 2) if rng.random() < 0.5 else (2, 1)  # A leads, B trails
        ones = torch.ones(n)
        zeros = torch.zeros(n)
        envelopes: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        if name == "single":
            envelopes[b] = (zeros, zeros)
        elif name == "none":
            envelopes = {1: (zeros, zeros), 2: (zeros, zeros)}
        elif name in ("turn", "lone_core"):
            self._require_pattern_clip_length(duration)
            lo, hi = self.EDGE_MARGIN_S, duration - self.EDGE_MARGIN_S
            reverb_bearing = item["has_reverb"] and variant != "C"
            if name == "turn":
                # B starts at t_on, A stops core seconds later.
                core = math.exp(rng.uniform(math.log(self.TURN_CORE_MIN_S), math.log(self.TURN_CORE_MAX_S)))
                t_on = rng.uniform(lo, max(lo, hi - core))
                g_dry_b, g_rev_b, t_on = self._onset_envelopes(item["audio"][f"speaker{b}"], sample_rate, t_on, reverb_bearing)
                t_off = t_on + core
                g_dry_a, g_rev_a, _ = self._offset_envelopes(
                    item["audio"][f"speaker{a}"], sample_rate, t_off, t_on + self.TURN_CORE_MIN_S / 2, duration - self.SOLO_MIN_S)
            else:
                # A stops at t_off, B starts gap seconds later.
                gap = rng.uniform(self.LONE_GAP_MIN_S, self.LONE_GAP_MAX_S)
                t_on = rng.uniform(lo + gap, max(lo + gap, hi))
                g_dry_b, g_rev_b, t_on = self._onset_envelopes(item["audio"][f"speaker{b}"], sample_rate, t_on, reverb_bearing)
                t_off = t_on - gap
                g_dry_a, g_rev_a, _ = self._offset_envelopes(
                    item["audio"][f"speaker{a}"], sample_rate, t_off, self.SOLO_MIN_S, t_on - self.LONE_GAP_MIN_S / 2)
            envelopes = {a: (g_dry_a, g_rev_a), b: (g_dry_b, g_rev_b)}

        if self.level_imbalance_db > 0 and name in ("both_full", "turn", "lone_core") \
                and rng.random() < self.LEVEL_IMBALANCE_PROB:
            k = rng.choice((1, 2))
            gain = 10.0 ** (-rng.uniform(0.0, self.level_imbalance_db) / 20.0)
            g_dry, g_rev = envelopes.get(k, (ones, ones))
            envelopes[k] = (g_dry * gain, g_rev * gain)

        if not envelopes:
            return item["mix"], item["clean"], name
        mix, clean = self.apply_envelopes(item, envelopes)
        return mix, clean, name

    def _compute_clean(self, audio):
        """Compute clean target based on task."""
        if self.task == "EB":
            return audio["speaker1"] + audio["speaker2"]
        elif self.task == "ES":
            return audio["speaker1"]
        elif self.task == "SB":
            return torch.stack([audio["speaker1"], audio["speaker2"]])
        else:
            raise ValueError(f"Invalid task: {self.task}")

    def condition_labels(self):
        """Return per-sample acoustic-condition labels for stratified analysis.

        Surfaces the corpus columns describing each mixture's acoustic condition
        — ``sceneClass`` (background scene category), ``eventClass`` (foreground
        event category) and ``SSR`` (speaker-to-speaker ratio in dB) — aligned
        row-for-row with this dataset's active ``metadata`` (i.e. after
        allowed_variants / max_samples filtering), so row *i* here corresponds to
        ``self[i]``. Standalone accessor for per-condition SI-SDRi breakdowns;
        deliberately NOT wired into training or evaluation.

        Returns:
            pandas.DataFrame with whichever of ['sceneClass', 'eventClass', 'SSR']
            exist in the corpus, indexed 0..len(self)-1.
        """
        wanted = ["sceneClass", "eventClass", "SSR"]
        present = [c for c in wanted if c in self.metadata.columns]
        return self.metadata[present].reset_index(drop=True)


def polsess_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate function for PolSESS dataset.

    Args:
        batch: List of samples from PolSESSDataset

    Returns:
        Dictionary with batched tensors:
            - "mix": [B, T] mixed/noisy audio
            - "clean": [B, T] or [B, 2, T] clean target(s)
            - "background_complexity": List of MM-IPC variant strings
            - "activity_pattern": List of pattern names ("both_full" when the
              augmentation is off; absent from samples of other datasets)
    """
    out = {
        "mix": torch.stack([sample["mix"] for sample in batch]),
        "clean": torch.stack([sample["clean"] for sample in batch]),
        "background_complexity": [sample["background_complexity"] for sample in batch],
    }
    if all("activity_pattern" in sample for sample in batch):
        out["activity_pattern"] = [sample["activity_pattern"] for sample in batch]
    return out
