#!/usr/bin/env python
"""Turn the output of PolSESS-revised generator runs into a corpus folder that
``datasets/polsess_dataset.py`` trains on.

What one generator run produces
-------------------------------
One run of the MATLAB generator (github.com/traktorex/PolSESS-revised,
``generatePolSESSInit.m``) renders ONE subset (``train``, ``val`` or ``test``)
and, with ``sceneTypeFilter``, ONE kind of scene (``indoor``, ``outdoor`` or
``both``). It writes

* the audio under ``<outputDir>/<theNameofDB>/<subset>/``, in seven layer
  folders: ``mix/``, ``clean/`` (both speakers), ``scene/``, ``event/`` and,
  for indoor mixtures only, ``sp1_reverb/``, ``sp2_reverb/``, ``ev_reverb/``;
* one index table, ``corpus_<theNameofDB>_<subset>_final.csv``, with one row
  per mixture (34 columns: source files, offsets, levels, the generated file
  names, reverb parameters). It is NOT written next to the audio but into
  MATLAB's current folder, so the CSV of a run cannot be found from its audio
  folder: this script asks for both.

A second run with the same ``theNameofDB`` and ``subset`` overwrites the first
run's table, so give every run its own ``theNameofDB``. Several runs (for
example one indoor and one outdoor run per subset) are normal and are merged
here.

What the loader needs
---------------------
``PolSESSDataset(data_root, subset=...)`` reads
``<data_root>/<subset>/corpus_<name of data_root>_<subset>_final.csv`` and the
files that table names inside ``<data_root>/<subset>/<layer folder>/``. So the
audio and the table must sit in one folder, and the table's file name should
contain the base name of the corpus root folder (a renamed folder still loads
when its subset folder holds only one ``corpus_*_<subset>_final.csv``). A row
is indoor when its
``reverbForSpeaker1`` field is not empty (the rule the loader uses); the
loader's ``train_max_samples`` takes the first N rows of the table.

What this script does
---------------------
For one subset it reads the given runs, interleaves their rows round-robin
(run 1 row 1, run 2 row 1, ..., run 1 row 2, ...; a run that runs out drops
out) so that the first N rows stay balanced across runs, optionally draws a
stratified random subsample (the balance of the first rows is guaranteed only
without ``--subsample``: a subsample keeps the interleaved order but is a random
draw), links (or copies) the referenced files into
``<dest>/<subset>/``, writes the table under the loader's file name
(``corpus_<base name of dest>_<subset>_final.csv``; the loader also accepts
the only ``corpus_*_<subset>_final.csv`` in the folder, but the name matters
for ``scripts/audit_split_leakage.py`` and for a folder holding several
tables) and checks that every file the table names exists. Run it once per
subset.

Hard links cost no disk space but tie the copies to the originals; if
linking fails (for example across file systems) it falls back to copying and
says so. File names in a generator run are random; two runs that produce the
same name in one layer folder are reported as an error, nothing is
overwritten. Rows with empty ``mixFile`` or missing audio files are errors.
With ``--force`` a non-empty destination subset folder is reused: files with
the same names are replaced, files that already are the source file (hard
links from an earlier run) are left alone, and nothing else in it is deleted.
A destination subset folder, or one of its layer folders, that is a symbolic
link is refused: files would be written through it into whatever it points to.
The destination folder is resolved before use (symlinks, ``.``) and its
resolved base name goes into the table's file name; the summary prints the
resolved path to pass as ``--data-root``.

Examples
--------
Merged training set from an indoor and an outdoor run::

    python scripts/prepare_corpus.py --subset train --dest ~/datasets/MyPolSESS \\
        --run /renders/indoor/MyPolSESS_in/train /matlab_cwd/corpus_MyPolSESS_in_train_final.csv \\
        --run /renders/outdoor/MyPolSESS_out/train /matlab_cwd/corpus_MyPolSESS_out_train_final.csv

Smaller validation set drawn from larger renders, indoor and outdoor in the
proportion of the input::

    python scripts/prepare_corpus.py --subset val --dest ~/datasets/MyPolSESS \\
        --run <val indoor run dir> <its csv> --run <val outdoor run dir> <its csv> \\
        --subsample 1000 --seed 42

Then train with ``--data-root ~/datasets/MyPolSESS`` (or POLSESS_DATA_ROOT).
"""

import argparse
import math
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import soundfile as sf

SUBSETS = ("train", "val", "test")

# Columns the loader reads (datasets/polsess_dataset.py).
REQUIRED_COLUMNS = (
    "mixFile",
    "speaker1File",
    "speaker2File",
    "sceneFile",
    "eventFile",
    "reverbForSpeaker1",
    "reverbForSpeaker2",
    "reverbForEvent",
)

# (layer folder, CSV column holding the file name). The first group exists for
# every row, the second only for indoor rows (the loader's _build_paths).
ALWAYS_LAYERS = (
    ("mix", "mixFile"),
    ("clean", "speaker1File"),
    ("clean", "speaker2File"),
    ("scene", "sceneFile"),
    ("event", "eventFile"),
)
# The columns every row needs a file name in; the reverb columns are empty for
# outdoor rows, so a blank there is the normal case.
ALWAYS_FILE_COLUMNS = tuple(column for _, column in ALWAYS_LAYERS)

INDOOR_LAYERS = (
    ("sp1_reverb", "reverbForSpeaker1"),
    ("sp2_reverb", "reverbForSpeaker2"),
    ("ev_reverb", "reverbForEvent"),
)
LAYER_FOLDERS = ("mix", "clean", "scene", "event", "sp1_reverb", "sp2_reverb", "ev_reverb")


class CorpusError(Exception):
    """A problem with the input or destination, reported without a traceback."""


@dataclass
class Run:
    """One generator run: its subset folder, its table and which rows are indoor."""

    label: str
    folder: Path
    csv: Path
    rows: pd.DataFrame  # every field as text, exactly as in the CSV
    indoor: np.ndarray  # bool per row, the loader's rule


# --------------------------------------------------------------------------- #
# Reading the runs
# --------------------------------------------------------------------------- #


def _resolve_run_folder(folder: Path, subset: str) -> Path:
    """Accept the subset folder itself or the corpus folder that contains it."""
    if not folder.is_dir():
        raise CorpusError(f"run folder does not exist: {folder}")
    if (folder / "mix").is_dir():
        return folder
    if (folder / subset / "mix").is_dir():
        return folder / subset
    raise CorpusError(
        f"{folder} has no 'mix' folder (nor '{subset}/mix'); give the folder the generator "
        f"wrote the audio to: <outputDir>/<theNameofDB>/{subset}"
    )


def _find_csv(folder: Path) -> Path:
    found = sorted(folder.glob("corpus_*_final.csv"))
    if len(found) != 1:
        raise CorpusError(
            f"cannot tell which table belongs to {folder}: found {len(found)} files "
            f"'corpus_*_final.csv' inside it. The generator writes the table into MATLAB's "
            f"current folder, so pass its path after the run folder: --run <folder> <csv>"
        )
    return found[0]


def _check_file_names(text: pd.DataFrame, csv_path: Path) -> None:
    """Refuse table entries that are not plain file names: a name with a path
    separator or '..' would make the script read, link or replace files outside
    the layer folders.

    A blank name in a column every row needs (``ALWAYS_FILE_COLUMNS``) is
    refused with its row and column, and so is a value that is not text at all
    (NaN, which a reader can leave where a row stops short of the header):
    either would otherwise fail later, as a missing file or a raw TypeError.
    """
    for column in REQUIRED_COLUMNS:
        for row, name in enumerate(text[column], start=1):
            if pd.isna(name) or not isinstance(name, str):
                raise CorpusError(
                    f"{csv_path}: row {row} (line {row + 1}), column {column} holds no "
                    f"file name ({name!r}); a cell that is not text cannot be placed. "
                    f"Nothing was written"
                )
            if name.strip() == "" and column in ALWAYS_FILE_COLUMNS:
                raise CorpusError(
                    f"{csv_path}: row {row} (line {row + 1}), column {column} is blank; "
                    f"every row needs a file name there (an unfinished generator run?). "
                    f"Nothing was written"
                )
            if "/" in name or "\\" in name or ".." in name:
                raise CorpusError(
                    f"{csv_path}: column {column} holds {name!r}, which is not a plain file "
                    f"name (it contains a path separator or '..'); nothing was written"
                )


def read_run(index: int, spec: Sequence[str], subset: str) -> Run:
    """Load one ``--run <folder> [<csv>]`` argument and validate the table."""
    if len(spec) not in (1, 2):
        raise CorpusError("--run takes a folder and, normally, the path of its table: --run <folder> <csv>")
    folder = _resolve_run_folder(Path(spec[0]).expanduser(), subset)
    csv_path = Path(spec[1]).expanduser() if len(spec) == 2 else _find_csv(folder)
    if not csv_path.is_file():
        raise CorpusError(f"table does not exist: {csv_path}")

    text = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    parsed = pd.read_csv(csv_path)  # as the loader parses it, for the indoor rule
    missing = [c for c in REQUIRED_COLUMNS if c not in text.columns]
    if missing:
        raise CorpusError(f"{csv_path} lacks the column(s) {missing}: not a PolSESS generator table?")
    if len(text) == 0:
        raise CorpusError(f"{csv_path} has no rows")
    _check_file_names(text, csv_path)
    if "subset" in text.columns:
        wrong = sorted(set(text["subset"]) - {subset})
        if wrong:
            raise CorpusError(f"{csv_path} holds rows of subset {wrong}, but --subset is '{subset}'")

    indoor = parsed["reverbForSpeaker1"].notna().to_numpy()
    for column in ("reverbForSpeaker2", "reverbForEvent"):
        if (parsed[column].notna().to_numpy() != indoor).any():
            raise CorpusError(
                f"{csv_path}: some rows have reverbForSpeaker1 filled but {column} empty "
                f"(or the reverse); an indoor row needs all three reverb files"
            )
    return Run(label=f"run {index + 1}", folder=folder, csv=csv_path, rows=text, indoor=indoor)


# --------------------------------------------------------------------------- #
# Merging and subsampling
# --------------------------------------------------------------------------- #


def interleave(runs: Sequence[Run]) -> List[Tuple[int, int]]:
    """Round-robin order as (run index, row index) pairs; exhausted runs drop out."""
    order = []
    for row in range(max(len(r.rows) for r in runs)):
        for k, run in enumerate(runs):
            if row < len(run.rows):
                order.append((k, row))
    return order


def stratified_subsample(
    order: Sequence[Tuple[int, int]], indoor: Sequence[bool], n: int, seed: int
) -> List[Tuple[int, int]]:
    """Pick ``n`` entries of ``order`` with a seeded RNG, indoor and outdoor in the
    proportion they have in ``order``; the picked entries keep their relative order."""
    total = len(order)
    if n < 1:
        raise CorpusError(f"--subsample must be at least 1, got {n}")
    if n > total:
        raise CorpusError(f"--subsample {n} is not possible: the runs hold {total} rows")
    indoor_pos = [i for i, flag in enumerate(indoor) if flag]
    outdoor_pos = [i for i, flag in enumerate(indoor) if not flag]
    k_in = math.floor(n * len(indoor_pos) / total + 0.5)
    k_in = min(k_in, len(indoor_pos))
    k_out = n - k_in
    if k_out > len(outdoor_pos):
        k_out = len(outdoor_pos)
        k_in = n - k_out
    rng = np.random.default_rng(seed)
    picked = []
    for pool, k in ((indoor_pos, k_in), (outdoor_pos, k_out)):
        if k:
            picked.extend(rng.choice(pool, size=k, replace=False).tolist())
    return [order[i] for i in sorted(picked)]


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #


def plan_files(runs: Sequence[Run], picked: Sequence[Tuple[int, int]]) -> Dict[Tuple[str, str], Path]:
    """Map (layer folder, file name) -> source path for the picked rows.

    Raises when two different source files want the same destination, and when a
    source file is missing.
    """
    plan: Dict[Tuple[str, str], Path] = {}
    owner: Dict[Tuple[str, str], str] = {}
    collisions, missing = [], []
    for k, row in picked:
        run = runs[k]
        record = run.rows.iloc[row]
        layers = ALWAYS_LAYERS + (INDOOR_LAYERS if run.indoor[row] else ())
        for folder, column in layers:
            name = record[column]
            key = (folder, name)
            source = run.folder / folder / name
            if key in plan:
                collisions.append(f"{folder}/{name} (in {owner[key]} and in {run.label})")
                continue
            plan[key] = source
            owner[key] = run.label
            if not source.is_file():
                missing.append(str(source))
    if collisions:
        raise CorpusError(
            f"{len(collisions)} file name(s) occur more than once, nothing was written. "
            f"First: {'; '.join(collisions[:5])}. Names are random, so this means the runs "
            f"overlap (the same run given twice, or two runs sharing an output folder)."
        )
    if missing:
        raise CorpusError(
            f"{len(missing)} audio file(s) named in the table are missing, nothing was written. "
            f"First: {'; '.join(missing[:5])}"
        )
    return plan


def place_files(plan: Dict[Tuple[str, str], Path], target: Path, copy: bool) -> Tuple[int, int, int]:
    """Hard-link (or copy) every planned file; return (linked, copied, already in place).

    A destination that already IS the source file (a hard link from an earlier run)
    is left alone: removing it would remove the generator's own file.
    """
    linked = copied = kept = 0
    use_copy = copy
    for folder in LAYER_FOLDERS:
        (target / folder).mkdir(parents=True, exist_ok=True)
    for (folder, name), source in plan.items():
        destination = target / folder / name
        if destination.exists() and os.path.samefile(source, destination):
            kept += 1
            continue
        if destination.exists() or destination.is_symlink():
            destination.unlink()  # only reachable with --force
        if not use_copy:
            try:
                os.link(source, destination)
                linked += 1
                continue
            except OSError as error:
                print(f"hard links are not possible here ({error.strerror or error}); copying instead")
                use_copy = True
        shutil.copy2(source, destination)
        copied += 1
    return linked, copied, kept


def verify(target: Path, csv_path: Path, expected_rows: int) -> int:
    """Re-read the written table like the loader does; raise unless every file exists."""
    table = pd.read_csv(csv_path)
    if len(table) != expected_rows:
        raise CorpusError(f"verification: {csv_path} has {len(table)} rows, expected {expected_rows}")
    missing = []
    for _, record in table.iterrows():
        layers = ALWAYS_LAYERS + (INDOOR_LAYERS if pd.notna(record["reverbForSpeaker1"]) else ())
        for folder, column in layers:
            path = target / folder / record[column]
            if not path.is_file():
                missing.append(str(path))
    if missing:
        raise CorpusError(f"verification failed: {len(missing)} referenced file(s) missing, e.g. {missing[:3]}")
    return len(table)


def prepare(
    runs_spec: Sequence[Sequence[str]],
    dest: Path,
    subset: str,
    subsample: Optional[int] = None,
    seed: int = 0,
    copy: bool = False,
    force: bool = False,
) -> Dict[str, object]:
    """Do the whole job; return the numbers that ``main`` prints."""
    if subset not in SUBSETS:
        raise CorpusError(f"--subset must be one of {SUBSETS}, got '{subset}'")
    if not runs_spec:
        raise CorpusError("give at least one --run")
    if subsample is not None and subsample < 1:
        raise CorpusError(f"--subsample must be at least 1, got {subsample}")
    runs = [read_run(i, spec, subset) for i, spec in enumerate(runs_spec)]
    for what, key in (("run folder", lambda r: r.folder.resolve()), ("table", lambda r: r.csv.resolve())):
        seen: Dict[Path, str] = {}
        for run in runs:
            if key(run) in seen:
                raise CorpusError(f"the same {what} is given twice ({seen[key(run)]} and {run.label}): {key(run)}")
            seen[key(run)] = run.label

    dest = dest.expanduser().resolve()
    target = dest / subset
    if any(run.folder.resolve() == target.resolve() for run in runs):
        raise CorpusError(f"the destination {target} is one of the run folders")
    if target.is_symlink():
        raise CorpusError(
            f"{target} is a symbolic link, whatever it points to; files would be written "
            f"through it. Replace it by a real folder or choose another --dest; nothing was written"
        )
    if dest.exists() and not dest.is_dir():
        raise CorpusError(f"the destination {dest} exists and is not a folder")
    if target.exists() and not target.is_dir():
        raise CorpusError(f"{target} exists and is not a folder; choose another --dest or remove it")
    linked_layers = [folder for folder in LAYER_FOLDERS if (target / folder).is_symlink()]
    if linked_layers:
        raise CorpusError(
            f"in {target} the layer folder(s) {linked_layers} are symbolic links, whatever they "
            f"point to; files would be written through them. Replace them by real folders or "
            f"choose another --dest; nothing was written"
        )
    if target.exists() and any(target.iterdir()) and not force:
        raise CorpusError(f"{target} is not empty; choose another --dest or pass --force to reuse it")

    order = interleave(runs)
    indoor = [bool(runs[k].indoor[row]) for k, row in order]
    picked = order if subsample is None else stratified_subsample(order, indoor, subsample, seed)

    plan = plan_files(runs, picked)

    # The rate is read from the first row of each run that will be written (its files are
    # known to exist after plan_files).
    rates = {}
    for k, row in picked:
        if runs[k].label not in rates:
            mix_path = runs[k].folder / "mix" / runs[k].rows["mixFile"].iloc[row]
            try:
                rates[runs[k].label] = sf.info(str(mix_path)).samplerate
            except (RuntimeError, OSError) as error:
                raise CorpusError(f"cannot read the sampling rate from {mix_path}: {error}")
    if len(set(rates.values())) != 1:
        raise CorpusError(f"the runs differ in sampling rate ({rates}); render them at one rate")
    sample_rate = next(iter(rates.values()))

    rows = [runs[k].rows.iloc[row] for k, row in picked]
    table = pd.DataFrame(rows).reset_index(drop=True)
    target.mkdir(parents=True, exist_ok=True)
    linked, copied, kept = place_files(plan, target, copy)
    csv_path = target / f"corpus_{dest.name}_{subset}_final.csv"
    # Never open an existing path for writing: with --force it may be a link to a
    # generator table. Write a new file and rename it over the old entry.
    tmp_path = csv_path.with_name(f".{csv_path.name}.tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        table.to_csv(tmp_path, index=False)
        os.replace(tmp_path, csv_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    written = verify(target, csv_path, len(picked))

    n_indoor = sum(bool(runs[k].indoor[row]) for k, row in picked)
    return {
        "dest": dest,
        "csv": csv_path,
        "rows_per_run": {run.label: len(run.rows) for run in runs},
        "picked_per_run": {run.label: sum(1 for k, _ in picked if runs[k] is run) for run in runs},
        "written": written,
        "indoor": n_indoor,
        "outdoor": written - n_indoor,
        "sample_rate": sample_rate,
        "linked": linked,
        "copied": copied,
        "kept": kept,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prepare_corpus.py",
        description=(
            "Merge the output of one or more PolSESS-revised generator runs of ONE subset into "
            "<dest>/<subset>/ in the layout datasets/polsess_dataset.py reads. Run it once per "
            "subset (train, val, test). See the module docstring for the details."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "example (merged two-run training set):\n"
            "  python scripts/prepare_corpus.py --subset train --dest ~/datasets/MyPolSESS \\\n"
            "      --run <indoor audio folder> <indoor csv> --run <outdoor audio folder> <outdoor csv>\n"
            "example (validation set of N rows from larger renders):\n"
            "  python scripts/prepare_corpus.py --subset val --dest ~/datasets/MyPolSESS \\\n"
            "      --run <audio folder> <csv> [--run ...] --subsample N --seed 42\n"
            "Then train with --data-root <dest>."
        ),
    )
    parser.add_argument("--subset", required=True, choices=SUBSETS, help="the subset the given runs rendered")
    parser.add_argument(
        "--dest",
        required=True,
        type=Path,
        help=(
            "corpus root to write to; <dest>/<subset>/ is created. The table is named after this "
            "folder's base name (corpus_<base name>_<subset>_final.csv), as the loader expects. "
            "The folder is resolved first (symlinks, '.'), and its resolved name is the one used"
        ),
    )
    parser.add_argument(
        "--run",
        action="append",
        nargs="+",
        metavar=("AUDIO_FOLDER", "CSV"),
        default=[],
        help=(
            "one generator run: its audio folder (<outputDir>/<theNameofDB>/<subset>) and its table "
            "(corpus_<theNameofDB>_<subset>_final.csv, written by MATLAB into its current folder). "
            "The table may be omitted if exactly one corpus_*_final.csv lies inside the audio folder. "
            "Repeat --run to merge runs; their rows are interleaved round-robin in the order given"
        ),
    )
    parser.add_argument(
        "--subsample",
        type=int,
        metavar="N",
        help=(
            "write only N rows, drawn at random with --seed, indoor and outdoor in the proportion of the "
            "input; the rows keep their interleaved order, but the balance of the first rows across runs "
            "is guaranteed only without --subsample"
        ),
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the --subsample draw (default: 0)")
    parser.add_argument("--copy", action="store_true", help="copy files instead of hard-linking them")
    parser.add_argument(
        "--force",
        action="store_true",
        help="write into a non-empty <dest>/<subset>/: same-named files are replaced, nothing else is deleted",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = prepare(
            args.run, args.dest, args.subset, subsample=args.subsample, seed=args.seed,
            copy=args.copy, force=args.force,
        )
    except CorpusError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("rows in each run:  " + ", ".join(f"{k}: {v}" for k, v in result["rows_per_run"].items()))
    if args.subsample is not None:
        print("rows taken:        " + ", ".join(f"{k}: {v}" for k, v in result["picked_per_run"].items())
              + f"  (--subsample {args.subsample}, seed {args.seed})")
    print(f"rows written:      {result['written']} ({result['indoor']} indoor, {result['outdoor']} outdoor)")
    print(f"sampling rate:     {result['sample_rate']} Hz (from a mix file; train with a config made for this rate)")
    kept = f", {result['kept']} already in place" if result["kept"] else ""
    print(f"files:             {result['linked']} linked, {result['copied']} copied{kept}")
    print(f"table:             {result['csv']}")
    print(f"verified:          every file named in the table exists; use --data-root {result['dest']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
