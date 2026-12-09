"""CPU tests for scripts/prepare_corpus.py on tiny fake generator outputs.

A fake run mimics what one MATLAB generator run writes: the seven layer folders
under ``<out>/<name>/<subset>/`` and a table ``corpus_<name>_<subset>_final.csv``
kept in a separate folder (the generator saves it into MATLAB's current folder).
"""

from pathlib import Path

import os

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from scripts import prepare_corpus as pc

SR = 8000
N_SAMPLES = 800  # 0.1 s: enough for the loader, fast to write


def make_run(base, name, n_rows, *, subset="train", indoor_every=0, prefix=None, sr=SR, seed=0):
    """Write a fake generator run; return (audio folder, csv path).

    ``indoor_every`` = k makes every k-th row indoor (0 = all outdoor, 1 = all indoor).
    File names are ``<prefix>_<row>`` so two runs collide only when asked to.
    """
    prefix = prefix or name
    rng = np.random.default_rng(seed)
    audio = base / "out" / name / subset
    for folder in pc.LAYER_FOLDERS:
        (audio / folder).mkdir(parents=True)
    rows = []
    for i in range(n_rows):
        indoor = indoor_every > 0 and i % indoor_every == 0
        row = {
            "subset": subset,
            "SSR": "1.5",
            "speaker1File": f"{prefix}_s1_{i}.wav",
            "speaker2File": f"{prefix}_s2_{i}.wav",
            "eventFile": f"{prefix}_ev_{i}.wav",
            "sceneFile": f"{prefix}_sc_{i}.wav",
            "reverbForSpeaker1": f"sp1_{prefix}_{i}.wav" if indoor else "",
            "reverbForSpeaker2": f"sp2_{prefix}_{i}.wav" if indoor else "",
            "reverbForEvent": f"ev_{prefix}_{i}.wav" if indoor else "",
            "mixFile": f"{prefix}_mix_{i}.wav",
            "sceneClass": "home",
            "eventClass": "dog",
        }
        layers = list(pc.ALWAYS_LAYERS) + (list(pc.INDOOR_LAYERS) if indoor else [])
        for folder, column in layers:
            sf.write(str(audio / folder / row[column]), (0.01 * rng.standard_normal(N_SAMPLES)).astype(np.float32), sr)
        rows.append(row)
    csv_dir = base / "matlab_cwd"
    csv_dir.mkdir(exist_ok=True)
    csv_path = csv_dir / f"corpus_{name}_{subset}_final.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return audio, csv_path


def run_args(*runs):
    args = []
    for audio, csv_path in runs:
        args += ["--run", str(audio), str(csv_path)]
    return args


def read_table(dest, subset="train"):
    return pd.read_csv(dest / subset / f"corpus_{dest.name}_{subset}_final.csv")


def test_single_run(tmp_path):
    run = make_run(tmp_path, "r1", 6, indoor_every=2)
    dest = tmp_path / "MyCorpus"
    assert pc.main(["--subset", "train", "--dest", str(dest)] + run_args(run)) == 0
    table = read_table(dest)
    assert len(table) == 6
    assert list(table["mixFile"]) == [f"r1_mix_{i}.wav" for i in range(6)]
    assert table["reverbForSpeaker1"].notna().sum() == 3
    for folder in pc.LAYER_FOLDERS:
        assert (dest / "train" / folder).is_dir()
    assert (dest / "train" / "sp1_reverb" / "sp1_r1_0.wav").is_file()
    # hard-linked by default: same inode as the source
    src = run[0] / "mix" / "r1_mix_0.wav"
    assert (dest / "train" / "mix" / "r1_mix_0.wav").stat().st_ino == src.stat().st_ino


def test_copy_option_makes_independent_files(tmp_path):
    run = make_run(tmp_path, "r1", 2)
    dest = tmp_path / "C"
    assert pc.main(["--subset", "train", "--dest", str(dest), "--copy"] + run_args(run)) == 0
    src = run[0] / "mix" / "r1_mix_0.wav"
    assert (dest / "train" / "mix" / "r1_mix_0.wav").stat().st_ino != src.stat().st_ino


def test_link_failure_falls_back_to_copy(tmp_path, monkeypatch, capsys):
    run = make_run(tmp_path, "r1", 2)

    def no_link(src, dst):
        raise OSError(18, "Invalid cross-device link")

    monkeypatch.setattr(pc.os, "link", no_link)
    dest = tmp_path / "C"
    assert pc.main(["--subset", "train", "--dest", str(dest)] + run_args(run)) == 0
    out = capsys.readouterr().out
    assert out.count("copying instead") == 1
    assert len(read_table(dest)) == 2
    assert (dest / "train" / "mix" / "r1_mix_1.wav").is_file()


def test_two_runs_are_interleaved_round_robin(tmp_path):
    indoor = make_run(tmp_path, "in", 4, indoor_every=1)
    outdoor = make_run(tmp_path, "out", 3, indoor_every=0)  # shorter: drops out early
    dest = tmp_path / "Merged"
    assert pc.main(["--subset", "train", "--dest", str(dest)] + run_args(indoor, outdoor)) == 0
    table = read_table(dest)
    assert list(table["mixFile"]) == [
        "in_mix_0.wav", "out_mix_0.wav", "in_mix_1.wav", "out_mix_1.wav",
        "in_mix_2.wav", "out_mix_2.wav", "in_mix_3.wav",
    ]
    # first N rows balanced: alternating indoor / outdoor
    assert list(table["reverbForSpeaker1"].notna()[:6]) == [True, False] * 3


def test_name_collision_between_runs_is_an_error(tmp_path, capsys):
    a = make_run(tmp_path, "a", 3, prefix="same")
    b_base = tmp_path / "other"
    b_base.mkdir()
    b = make_run(b_base, "b", 3, prefix="same")
    dest = tmp_path / "Merged"
    assert pc.main(["--subset", "train", "--dest", str(dest)] + run_args(a, b)) == 1
    err = capsys.readouterr().err
    assert "occur more than once" in err and "same_mix_0.wav" in err
    assert not (dest / "train").exists() or not any((dest / "train").iterdir())


def test_missing_audio_file_is_an_error(tmp_path, capsys):
    run = make_run(tmp_path, "r1", 3)
    (run[0] / "scene" / "r1_sc_1.wav").unlink()
    assert pc.main(["--subset", "train", "--dest", str(tmp_path / "C")] + run_args(run)) == 1
    assert "missing" in capsys.readouterr().err


def test_refuses_non_empty_destination_unless_force(tmp_path, capsys):
    run = make_run(tmp_path, "r1", 3)
    dest = tmp_path / "C"
    (dest / "train").mkdir(parents=True)
    (dest / "train" / "keep.txt").write_text("x")
    assert pc.main(["--subset", "train", "--dest", str(dest)] + run_args(run)) == 1
    assert "not empty" in capsys.readouterr().err
    assert list((dest / "train").iterdir()) == [dest / "train" / "keep.txt"]
    assert pc.main(["--subset", "train", "--dest", str(dest), "--force"] + run_args(run)) == 0
    assert len(read_table(dest)) == 3
    assert (dest / "train" / "keep.txt").exists()  # nothing else is deleted


def test_csv_next_to_audio_is_found_without_second_argument(tmp_path):
    audio, csv_path = make_run(tmp_path, "r1", 2)
    (audio / csv_path.name).write_bytes(csv_path.read_bytes())
    dest = tmp_path / "C"
    assert pc.main(["--subset", "train", "--dest", str(dest), "--run", str(audio)]) == 0
    assert len(read_table(dest)) == 2


def test_run_folder_may_be_the_corpus_folder(tmp_path):
    audio, csv_path = make_run(tmp_path, "r1", 2)
    dest = tmp_path / "C"
    args = ["--run", str(audio.parent), str(csv_path)]
    assert pc.main(["--subset", "train", "--dest", str(dest)] + args) == 0


def test_subset_mismatch_in_table_is_an_error(tmp_path, capsys):
    run = make_run(tmp_path, "r1", 2, subset="val")
    assert pc.main(["--subset", "train", "--dest", str(tmp_path / "C")] + run_args(run)) == 1
    assert "subset" in capsys.readouterr().err


def test_sampling_rate_mismatch_between_runs_is_an_error(tmp_path, capsys):
    a = make_run(tmp_path, "a", 2, sr=8000)
    base = tmp_path / "o"
    base.mkdir()
    b = make_run(base, "b", 2, sr=16000)
    assert pc.main(["--subset", "train", "--dest", str(tmp_path / "C")] + run_args(a, b)) == 1
    assert "sampling rate" in capsys.readouterr().err


def _subsample_inputs(tmp_path):
    # 40 indoor + 20 outdoor rows spread over two runs: 2/3 indoor
    a = make_run(tmp_path, "a", 40, indoor_every=1)
    base = tmp_path / "o"
    base.mkdir()
    b = make_run(base, "b", 20, indoor_every=0)
    return a, b


def test_subsample_is_stratified_and_deterministic(tmp_path, capsys):
    a, b = _subsample_inputs(tmp_path)
    tables = []
    for name in ("V1", "V2"):
        dest = tmp_path / name
        argv = ["--subset", "train", "--dest", str(dest), "--subsample", "30", "--seed", "7"]
        assert pc.main(argv + run_args(a, b)) == 0
        tables.append(read_table(dest))
    assert len(tables[0]) == 30
    assert tables[0]["reverbForSpeaker1"].notna().sum() == 20  # 2/3 of 30
    assert list(tables[0]["mixFile"]) == list(tables[1]["mixFile"])
    assert "20 indoor, 10 outdoor" in capsys.readouterr().out
    dest = tmp_path / "V3"
    assert pc.main(["--subset", "train", "--dest", str(dest), "--subsample", "30", "--seed", "8"] + run_args(a, b)) == 0
    assert list(read_table(dest)["mixFile"]) != list(tables[0]["mixFile"])
    # only the drawn rows' files are written
    assert len(list((dest / "train" / "mix").iterdir())) == 30


def test_subsample_rounding_and_bounds(tmp_path, capsys):
    a, b = _subsample_inputs(tmp_path)
    dest = tmp_path / "V"
    assert pc.main(["--subset", "train", "--dest", str(dest), "--subsample", "7"] + run_args(a, b)) == 0
    assert len(read_table(dest)) == 7  # 4.67 -> 5 indoor, 2 outdoor
    assert read_table(dest)["reverbForSpeaker1"].notna().sum() == 5
    assert pc.main(["--subset", "train", "--dest", str(tmp_path / "W"), "--subsample", "61"] + run_args(a, b)) == 1
    assert "not possible" in capsys.readouterr().err


def test_prepared_folder_opens_with_polsess_dataset(tmp_path):
    from datasets.polsess_dataset import PolSESSDataset

    indoor = make_run(tmp_path, "in", 4, indoor_every=1)
    base = tmp_path / "o"
    base.mkdir()
    outdoor = make_run(base, "out", 4, indoor_every=0)
    dest = tmp_path / "RealName"
    assert pc.main(["--subset", "train", "--dest", str(dest)] + run_args(indoor, outdoor)) == 0
    ds = PolSESSDataset(dest, subset="train", task="SB", sample_rate=SR)
    assert len(ds) == 8
    item = ds[0]
    assert item["mix"].shape[-1] == N_SAMPLES
    assert item["clean"].shape[0] == 2  # SB: two speakers
    # row 0 is run 1's (indoor), row 1 run 2's (outdoor): variants must match the rows
    assert item["background_complexity"] in PolSESSDataset.INDOOR_VARIANTS
    assert ds[1]["background_complexity"] in PolSESSDataset.OUTDOOR_VARIANTS
    # train_max_samples takes the first N rows, which stay balanced
    small = PolSESSDataset(dest, subset="train", task="SB", max_samples=4)
    assert small.metadata["reverbForSpeaker1"].notna().sum() == 2


# --------------------------------------------------------------------------- #
# Review fixes
# --------------------------------------------------------------------------- #


def snapshot(folder):
    """{relative path: (inode, bytes)} of every file under folder."""
    return {p.relative_to(folder): (p.stat().st_ino, p.read_bytes()) for p in sorted(folder.rglob("*")) if p.is_file()}


def test_force_over_existing_hard_links_leaves_sources_intact(tmp_path):
    run = make_run(tmp_path, "r1", 4, indoor_every=2)
    before = snapshot(run[0])
    csv_before = (run[1].stat().st_ino, run[1].read_bytes())
    dest = tmp_path / "C"
    argv = ["--subset", "train", "--dest", str(dest)] + run_args(run)
    assert pc.main(argv) == 0
    assert pc.main(argv + ["--force"]) == 0
    assert snapshot(run[0]) == before
    assert (run[1].stat().st_ino, run[1].read_bytes()) == csv_before
    assert (dest / "train" / "mix" / "r1_mix_0.wav").stat().st_ino == before[Path("mix/r1_mix_0.wav")][0]
    assert len(read_table(dest)) == 4


def test_force_with_dest_subset_symlinked_to_run_folder_is_refused(tmp_path, capsys):
    run = make_run(tmp_path, "r1", 3)
    before = snapshot(run[0])
    dest = tmp_path / "C"
    dest.mkdir()
    (dest / "train").symlink_to(run[0], target_is_directory=True)
    argv = ["--subset", "train", "--dest", str(dest), "--force"] + run_args(run)
    assert pc.main(argv) == 1
    assert "one of the run folders" in capsys.readouterr().err
    assert snapshot(run[0]) == before


def test_symlinked_layer_folder_in_the_destination_is_refused(tmp_path, capsys):
    """Was accepted with --force (files were written through the link into the
    generator's folder); now refused before anything is written, whatever the
    link points to."""
    run = make_run(tmp_path, "r1", 3)
    before = snapshot(run[0])
    dest = tmp_path / "C"
    (dest / "train").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (dest / "train" / "mix").symlink_to(run[0] / "mix", target_is_directory=True)
    (dest / "train" / "clean").symlink_to(elsewhere, target_is_directory=True)
    for extra in ([], ["--force"]):
        argv = ["--subset", "train", "--dest", str(dest), *extra] + run_args(run)
        assert pc.main(argv) == 1
        err = capsys.readouterr().err
        assert "symbolic link" in err and "mix" in err and "clean" in err
    assert snapshot(run[0]) == before
    assert list(elsewhere.iterdir()) == []
    assert not list((dest / "train").glob("corpus_*"))  # no table written


def test_symlink_to_nowhere_counts_as_a_symlinked_layer_folder(tmp_path, capsys):
    run = make_run(tmp_path, "r1", 2)
    dest = tmp_path / "C"
    (dest / "train").mkdir(parents=True)
    (dest / "train" / "scene").symlink_to(tmp_path / "missing_dir")
    assert pc.main(["--subset", "train", "--dest", str(dest)] + run_args(run)) == 1
    assert "symbolic link" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["../outside.wav", "sub/x.wav", "/abs/x.wav", "a\\b.wav", "..x.wav"])
def test_file_names_with_a_separator_or_dotdot_are_refused(tmp_path, capsys, bad):
    run = make_run(tmp_path, "r1", 3)
    table = pd.read_csv(run[1], dtype=str, keep_default_na=False)
    table.loc[1, "sceneFile"] = bad
    table.to_csv(run[1], index=False)
    dest = tmp_path / "C"
    assert pc.main(["--subset", "train", "--dest", str(dest)] + run_args(run)) == 1
    err = capsys.readouterr().err
    assert "sceneFile" in err and "not a plain file name" in err
    assert not dest.exists()


def test_dest_subset_that_is_a_regular_file_is_a_clear_error(tmp_path, capsys):
    run = make_run(tmp_path, "r1", 2)
    dest = tmp_path / "C"
    dest.mkdir()
    (dest / "train").write_text("not a folder")
    for extra in ([], ["--force"]):
        argv = ["--subset", "train", "--dest", str(dest), *extra] + run_args(run)
        assert pc.main(argv) == 1
        assert "is not a folder" in capsys.readouterr().err
    assert (dest / "train").read_text() == "not a folder"


@pytest.mark.parametrize("link", ["hard", "symlink"])
def test_csv_is_never_written_through_a_link_to_the_generator_table(tmp_path, link):
    run = make_run(tmp_path, "r1", 6, indoor_every=2)
    original = run[1].read_bytes()
    dest = tmp_path / "C"
    (dest / "train").mkdir(parents=True)
    csv_path = dest / "train" / "corpus_C_train_final.csv"
    if link == "hard":
        os.link(run[1], csv_path)
    else:
        csv_path.symlink_to(run[1])
    argv = ["--subset", "train", "--dest", str(dest), "--force", "--subsample", "3", "--seed", "1"] + run_args(run)
    assert pc.main(argv) == 0
    assert run[1].read_bytes() == original  # generator table untouched
    assert len(pd.read_csv(csv_path)) == 3
    assert not csv_path.is_symlink()
    assert not list((dest / "train").glob(".*.tmp"))


def test_missing_first_mix_file_is_a_clear_error(tmp_path, capsys):
    run = make_run(tmp_path, "r1", 3)
    (run[0] / "mix" / "r1_mix_0.wav").unlink()
    assert pc.main(["--subset", "train", "--dest", str(tmp_path / "C")] + run_args(run)) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and "r1_mix_0.wav" in err


def test_unpicked_missing_first_row_does_not_break_subsample(tmp_path):
    run = make_run(tmp_path, "r1", 10)
    (run[0] / "mix" / "r1_mix_0.wav").unlink()
    # find a seed whose draw avoids row 0 (the run still must succeed)
    for seed in range(50):
        dest = tmp_path / f"S{seed}"
        code = pc.main(["--subset", "train", "--dest", str(dest), "--subsample", "3", "--seed", str(seed)] + run_args(run))
        if code == 0:
            assert "r1_mix_0.wav" not in set(read_table(dest)["mixFile"])
            return
    pytest.fail("no seed avoided the missing row")


@pytest.mark.parametrize("n", [0, -3])
def test_subsample_below_one_has_its_own_message(tmp_path, capsys, n):
    run = make_run(tmp_path, "r1", 3)
    assert pc.main(["--subset", "train", "--dest", str(tmp_path / "C"), "--subsample", str(n)] + run_args(run)) == 1
    err = capsys.readouterr().err
    assert "at least 1" in err and "not possible" not in err


def test_same_run_folder_or_table_twice_is_rejected_up_front(tmp_path, capsys):
    run = make_run(tmp_path, "r1", 10, indoor_every=2)
    dest = tmp_path / "C"
    # same folder, same table, even through another spelling of the path
    twice = run_args(run) + ["--run", str(run[0].parent / ".." / run[0].parent.name / run[0].name), str(run[1])]
    assert pc.main(["--subset", "train", "--dest", str(dest), "--subsample", "2", "--seed", "3"] + twice) == 1
    assert "given twice" in capsys.readouterr().err
    assert not (dest / "train").exists()
    # same table only
    other_base = tmp_path / "o"
    other_base.mkdir()
    other = make_run(other_base, "r2", 4)
    mixed = run_args(run) + ["--run", str(other[0]), str(run[1])]
    assert pc.main(["--subset", "train", "--dest", str(tmp_path / "D")] + mixed) == 1
    assert "table is given twice" in capsys.readouterr().err


def test_values_are_preserved_as_text(tmp_path):
    run = make_run(tmp_path, "r1", 2, indoor_every=2)
    table = pd.read_csv(run[1], dtype=str, keep_default_na=False)
    table["SSR"] = ["1.50", "-0.10"]
    table["speech1OryginalPath"] = [r"C:\data\mls\mls_italian\dev\audio\642\529\642_529_000067.flac", "x\\y.flac"]
    table["sceneClass"] = ["łazienka", "café"]
    table["preDelay1"] = ["0.2446890000", ""]
    table.to_csv(run[1], index=False, encoding="utf-8")
    dest = tmp_path / "C"
    assert pc.main(["--subset", "train", "--dest", str(dest)] + run_args(run)) == 0
    out = pd.read_csv(dest / "train" / "corpus_C_train_final.csv", dtype=str, keep_default_na=False, encoding="utf-8")
    pd.testing.assert_frame_equal(out, table)
    assert out["reverbForSpeaker1"].tolist()[1] == ""  # outdoor row: empty, not "nan"
    assert ",nan" not in (dest / "train" / "corpus_C_train_final.csv").read_text(encoding="utf-8")


def test_non_ascii_file_names_are_linked(tmp_path):
    run = make_run(tmp_path, "r1", 1)
    table = pd.read_csv(run[1], dtype=str, keep_default_na=False)
    old = table.loc[0, "mixFile"]
    new = "mix_żółć_é.wav"
    (run[0] / "mix" / old).rename(run[0] / "mix" / new)
    table.loc[0, "mixFile"] = new
    table.to_csv(run[1], index=False, encoding="utf-8")
    dest = tmp_path / "C"
    assert pc.main(["--subset", "train", "--dest", str(dest)] + run_args(run)) == 0
    assert (dest / "train" / "mix" / new).is_file()
    assert read_table(dest).loc[0, "mixFile"] == new


def test_subsample_of_all_indoor_and_all_outdoor_input(tmp_path):
    for name, every, expect_in in (("in", 1, 5), ("out", 0, 0)):
        base = tmp_path / name
        base.mkdir()
        run = make_run(base, name, 12, indoor_every=every)
        dest = tmp_path / f"D_{name}"
        assert pc.main(["--subset", "train", "--dest", str(dest), "--subsample", "5", "--seed", "2"] + run_args(run)) == 0
        table = read_table(dest)
        assert len(table) == 5
        assert table["reverbForSpeaker1"].notna().sum() == expect_in


def test_subsample_equal_to_total_keeps_every_row_in_order(tmp_path):
    a, b = _subsample_inputs(tmp_path)
    full = tmp_path / "F"
    assert pc.main(["--subset", "train", "--dest", str(full)] + run_args(a, b)) == 0
    sub = tmp_path / "S"
    assert pc.main(["--subset", "train", "--dest", str(sub), "--subsample", "60", "--seed", "5"] + run_args(a, b)) == 0
    assert list(read_table(sub)["mixFile"]) == list(read_table(full)["mixFile"])


def test_summary_prints_resolved_dest_for_a_symlinked_dest(tmp_path, capsys):
    run = make_run(tmp_path, "r1", 2)
    real = tmp_path / "RealName"
    real.mkdir()
    (tmp_path / "alias").symlink_to(real, target_is_directory=True)
    assert pc.main(["--subset", "train", "--dest", str(tmp_path / "alias")] + run_args(run)) == 0
    out = capsys.readouterr().out
    assert (real / "train" / "corpus_RealName_train_final.csv").is_file()
    assert f"--data-root {real.resolve()}" in out


def test_a_blank_file_name_cell_names_its_row_and_column(tmp_path, capsys):
    """A row that stops short of the header leaves a file-name cell blank; the
    error names the row and column instead of failing later on a missing file."""
    run = make_run(tmp_path, "r1", 3)
    table = pd.read_csv(run[1], dtype=str, keep_default_na=False)
    # Put a file-name column last so a short row leaves it blank.
    order = [c for c in table.columns if c != "sceneFile"] + ["sceneFile"]
    lines = table[order].to_csv(index=False).splitlines()
    fields = lines[2].split(",")          # second data row
    lines[2] = ",".join(fields[:-1])
    run[1].write_text("\n".join(lines) + "\n")

    dest = tmp_path / "C"
    assert pc.main(["--subset", "train", "--dest", str(dest)] + run_args(run)) == 1
    err = capsys.readouterr().err
    assert "row 2" in err and "sceneFile" in err and "is blank" in err
    assert not dest.exists()


def test_a_cell_that_is_not_text_is_a_corpus_error_not_a_type_error(tmp_path):
    """A reader that fills a missing field with NaN (rather than "") must not
    end in `"/" in nan` -> TypeError."""
    text = pd.DataFrame({column: ["a.wav", "b.wav"] for column in pc.REQUIRED_COLUMNS})
    text.loc[1, "speaker2File"] = np.nan
    with pytest.raises(pc.CorpusError,
                       match=r"row 2 \(line 3\), column speaker2File holds no file name"):
        pc._check_file_names(text, tmp_path / "corpus.csv")


def test_a_symlinked_destination_subset_is_refused(tmp_path, capsys):
    run = make_run(tmp_path, "r1", 3)
    before = snapshot(run[0])
    dest = tmp_path / "C"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    dest.mkdir()
    (dest / "train").symlink_to(elsewhere, target_is_directory=True)

    for extra in ([], ["--force"]):
        argv = ["--subset", "train", "--dest", str(dest), *extra] + run_args(run)
        assert pc.main(argv) == 1
        err = capsys.readouterr().err
        assert "symbolic link" in err and "nothing was written" in err
    assert list(elsewhere.iterdir()) == []
    assert snapshot(run[0]) == before


def test_a_symlink_to_nowhere_as_the_destination_subset_is_refused(tmp_path, capsys):
    run = make_run(tmp_path, "r1", 2)
    dest = tmp_path / "C"
    dest.mkdir()
    (dest / "train").symlink_to(tmp_path / "missing_dir")
    assert pc.main(["--subset", "train", "--dest", str(dest)] + run_args(run)) == 1
    assert "symbolic link" in capsys.readouterr().err
