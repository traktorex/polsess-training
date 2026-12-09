"""evaluate.py end to end on a synthetic corpus: ``--bundle`` against ``--checkpoint``,
and the checkpoint metadata it prints.

A tiny model is saved as a training checkpoint, exported with
scripts/export_separator.py, and both files are scored through ``evaluate.main()``
on the synthetic PolSESS test split (CPU, DataLoader workers forced to 0). The
bundle must give the checkpoint's per-item scores exactly.
"""

import argparse
import csv
import io
import logging
import os
import sys

import pytest
import torch

pytest.importorskip("safetensors")

import evaluate  # noqa: E402
from models import get_model  # noqa: E402
from scripts.export_separator import export  # noqa: E402
from tests import synthetic_polsess  # noqa: E402

TINY = {
    "convtasnet": {"N": 64, "B": 64, "H": 128, "P": 3, "X": 4, "R": 2, "C": 2},
    "tf_mossformer": dict(C=2, D=16, num_blocks=1, ffn_hidden_dim=32, n_heads=2,
                          num_groups=2, window_t=5, window_f=3, n_fft=64, hop_length=32),
}


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    # The CSV name is built from the folder name, so it must be the corpus name.
    root = tmp_path_factory.mktemp("corpus") / synthetic_polsess.CORPUS
    synthetic_polsess.build_corpus(root, subsets=("test",))
    return root


def save_checkpoint(folder, model_type, **extra):
    torch.manual_seed(0)
    model = get_model(model_type)(**TINY[model_type])
    path = folder / model_type / "SB" / f"tiny_{model_type}" / f"{model_type}_SB_best.pt"
    path.parent.mkdir(parents=True)
    config = {
        "model": {"model_type": model_type, model_type: dict(TINY[model_type])},
        "data": {"task": "SB", "sample_rate": synthetic_polsess.SR, "dataset_type": "polsess"},
        "training": {"per_variant_validation": True},
    }
    torch.save({"model_state_dict": model.state_dict(), "config": config,
                "epoch": 3, "val_sisdr": 5.0, **extra}, path)
    return path


def save_configured_checkpoint(folder, task, model_type="convtasnet", **extra):
    """Save a checkpoint built the way train.py builds one: ``Config`` turns the
    task into the model's output count, the model is constructed from that
    config, and the config is embedded exactly as the Trainer embeds it."""
    from config import Config
    from models.factory import create_model_from_config
    from utils.common import dataclass_to_dict

    torch.manual_seed(0)
    config_obj = Config()
    config_obj.model.model_type = model_type
    for name, value in TINY[model_type].items():
        setattr(getattr(config_obj.model, model_type), name, value)
    config_obj.data.task = task
    config_obj.__post_init__()          # forces the task's output count
    model = create_model_from_config(config_obj.model)
    path = (folder / model_type / task / f"tiny_{model_type}"
            / f"{model_type}_{task}_best.pt")
    path.parent.mkdir(parents=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {"model": dataclass_to_dict(config_obj.model),
                   "data": dataclass_to_dict(config_obj.data),
                   "training": dataclass_to_dict(config_obj.training)},
        "epoch": 3, "val_sisdr": 5.0, "val_metric": "si_sdr",
        **extra,
    }, path)
    return path


@pytest.fixture
def run_evaluate(monkeypatch, caplog):
    """Call evaluate.main() with ``args``; return the results dict it summarises."""
    from speechbrain.lobes.models import conv_tasnet
    # main() sets SpeechBrain's ConvTasNet EPS; restore it for the other tests.
    monkeypatch.setattr(conv_tasnet, "EPS", conv_tasnet.EPS)

    real_loader = evaluate.DataLoader

    def loader(*args, **kwargs):
        kwargs["num_workers"] = 0
        return real_loader(*args, **kwargs)

    monkeypatch.setattr(evaluate, "DataLoader", loader)
    caplog.set_level(logging.INFO, logger="polsess")

    def run(*args):
        captured = {}
        monkeypatch.setattr(evaluate, "print_summary", lambda results: captured.update(results))
        monkeypatch.setattr(sys, "argv", ["evaluate.py", *map(str, args)])
        evaluate.main()
        return captured

    return run


@pytest.mark.parametrize("model_type", sorted(TINY))
def test_bundle_scores_equal_checkpoint_scores(tmp_path, corpus, run_evaluate, model_type):
    checkpoint = save_checkpoint(tmp_path, model_type)
    bundle = tmp_path / "bundle"
    export(checkpoint, bundle, device="cpu")

    common = ["--data-root", corpus, "--device", "cpu", "--max-samples", 2]
    from_checkpoint = run_evaluate("--checkpoint", checkpoint, *common)
    from_bundle = run_evaluate("--bundle", bundle, *common)

    assert sorted(from_checkpoint) == ["C", "E", "ER", "R", "S", "SE", "SER", "SR"]
    for variant, expected in from_checkpoint.items():
        got = from_bundle[variant]
        assert got["per_sample"] == expected["per_sample"], variant
        assert len(got["per_sample"]) == 2
        for key in ("si_sdr", "si_sdri", "pesq", "stoi", "pesqi", "stoii", "num_samples"):
            assert got.get(key) == expected.get(key), (variant, key)


def test_unvalidated_checkpoint_is_scored(tmp_path, corpus, run_evaluate, caplog):
    """A *_last.pt (val_sisdr None) is scored; the missing score is said, not formatted."""
    checkpoint = save_checkpoint(tmp_path, "convtasnet", validated=False)
    data = torch.load(checkpoint, weights_only=False)
    data["val_sisdr"] = None
    torch.save(data, checkpoint)

    results = run_evaluate("--checkpoint", checkpoint, "--data-root", corpus, "--device", "cpu",
                           "--variant", "C", "--max-samples", 1, "--no-pesq", "--no-stoi")

    assert list(results) == ["C"]
    assert "Validation score: none (saved before its epoch was validated)" in caplog.text


def test_validation_score_is_labelled_with_its_metric(tmp_path, corpus, run_evaluate, caplog):
    """A per-variant run stores an SI-SDRi; the log names it instead of 'SI-SDR'."""
    checkpoint = save_checkpoint(tmp_path, "convtasnet")
    run_evaluate("--checkpoint", checkpoint, "--data-root", corpus, "--device", "cpu",
                 "--variant", "C", "--max-samples", 1, "--no-pesq", "--no-stoi")
    assert "Validation score: 5.00 dB (si_sdri_mean_over_variants)" in caplog.text
    assert "Validation SI-SDR" not in caplog.text


def test_checkpoint_and_bundle_are_exclusive(tmp_path, run_evaluate):
    with pytest.raises(SystemExit):
        run_evaluate("--checkpoint", tmp_path / "x.pt", "--bundle", tmp_path)


BUNDLE_INFO = {"task": "SB", "n_src": 2}


class TestBundleTask:
    def test_bundle_task_applies(self):
        assert evaluate.bundle_task(BUNDLE_INFO) == "SB"
        assert evaluate.bundle_task(BUNDLE_INFO, "SB") == "SB"

    def test_missing_task_needs_cli_task(self):
        info = {**BUNDLE_INFO, "task": None}
        with pytest.raises(ValueError, match="records no task; pass --task"):
            evaluate.bundle_task(info)
        assert evaluate.bundle_task(info, "SB") == "SB"
        # One output is ES or EB; the task decides which, and EB fits it.
        assert evaluate.bundle_task({**info, "n_src": 1}, "EB") == "EB"

    def test_contradicting_cli_task(self):
        with pytest.raises(ValueError, match="contradicts the bundle's task SB"):
            evaluate.bundle_task(BUNDLE_INFO, "EB")

    def test_task_must_fit_the_output_count(self):
        with pytest.raises(ValueError, match="needs 1 output"):
            evaluate.bundle_task({"task": None, "n_src": 2}, "ES")

    def test_a_one_output_eb_bundle_is_accepted(self):
        """EB enhances both speakers against one target: Config builds it with a
        single output, so its bundle is a one-output bundle."""
        assert evaluate.bundle_task({"task": "EB", "n_src": 1}) == "EB"

    def test_eb_cannot_have_two_outputs(self):
        with pytest.raises(ValueError, match="needs 1 output"):
            evaluate.bundle_task({"task": "EB", "n_src": 2})


@pytest.mark.parametrize("task", ["ES", "EB"])
def test_a_one_output_bundle_scores_on_polsess_like_its_checkpoint(
        tmp_path, corpus, run_evaluate, task):
    """A one-output bundle (n_src 1) is scored on PolSESS exactly like the
    checkpoint it came from — the scores are per item, metric for metric."""
    checkpoint = save_configured_checkpoint(tmp_path, task)
    bundle = tmp_path / "bundle"
    export(checkpoint, bundle, device="cpu")
    common = ["--data-root", corpus, "--device", "cpu", "--max-samples", 2,
              "--no-pesq", "--no-stoi"]

    from_checkpoint = run_evaluate("--checkpoint", checkpoint, *common)
    from_bundle = run_evaluate("--bundle", bundle, *common)

    assert sorted(from_checkpoint) == ["C", "E", "ER", "R", "S", "SE", "SER", "SR"]
    for variant, expected in from_checkpoint.items():
        got = from_bundle[variant]
        assert got["per_sample"] == expected["per_sample"], variant
        for key in ("si_sdr", "si_sdri", "num_samples"):
            assert got.get(key) == expected.get(key), (variant, key)


# --- --dataset librimix is 2-speaker separation ----------------------------------

@pytest.mark.parametrize("task", ["ES", "EB"])
def test_librimix_refuses_a_one_output_model(tmp_path, run_evaluate, task):
    """ES and EB models have one output (Config forces it) and would crash later
    inside PIT: a clear error up front, for a checkpoint and for its bundle."""
    checkpoint = save_configured_checkpoint(tmp_path, task)
    bundle = tmp_path / "bundle"
    export(checkpoint, bundle, device="cpu")
    common = ["--dataset", "librimix", "--librimix-root", tmp_path, "--device", "cpu"]

    for source in (["--checkpoint", checkpoint], ["--bundle", bundle]):
        with pytest.raises(ValueError, match="librimix.*1 output"):
            run_evaluate(*source, *common)


def test_librimix_scores_the_sb_model_of_the_same_config(tmp_path, run_evaluate, caplog):
    """The control for the refusals above: the same Config path with task SB has
    two outputs and is scored, with no task warning."""
    from tests.test_libri2mix import _make_libri2mix_root

    root, _ = _make_libri2mix_root(tmp_path / "libri", sample_rate=synthetic_polsess.SR,
                                   mix_type="mix_clean", n_samples=1)
    checkpoint = save_configured_checkpoint(tmp_path, "SB")
    bundle = tmp_path / "bundle"
    export(checkpoint, bundle, device="cpu")
    common = ["--dataset", "librimix", "--librimix-root", root, "--mix-type", "mix_clean",
              "--device", "cpu", "--max-samples", 1, "--no-pesq", "--no-stoi"]

    for source in (["--checkpoint", checkpoint], ["--bundle", bundle]):
        caplog.clear()
        assert list(run_evaluate(*source, *common)) == ["Libri2Mix-Clean"]
        assert not [r for r in caplog.records if r.levelname == "WARNING"]


# --- --per-sample-output ---------------------------------------------------------

def rows_as_written(rows):
    """The exact text a per-sample file holds for ``rows``."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=evaluate.PER_SAMPLE_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


@pytest.fixture
def captured_variant_results(monkeypatch):
    """The dict evaluate_by_variant returns: the scores main() summarises."""
    captured = {}
    real = evaluate.evaluate_by_variant

    def wrapper(*args, **kwargs):
        captured["results"] = real(*args, **kwargs)
        return captured["results"]

    monkeypatch.setattr(evaluate, "evaluate_by_variant", wrapper)
    return captured


@pytest.mark.parametrize("model_type", sorted(TINY))
@pytest.mark.parametrize("kind", ["checkpoint", "bundle"])
def test_per_sample_output_holds_every_scored_item(
        tmp_path, corpus, run_evaluate, captured_variant_results, model_type, kind):
    """--per-sample-output writes exactly per_sample_rows() of the scored dict,
    for a checkpoint and for its bundle, with the run name and source label."""
    checkpoint = save_checkpoint(tmp_path, model_type)
    entry = checkpoint
    if kind == "bundle":
        entry = tmp_path / "bundle"
        export(checkpoint, entry, device="cpu")

    out = tmp_path / "per_sample.csv"
    run_evaluate(f"--{kind}", entry, "--data-root", corpus, "--device", "cpu",
                 "--max-samples", 2, "--no-pesq", "--no-stoi",
                 "--per-sample-output", out)

    expected_run = entry.resolve().parent.name if kind == "checkpoint" else entry.name
    expected_source = f"{entry.resolve().parent.name}/{entry.resolve().name}"
    expected = evaluate.per_sample_rows(
        captured_variant_results["results"], expected_run, expected_source)
    assert len(expected) == 8 * 2          # eight variants, two samples each
    assert out.read_bytes() == rows_as_written(expected).encode()


def test_per_sample_output_overwrites_an_existing_file(tmp_path, corpus, run_evaluate):
    """The file is opened for writing: an old file's header and rows are gone,
    and a second run replaces the first run's rows instead of appending."""
    checkpoint = save_checkpoint(tmp_path, "convtasnet")
    out = tmp_path / "per_sample.csv"
    out.write_text("run,source,old_columns\njunk,junk,1\njunk,junk,2\n")

    common = ["--checkpoint", checkpoint, "--data-root", corpus, "--device", "cpu",
              "--variant", "C", "--no-pesq", "--no-stoi", "--per-sample-output", out]
    header = ",".join(evaluate.PER_SAMPLE_COLUMNS)
    run_evaluate(*common, "--max-samples", 2)
    lines = out.read_text().splitlines()
    assert lines[0] == header and lines.count(header) == 1
    assert "junk" not in out.read_text()
    assert len(lines) == 3                 # header + two scored items

    run_evaluate(*common, "--max-samples", 1)
    lines = out.read_text().splitlines()
    assert lines[0] == header and lines.count(header) == 1
    assert len(lines) == 2                 # header + one scored item, no leftovers


def test_output_csv_is_unchanged_by_per_sample_output(tmp_path, corpus, run_evaluate):
    """The --output file is byte-identical with and without --per-sample-output."""
    checkpoint = save_checkpoint(tmp_path, "convtasnet")
    base = ["--checkpoint", checkpoint, "--data-root", corpus, "--device", "cpu",
            "--variant", "C", "--max-samples", 2, "--no-pesq", "--no-stoi"]
    without = tmp_path / "without.csv"
    with_per_sample = tmp_path / "with.csv"
    run_evaluate(*base, "--output", without)
    run_evaluate(*base, "--output", with_per_sample,
                 "--per-sample-output", tmp_path / "per_sample.csv")
    assert without.read_bytes() == with_per_sample.read_bytes()


def test_per_sample_output_on_librimix(tmp_path, run_evaluate):
    """Libri2Mix rows carry the Libri2Mix variant name and the loader's index."""
    from tests.test_libri2mix import _make_libri2mix_root

    root, _ = _make_libri2mix_root(tmp_path / "libri", sample_rate=synthetic_polsess.SR,
                                   mix_type="mix_clean", n_samples=2)
    checkpoint = save_checkpoint(tmp_path, "convtasnet")
    out = tmp_path / "per_sample.csv"
    run_evaluate("--checkpoint", checkpoint, "--dataset", "librimix", "--librimix-root", root,
                 "--mix-type", "mix_clean", "--device", "cpu", "--max-samples", 2,
                 "--no-pesq", "--no-stoi", "--per-sample-output", out)

    rows = list(csv.DictReader(out.open(newline="")))
    assert [(r["variant"], r["sample_idx"]) for r in rows] == [("Libri2Mix-Clean", "0"),
                                                               ("Libri2Mix-Clean", "1")]
    assert all(r["run"] == "tiny_convtasnet" for r in rows)


def test_per_sample_output_carries_pesq_and_stoi(tmp_path, corpus, run_evaluate):
    """Without --no-pesq/--no-stoi every row has a PESQ and a STOI value."""
    checkpoint = save_checkpoint(tmp_path, "convtasnet")
    out = tmp_path / "per_sample.csv"
    run_evaluate("--checkpoint", checkpoint, "--data-root", corpus, "--device", "cpu",
                 "--variant", "C", "--max-samples", 2, "--per-sample-output", out)

    rows = list(csv.DictReader(out.open(newline="")))
    assert len(rows) == 2
    assert all(r["pesq"] and r["stoi"] for r in rows)


def test_bundle_dot_names_its_folder_in_the_run_column(
        tmp_path, corpus, run_evaluate, monkeypatch):
    """--bundle . from inside the bundle writes the folder's name in ``run``,
    not the empty string an unresolved ``Path('.').name`` gives."""
    checkpoint = save_checkpoint(tmp_path, "convtasnet")
    bundle = tmp_path / "bundle"
    export(checkpoint, bundle, device="cpu")
    out = tmp_path / "per_sample.csv"

    monkeypatch.chdir(bundle)
    run_evaluate("--bundle", ".", "--data-root", corpus, "--device", "cpu",
                 "--variant", "C", "--max-samples", 1, "--no-pesq", "--no-stoi",
                 "--per-sample-output", out)

    rows = list(csv.DictReader(out.open(newline="")))
    assert [r["run"] for r in rows] == ["bundle"]


# --- output paths are checked before any model or corpus work --------------------

@pytest.fixture
def no_scoring(monkeypatch):
    """Fail the test if main() loads a model or starts scoring."""
    def refuse(*args, **kwargs):
        pytest.fail("main() loaded a model or started scoring")

    for name in ("load_separator", "load_model_for_inference",
                 "evaluate_by_variant", "evaluate_model"):
        monkeypatch.setattr(evaluate, name, refuse)


def test_per_sample_output_missing_parent_is_refused_before_scoring(
        tmp_path, run_evaluate, no_scoring, capsys):
    out = tmp_path / "missing" / "per_sample.csv"
    with pytest.raises(SystemExit) as exc:
        run_evaluate("--bundle", tmp_path / "bundle", "--per-sample-output", out)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--per-sample-output" in err
    assert "parent folder" in err


def test_per_sample_output_as_a_directory_is_refused_before_scoring(
        tmp_path, run_evaluate, no_scoring, capsys):
    out = tmp_path / "per_sample_dir"
    out.mkdir()
    with pytest.raises(SystemExit) as exc:
        run_evaluate("--bundle", tmp_path / "bundle", "--per-sample-output", out)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--per-sample-output" in err
    assert "is a directory" in err


def test_per_sample_output_must_not_be_the_output_file(
        tmp_path, run_evaluate, no_scoring, capsys):
    same = tmp_path / "scores.csv"
    with pytest.raises(SystemExit) as exc:
        run_evaluate("--bundle", tmp_path / "bundle",
                     "--output", same, "--per-sample-output", same)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--per-sample-output" in err
    assert "--output" in err
    assert "same file" in err


def test_output_missing_parent_is_refused_before_scoring(
        tmp_path, run_evaluate, no_scoring, capsys):
    out = tmp_path / "missing" / "results.csv"
    with pytest.raises(SystemExit) as exc:
        run_evaluate("--bundle", tmp_path / "bundle", "--output", out)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--output" in err
    assert "parent folder" in err


# --- output paths the filesystem refuses ----------------------------------------

# Root ignores file and folder permissions, so these only mean something for a
# normal user.
needs_permissions = pytest.mark.skipif(
    os.geteuid() == 0, reason="root ignores file and folder permissions")


def check_output_path(path, option="--per-sample-output"):
    """Call validate_output_path directly: a refusal is SystemExit(2)."""
    evaluate.validate_output_path(argparse.ArgumentParser(), path, option)


@needs_permissions
def test_output_in_a_read_only_folder_is_refused(tmp_path, capsys):
    """A new file needs a writable, searchable folder to be created in."""
    folder = tmp_path / "readonly"
    folder.mkdir()
    folder.chmod(0o555)
    try:
        with pytest.raises(SystemExit) as exc:
            check_output_path(folder / "per_sample.csv")
    finally:
        folder.chmod(0o755)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--per-sample-output" in err
    assert "is not writable" in err


@needs_permissions
def test_existing_read_only_file_is_refused(tmp_path, capsys):
    """Overwriting needs write permission on the file itself."""
    out = tmp_path / "per_sample.csv"
    out.write_text("old\n")
    out.chmod(0o444)
    try:
        with pytest.raises(SystemExit) as exc:
            check_output_path(out)
    finally:
        out.chmod(0o644)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--per-sample-output" in err
    assert "is not writable" in err


@needs_permissions
def test_writable_file_in_a_read_only_folder_is_accepted(tmp_path):
    """Truncating an existing file needs write permission on the file only:
    the folder's entry is not touched, so 644 inside 555 is writable."""
    folder = tmp_path / "readonly"
    folder.mkdir()
    out = folder / "per_sample.csv"
    out.write_text("old\n")
    out.chmod(0o644)
    folder.chmod(0o555)
    try:
        check_output_path(out)          # accepted: no SystemExit
    finally:
        folder.chmod(0o755)


@needs_permissions
def test_dangling_symlink_into_a_read_only_folder_is_refused(tmp_path, capsys):
    """The symlink is resolved first, so its target in the read-only folder is
    judged, not the writable folder that holds the link."""
    folder = tmp_path / "readonly"
    folder.mkdir()
    folder.chmod(0o555)
    link = tmp_path / "link.csv"
    link.symlink_to(folder / "per_sample.csv")
    try:
        with pytest.raises(SystemExit) as exc:
            check_output_path(link)
    finally:
        folder.chmod(0o755)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--per-sample-output" in err
    assert "is not writable" in err


def test_missing_data_root_is_refused_before_any_model_work(
        tmp_path, run_evaluate, no_scoring):
    """A missing corpus names --data-root (as train.py does) instead of the
    loader's message, which names only the missing table, and it says so
    before a model is loaded."""
    missing = tmp_path / "no_corpus_here"
    with pytest.raises(FileNotFoundError, match="--data-root") as exc:
        run_evaluate("--bundle", tmp_path / "bundle", "--data-root", missing)
    assert str(missing) in str(exc.value)
