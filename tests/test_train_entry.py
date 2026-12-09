"""train.py end to end on the tiny synthetic corpus (CPU, compile stubbed out):
the run-directory guard reaches the user as one error and exit code 1, and
--overwrite starts afresh."""

import logging
import sys

import pytest
import yaml

from tests import synthetic_polsess


def _write_config(tmp_path, data_root):
    config = {
        "data": {
            "dataset_type": "polsess", "batch_size": 2, "num_workers": 0, "task": "SB",
            "sample_rate": synthetic_polsess.SR, "polsess": {"data_root": str(data_root)},
        },
        "model": {
            "model_type": "dprnn",
            "dprnn": {"N": 8, "kernel_size": 16, "stride": 8, "C": 2, "num_layers": 1,
                      "chunk_size": 50, "hidden_size": 8},
        },
        "training": {
            "lr": 1e-3, "num_epochs": 1, "use_wandb": False, "use_amp": False, "device": "cpu",
            "save_dir": str(tmp_path / "ckpt"), "wandb_run_name": "entry_run",
        },
    }
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture
def entry(tmp_path, monkeypatch):
    data_root = tmp_path / synthetic_polsess.CORPUS
    synthetic_polsess.build_corpus(data_root)
    config_path = _write_config(tmp_path, data_root)
    import train
    import training.setup

    monkeypatch.setattr(training.setup, "compile_for_model_type", lambda model, *a, **k: model)
    messages = []

    class _ListHandler(logging.Handler):
        def emit(self, record):
            messages.append((record.levelname, record.getMessage()))

    original_setup_logger = train.setup_logger

    def setup_logger(*args, **kwargs):
        logger = original_setup_logger(*args, **kwargs)  # clears the logger's handlers
        logger.addHandler(_ListHandler())
        return logger

    monkeypatch.setattr(train, "setup_logger", setup_logger)

    def run(*flags):
        monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(config_path), *flags])
        messages.clear()
        train.main()

    run_dir = tmp_path / "ckpt" / "dprnn" / "SB" / "entry_run"
    return run, messages, run_dir


def test_second_launch_into_a_finished_run_exits_with_one_message(entry):
    run, messages, run_dir = entry
    run()
    assert (run_dir / "dprnn_SB_best.pt").exists()

    with pytest.raises(SystemExit) as exc:
        run()
    assert exc.value.code == 1
    errors = [m for level, m in messages if level == "ERROR"]
    assert len(errors) == 1 and "already contains" in errors[0] and "--overwrite" in errors[0]

    (run_dir / "dprnn_SB_epoch9.pt").write_bytes(b"stale")
    run("--overwrite")
    assert not (run_dir / "dprnn_SB_epoch9.pt").exists()
    assert (run_dir / "dprnn_SB_best.pt").exists()
