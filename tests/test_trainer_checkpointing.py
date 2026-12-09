"""Trainer checkpoint guards: the overwrite guard (_check_no_existing_checkpoints)
and weights-only initialisation (init_from_checkpoint). CPU-only, on the stub
model/config of tests/test_trainer.py. (The pre-validation _last.pt tests live
in test_trainer.py.)"""

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import polsess_collate_fn
from tests.test_trainer import DummyModel, SyntheticDataset, make_config


def _sb_trainer(tmp_path, model=None):
    from training.trainer import Trainer

    cfg = make_config(tmp_path, task="SB")
    cfg.data.activity_patterns = None
    cfg.training.loss = "pit_sisdr"
    loader = DataLoader(SyntheticDataset(4, task="SB"), batch_size=2, collate_fn=polsess_collate_fn)
    val_loader = DataLoader(SyntheticDataset(2, task="SB"), batch_size=2, collate_fn=polsess_collate_fn)
    return Trainer(
        model or DummyModel(C=2), loader, val_loader, cfg,
        device="cpu", logger=None, wandb_logger=None,
    )


def _mse(estimates, clean, mix=None):
    """Stand-in training loss with the Trainer's loss_fn contract:
    (estimates, targets, mix) -> (loss, metric value, SA-tSDR result or None)."""
    loss = F.mse_loss(estimates, clean)
    return loss, loss.item(), None


# --- overwrite guard ----------------------------------------------------------

def test_overwrite_guard_raises_for_existing_checkpoint(tmp_path):
    from training.trainer import ExistingCheckpointError

    trainer = _sb_trainer(tmp_path)
    trainer.config.training.wandb_run_name = "my_run"
    save_dir = tmp_path / "ckpt"
    run_dir = save_dir / "convtasnet" / "SB" / "my_run"
    run_dir.mkdir(parents=True)
    (run_dir / "convtasnet_SB_best.pt").write_bytes(b"")

    trainer._preflight_validation = lambda: pytest.fail("guard must run before preflight")
    with pytest.raises(ExistingCheckpointError, match="my_run"):
        trainer.train(num_epochs=1, save_dir=str(save_dir))


def test_overwrite_guard_passes_for_empty_dir_and_resumed_run(tmp_path):
    save_dir = tmp_path / "ckpt"
    # Fresh run into a fresh directory: trains and writes its checkpoint.
    trainer = _sb_trainer(tmp_path)
    trainer.config.training.wandb_run_name = "my_run"
    trainer.loss_fn = _mse
    trainer.train(num_epochs=1, save_dir=str(save_dir))
    ckpt = save_dir / "convtasnet" / "SB" / "my_run" / "convtasnet_SB_best.pt"
    assert ckpt.exists()

    # Resuming that run into the same directory is allowed.
    resumed = _sb_trainer(tmp_path)
    resumed.config.training.wandb_run_name = "my_run"
    resumed.load_checkpoint(str(ckpt))
    assert resumed.resumed is True
    resumed.loss_fn = _mse
    resumed.train(num_epochs=1, save_dir=str(save_dir))


# --- init_from ----------------------------------------------------------------

def _source_checkpoint(tmp_path, compiled_prefix=False):
    src = _sb_trainer(tmp_path)
    with torch.no_grad():
        src.model.p.fill_(0.75)
    src.global_step = 123
    ckpt = src._serialize_checkpoint_data(epoch=9, val_sisdr=11.5)
    if compiled_prefix:
        ckpt["model_state_dict"] = {
            f"_orig_mod.{k}": v for k, v in ckpt["model_state_dict"].items()
        }
    path = tmp_path / ("src_compiled.pt" if compiled_prefix else "src.pt")
    torch.save(ckpt, path)
    return path


@pytest.mark.parametrize("compiled_prefix", [False, True])
def test_init_from_loads_weights_only(tmp_path, compiled_prefix):
    path = _source_checkpoint(tmp_path, compiled_prefix=compiled_prefix)
    trainer = _sb_trainer(tmp_path)
    trainer.init_from_checkpoint(str(path))

    assert trainer.model.p.item() == pytest.approx(0.75)
    # Everything but the weights stays fresh.
    assert trainer.global_step == 0
    assert trainer.current_epoch == 0
    assert trainer.best_val_sisdr == -float("inf")
    assert trainer.epochs_without_improvement == 0
    assert trainer.resumed is False
    assert trainer.optimizer.state_dict()["state"] == {}
    # Provenance: the parent is recorded in this run's checkpoints.
    ckpt = trainer._serialize_checkpoint_data(epoch=0, val_sisdr=1.0)
    assert ckpt["init_from"] == {"path": str(path), "epoch": 9, "best_val_sisdr": 11.5}


def test_init_from_into_compiled_model(tmp_path):
    """A torch.compile-wrapped model exposes _orig_mod; weights go into it."""
    path = _source_checkpoint(tmp_path)

    class _Wrapped(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self._orig_mod = inner

        def forward(self, x):
            return self._orig_mod(x)

    inner = DummyModel(C=2)
    trainer = _sb_trainer(tmp_path, model=_Wrapped(inner))
    trainer.init_from_checkpoint(str(path))
    assert inner.p.item() == pytest.approx(0.75)


def test_init_from_is_strict(tmp_path):
    path = _source_checkpoint(tmp_path)
    ckpt = torch.load(path, weights_only=False)
    ckpt["model_state_dict"]["extra"] = torch.zeros(1)
    torch.save(ckpt, path)
    trainer = _sb_trainer(tmp_path)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        trainer.init_from_checkpoint(str(path))


# --- resume from a pre-validation checkpoint ------------------------------------

def test_resume_from_unvalidated_last_validates_that_epoch_first(tmp_path):
    """A run killed during validation resumes from _last.pt (validated False).
    The resumed trainer must validate that epoch before training the next one:
    one extra validation, its per-epoch checkpoint and a W&B row for it."""
    save_dir = tmp_path / "ckpt"
    first = _sb_trainer(tmp_path)
    first.config.training.wandb_run_name = "my_run"
    first.config.training.save_every_epoch = True
    first.loss_fn = _mse
    # Simulate the hang: epoch 1 trains and writes _last.pt, validation never runs.
    first.current_epoch = 1
    first.train_epoch()
    first._save_last_checkpoint(0, str(save_dir))
    run_dir = save_dir / "convtasnet" / "SB" / "my_run"
    last = run_dir / "convtasnet_SB_last.pt"
    assert torch.load(last, weights_only=False)["validated"] is False

    resumed = _sb_trainer(tmp_path)
    resumed.config.training.wandb_run_name = "my_run"
    resumed.config.training.save_every_epoch = True
    resumed.loss_fn = _mse
    resumed.load_checkpoint(str(last))
    assert resumed.pending_validation is True and resumed.current_epoch == 1

    validated, logged = [], []
    original_validate = resumed.validate
    resumed.validate = lambda: (validated.append(resumed.current_epoch), original_validate())[1]
    class _RecordingLogger:  # the attributes the Trainer touches; disabled for run naming
        enabled, run = False, None
        def log_metrics(self, metrics, step=None):
            logged.append((step, metrics))
        def log_model(self, *args, **kwargs):
            pass
    resumed.wandb_logger = _RecordingLogger()
    resumed.train(num_epochs=1, save_dir=str(save_dir))

    assert validated == [1, 2]                       # epoch 1 re-validated, then epoch 2
    epoch_rows = [(step, m) for step, m in logged if "val_si_sdr" in m]  # _save_checkpoint logs its own row too
    assert [step for step, _ in epoch_rows] == [1, 2]
    assert "train_si_sdr" not in epoch_rows[0][1] and "train_si_sdr" in epoch_rows[1][1]
    assert (run_dir / "convtasnet_SB_epoch1.pt").exists()
    assert (run_dir / "convtasnet_SB_epoch2.pt").exists()
    assert resumed.pending_validation is False


def test_resume_from_validated_checkpoint_does_not_revalidate(tmp_path):
    save_dir = tmp_path / "ckpt"
    first = _sb_trainer(tmp_path)
    first.config.training.wandb_run_name = "my_run"
    first.loss_fn = _mse
    first.train(num_epochs=1, save_dir=str(save_dir))
    best = save_dir / "convtasnet" / "SB" / "my_run" / "convtasnet_SB_best.pt"

    resumed = _sb_trainer(tmp_path)
    resumed.config.training.wandb_run_name = "my_run"
    resumed.loss_fn = _mse
    resumed.load_checkpoint(str(best))
    assert resumed.pending_validation is False
    calls = []
    original_validate = resumed.validate
    resumed.validate = lambda: (calls.append(resumed.current_epoch), original_validate())[1]
    resumed.train(num_epochs=1, save_dir=str(save_dir))
    assert calls == [2]


# --- per-epoch training stream --------------------------------------------------

def _seeded_sb_trainer(tmp_path):
    """_sb_trainer with a shuffled loader on a seeded generator, as build_dataloaders makes it."""
    trainer = _sb_trainer(tmp_path)
    generator = torch.Generator()
    generator.manual_seed(trainer.config.training.seed)
    trainer.train_loader = DataLoader(
        SyntheticDataset(16, task="SB"), batch_size=1, shuffle=True,
        generator=generator, collate_fn=polsess_collate_fn,
    )
    return trainer


def _epoch_order(trainer, epoch):
    trainer._seed_epoch_stream(epoch)
    return list(iter(trainer.train_loader.sampler))


def test_epoch_stream_depends_on_epoch_not_on_process_history(tmp_path):
    """A resumed process must draw the stream an uninterrupted run draws at that
    epoch, not replay the first epoch's."""
    uninterrupted = _seeded_sb_trainer(tmp_path)
    orders = [_epoch_order(uninterrupted, epoch) for epoch in (1, 2, 3)]
    resumed = _seeded_sb_trainer(tmp_path)  # fresh process, generator seeded at start
    assert _epoch_order(resumed, 3) == orders[2]
    assert orders[0] != orders[1] != orders[2]


def test_training_summary_labels_after_a_pre_validation_resume(tmp_path):
    """The re-validated epoch is in the summary under its own number, and the
    epochs trained by this process are counted (it was labelled one too high)."""
    import logging

    save_dir = tmp_path / "ckpt"
    first = _sb_trainer(tmp_path)
    first.config.training.wandb_run_name = "my_run"
    first.loss_fn = _mse
    first.current_epoch = 1
    first.train_epoch()
    first._save_last_checkpoint(0, str(save_dir))
    last = save_dir / "convtasnet" / "SB" / "my_run" / "convtasnet_SB_last.pt"

    resumed = _sb_trainer(tmp_path)
    resumed.config.training.wandb_run_name = "my_run"
    resumed.loss_fn = _mse
    messages = []

    class _ListHandler(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    resumed.logger = logging.getLogger("test_summary_after_resume")
    resumed.logger.setLevel(logging.INFO)
    resumed.logger.addHandler(_ListHandler())
    resumed.load_checkpoint(str(last))
    resumed.train(num_epochs=1, save_dir=str(save_dir))

    history = [m for m in messages if m.strip().startswith("Epoch ") and ": Val " in m]
    assert [m.split(":")[0].strip() for m in history] == ["Epoch 1", "Epoch 2"]
    assert "Epochs trained: 1" in messages


# --- checkpoint writes are atomic ----------------------------------------------

class _KilledMidWrite(Exception):
    pass


@pytest.mark.parametrize("kind", ["epoch", "best", "last"])
def test_checkpoint_writes_leave_no_truncated_file(tmp_path, monkeypatch, kind):
    """A process killed while torch.save writes must not leave a truncated
    checkpoint under the final name (post-hoc selection would load it)."""
    trainer = _sb_trainer(tmp_path)
    trainer.config.training.wandb_run_name = "my_run"
    save_dir = tmp_path / "ckpt"
    run_dir = save_dir / "convtasnet" / "SB" / "my_run"

    def killed_save(obj, f, *args, **kwargs):
        with open(f, "wb") as handle:
            handle.write(b"truncated")
        raise _KilledMidWrite()

    monkeypatch.setattr(torch, "save", killed_save)
    with pytest.raises(_KilledMidWrite):
        if kind == "epoch":
            trainer._save_epoch_checkpoint(0, 1.0, str(save_dir))
        elif kind == "best":
            trainer._save_checkpoint(0, 1.0, str(save_dir))
        else:
            trainer._save_last_checkpoint(0, str(save_dir))
    assert not [p.name for p in run_dir.glob("*.pt")]


# --- overwrite switch ----------------------------------------------------------

def test_overwrite_deletes_the_earlier_runs_checkpoints(tmp_path):
    from training.trainer import ExistingCheckpointError

    save_dir = tmp_path / "ckpt"
    run_dir = save_dir / "convtasnet" / "SB" / "my_run"
    run_dir.mkdir(parents=True)
    for name in ("convtasnet_SB_best.pt", "convtasnet_SB_epoch7.pt", "convtasnet_SB_last.pt"):
        (run_dir / name).write_bytes(b"old")

    trainer = _sb_trainer(tmp_path)
    trainer.config.training.wandb_run_name = "my_run"
    trainer.loss_fn = _mse
    with pytest.raises(ExistingCheckpointError, match="--overwrite") as refusal:
        trainer.train(num_epochs=1, save_dir=str(save_dir))
    assert "convtasnet_SB_*.pt" in str(refusal.value) and "other files" in str(refusal.value)

    trainer.train(num_epochs=1, save_dir=str(save_dir), overwrite_existing=True)
    names = sorted(p.name for p in run_dir.glob("*.pt"))
    assert "convtasnet_SB_epoch7.pt" not in names  # no stale file of the old run
    assert torch.load(run_dir / "convtasnet_SB_best.pt", weights_only=False)["epoch"] == 0


def test_overwrite_does_nothing_on_a_resumed_run(tmp_path):
    """--overwrite only concerns fresh runs: a resume keeps its directory."""
    save_dir = tmp_path / "ckpt"
    first = _sb_trainer(tmp_path)
    first.config.training.wandb_run_name = "my_run"
    first.config.training.save_every_epoch = True
    first.loss_fn = _mse
    first.train(num_epochs=1, save_dir=str(save_dir))
    run_dir = save_dir / "convtasnet" / "SB" / "my_run"

    resumed = _sb_trainer(tmp_path)
    resumed.config.training.wandb_run_name = "my_run"
    resumed.config.training.save_every_epoch = True
    resumed.loss_fn = _mse
    resumed.load_checkpoint(str(run_dir / "convtasnet_SB_best.pt"))
    resumed.train(num_epochs=1, save_dir=str(save_dir), overwrite_existing=True)
    assert (run_dir / "convtasnet_SB_epoch1.pt").exists()
    assert (run_dir / "convtasnet_SB_epoch2.pt").exists()


# --- atomic save ----------------------------------------------------------------

def test_atomic_save_failure_leaves_no_partial_or_tmp_file(tmp_path, monkeypatch):
    """A torch.save that raises mid-write must not leave <name>.pt.tmp behind
    (nor a truncated final file), and must re-raise."""
    from training import trainer as trainer_module

    target = tmp_path / "model_SB_best.pt"

    def failing_save(data, path):
        with open(path, "wb") as f:
            f.write(b"truncated")
        raise OSError("disk full")

    monkeypatch.setattr(trainer_module.torch, "save", failing_save)
    with pytest.raises(OSError, match="disk full"):
        trainer_module._atomic_torch_save({"a": 1}, target)
    assert not target.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_save_failure_keeps_the_previous_file(tmp_path, monkeypatch):
    from training import trainer as trainer_module

    target = tmp_path / "model_SB_best.pt"
    trainer_module._atomic_torch_save({"a": 1}, target)

    def failing_save(data, path):
        open(path, "wb").write(b"x")
        raise RuntimeError("boom")

    monkeypatch.setattr(trainer_module.torch, "save", failing_save)
    with pytest.raises(RuntimeError):
        trainer_module._atomic_torch_save({"a": 2}, target)
    assert torch.load(target, weights_only=False) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["model_SB_best.pt"]


# --- overwrite: containment, own files only, deletion after the pre-flight ------

def _overwrite_trainer(tmp_path, run_name):
    trainer = _sb_trainer(tmp_path)
    trainer.config.training.wandb_run_name = run_name
    trainer.loss_fn = _mse
    return trainer


@pytest.mark.parametrize("kind", ["dotdot", "absolute", "sibling"])
def test_overwrite_refuses_a_run_name_that_leaves_the_save_dir(tmp_path, kind):
    from training.trainer import ExistingCheckpointError

    save_dir = tmp_path / "ckpt"
    save_dir.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    victim = outside / "convtasnet_SB_best.pt"
    victim.write_bytes(b"precious")
    run_name = {"dotdot": "../../../elsewhere", "absolute": str(outside),
                "sibling": "mine/../other"}[kind]
    if kind == "sibling":  # resolves to a sibling run's folder
        victim = save_dir / "convtasnet" / "SB" / "other" / "convtasnet_SB_best.pt"
        victim.parent.mkdir(parents=True)
        victim.write_bytes(b"precious")

    trainer = _overwrite_trainer(tmp_path, run_name)
    trainer._preflight_validation = lambda: pytest.fail("must be refused before pre-flight")
    with pytest.raises(ExistingCheckpointError, match="not a direct subfolder"):
        trainer.train(num_epochs=1, save_dir=str(save_dir), overwrite_existing=True)
    assert victim.read_bytes() == b"precious"


def test_overwrite_refuses_a_run_folder_that_is_a_symlink(tmp_path):
    """A symlink to a sibling run's folder passes the containment check (its
    resolved parent is the task folder), so --overwrite would delete the
    sibling's files through it."""
    from training.trainer import ExistingCheckpointError

    save_dir = tmp_path / "ckpt"
    sibling = save_dir / "convtasnet" / "SB" / "other"
    sibling.mkdir(parents=True)
    victim = sibling / "convtasnet_SB_best.pt"
    victim.write_bytes(b"precious")
    run_dir = save_dir / "convtasnet" / "SB" / "mine"
    run_dir.symlink_to(sibling, target_is_directory=True)

    trainer = _overwrite_trainer(tmp_path, "mine")
    trainer._preflight_validation = lambda: pytest.fail("must be refused before pre-flight")
    with pytest.raises(ExistingCheckpointError, match="not a direct subfolder"):
        trainer.train(num_epochs=1, save_dir=str(save_dir), overwrite_existing=True)
    assert victim.read_bytes() == b"precious"


@pytest.mark.parametrize("overwrite", [False, True])
def test_foreign_checkpoints_only_refuse_and_say_whose_they_are(tmp_path, overwrite):
    """A run folder holding only another model's or task's checkpoints is not
    this run's: --overwrite would delete nothing, so the launch is refused with
    a message that says so, and the foreign files are left alone."""
    from training.trainer import ExistingCheckpointError

    save_dir = tmp_path / "ckpt"
    run_dir = save_dir / "convtasnet" / "SB" / "my_run"
    run_dir.mkdir(parents=True)
    foreign = ("dprnn_SB_best.pt", "convtasnet_ES_best.pt")
    for name in foreign:
        (run_dir / name).write_bytes(b"old")

    trainer = _overwrite_trainer(tmp_path, "my_run")
    trainer._preflight_validation = lambda: pytest.fail("must be refused before pre-flight")
    with pytest.raises(ExistingCheckpointError, match="another model's or task's run") as refusal:
        trainer.train(num_epochs=1, save_dir=str(save_dir), overwrite_existing=overwrite)
    assert "Choose another run name" in str(refusal.value)
    assert "would overwrite them" not in str(refusal.value)
    assert sorted(p.name for p in run_dir.iterdir()) == sorted(foreign)
    for name in foreign:
        assert (run_dir / name).read_bytes() == b"old"


def test_atomic_save_does_not_hide_the_error_behind_a_directory_at_the_tmp_path(
        tmp_path, monkeypatch):
    """A directory at <name>.pt.tmp makes the cleanup fail; the save's own error
    is the one that reaches the caller."""
    from training import trainer as trainer_module

    target = tmp_path / "model_SB_best.pt"
    blocker = target.with_suffix(".pt.tmp")
    blocker.mkdir()

    def failing_save(data, path):
        raise RuntimeError("the real save error")

    monkeypatch.setattr(trainer_module.torch, "save", failing_save)
    with pytest.raises(RuntimeError, match="the real save error"):
        trainer_module._atomic_torch_save({"a": 1}, target)
    assert blocker.is_dir() and not target.exists()


def test_overwrite_deletes_only_this_models_own_checkpoint_files(tmp_path):
    save_dir = tmp_path / "ckpt"
    run_dir = save_dir / "convtasnet" / "SB" / "my_run"
    run_dir.mkdir(parents=True)
    own = ("convtasnet_SB_best.pt", "convtasnet_SB_epoch7.pt", "convtasnet_SB_last.pt",
           "convtasnet_SB_epoch7.pt.tmp")
    foreign = ("convtasnet_ES_best.pt", "dprnn_SB_best.pt", "init_weights.pt", "notes.txt")
    for name in own + foreign:
        (run_dir / name).write_bytes(b"old")

    trainer = _overwrite_trainer(tmp_path, "my_run")
    trainer.train(num_epochs=1, save_dir=str(save_dir), overwrite_existing=True)

    survivors = {p.name for p in run_dir.iterdir()}
    for name in foreign:
        assert (run_dir / name).read_bytes() == b"old", name
    assert "convtasnet_SB_epoch7.pt" not in survivors
    assert "convtasnet_SB_epoch7.pt.tmp" not in survivors
    assert torch.load(run_dir / "convtasnet_SB_best.pt", weights_only=False)["epoch"] == 0


def test_overwrite_keeps_the_earlier_files_when_preflight_fails(tmp_path):
    save_dir = tmp_path / "ckpt"
    run_dir = save_dir / "convtasnet" / "SB" / "my_run"
    run_dir.mkdir(parents=True)
    for name in ("convtasnet_SB_best.pt", "convtasnet_SB_epoch7.pt"):
        (run_dir / name).write_bytes(b"old")

    trainer = _overwrite_trainer(tmp_path, "my_run")

    def broken_preflight():
        raise RuntimeError("eval graph does not compile")

    trainer._preflight_validation = broken_preflight
    with pytest.raises(RuntimeError, match="does not compile"):
        trainer.train(num_epochs=1, save_dir=str(save_dir), overwrite_existing=True)
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "convtasnet_SB_best.pt", "convtasnet_SB_epoch7.pt"]
    assert (run_dir / "convtasnet_SB_best.pt").read_bytes() == b"old"


# --- pattern validation is reported, never monitored ----------------------------

def test_val_css_is_logged_but_never_monitored(tmp_path):
    """validate_css returns wildly different numbers each epoch while the
    monitored value is constant: the best checkpoint, the scheduler's bad-epoch
    counter and early stopping must follow the monitored value alone."""
    trainer = _sb_trainer(tmp_path)
    trainer.config.training.wandb_run_name = "css_run"
    trainer.css_val_loader = DataLoader(SyntheticDataset(2, task="SB"), batch_size=2,
                                        collate_fn=polsess_collate_fn)
    trainer.loss_fn = _mse
    assert trainer.lr_scheduler_enabled

    monitored = 7.0
    trainer.validate = lambda: (monitored, monitored)
    css_by_epoch = iter([{"kept_ovl": 0.0}, {"kept_ovl": 1000.0}, {"kept_ovl": -1000.0},
                         {"kept_ovl": 5e6}, {"kept_ovl": 0.5}])
    trainer.validate_css = lambda: next(css_by_epoch)

    class Recorder:
        enabled = False
        run = None

        def __init__(self):
            self.rows = []

        def log_metrics(self, metrics, step=None):
            self.rows.append(dict(metrics))

        def log_model(self, path):
            pass

    trainer.wandb_logger = Recorder()
    save_dir = tmp_path / "ckpt"
    trainer.train(num_epochs=5, save_dir=str(save_dir), early_stopping_patience=2)

    # Early stopping counted only the constant monitored value: epoch 1 improved
    # on -inf, epochs 2 and 3 did not, so it fired after epoch 3 (not 5).
    epoch_rows = [r for r in trainer.wandb_logger.rows if "epoch" in r and "val_si_sdr" in r]
    assert [r["epoch"] for r in epoch_rows] == [1, 2, 3]
    assert trainer.epochs_without_improvement == 2
    assert trainer.scheduler.num_bad_epochs == 2
    # The best checkpoint is the first epoch's, whatever val_css did afterwards.
    best = torch.load(save_dir / "convtasnet" / "SB" / "css_run" / "convtasnet_SB_best.pt",
                      weights_only=False)
    assert best["epoch"] == 0 and best["val_sisdr"] == monitored
    assert trainer.best_val_sisdr == monitored
    assert [r.get("best_val_sisdr") for r in epoch_rows] == [monitored, None, None]
    # ... while the pattern numbers are reported every epoch.
    assert [r["val_css_kept_ovl"] for r in epoch_rows] == [0.0, 1000.0, -1000.0]
