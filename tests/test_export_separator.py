"""The inference bundle: scripts/export_separator.py -> models.inference.load_separator.

A training checkpoint is exported to a bundle (``weights.safetensors`` +
``separator.json``) and loaded back; the loader's errors on damaged or
foreign bundles name the file and the problem.
"""

import json
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from models import MAMBA_MODELS, ConvTasNet, __version__  # noqa: E402
from models.inference import (  # noqa: E402
    BUNDLE_META,
    BUNDLE_WEIGHTS,
    load_separator,
)

safetensors = pytest.importorskip("safetensors")
from scripts.export_separator import export  # noqa: E402


class TestBundleRoundTrip:
    PARAMS = {"N": 64, "B": 64, "H": 128, "P": 3, "X": 4, "R": 2, "C": 2}

    def _make_checkpoint(self, tmp_path, **extra):
        torch.manual_seed(0)
        model = ConvTasNet(**self.PARAMS)
        checkpoint_path = tmp_path / "run_name" / "convtasnet_SB_best.pt"
        checkpoint_path.parent.mkdir()
        config = {
            "model": {"model_type": "convtasnet", "convtasnet": dict(self.PARAMS)},
            "data": {"task": "SB", "dataset_type": "polsess", **extra},
        }
        torch.save(
            {"model_state_dict": model.state_dict(), "config": config,
             "epoch": 3, "val_sisdr": 1.5},
            checkpoint_path,
        )
        return checkpoint_path, model.eval()

    @pytest.fixture
    def bundle(self, tmp_path):
        """An exported bundle of a fresh checkpoint: ``(bundle_dir, meta)``."""
        checkpoint_path, _ = self._make_checkpoint(tmp_path)
        bundle_dir = tmp_path / "bundle"
        return bundle_dir, export(checkpoint_path, bundle_dir, device="cpu")

    def test_bundle_reproduces_the_checkpoint(self, tmp_path):
        checkpoint_path, model = self._make_checkpoint(tmp_path, sample_rate=16000)
        bundle = tmp_path / "bundle"

        meta = export(checkpoint_path, bundle, device="cpu")

        assert sorted(p.name for p in bundle.iterdir()) == [BUNDLE_META, BUNDLE_WEIGHTS]
        assert meta["sample_rate"] == 16000 and meta["n_src"] == 2
        assert meta["model_params"] == self.PARAMS
        assert meta["source_checkpoint"]["name"] == "run_name/convtasnet_SB_best.pt"
        assert meta["val_metric"] == "si_sdr" and meta["exported_with"]["torch"] == torch.__version__
        assert json.loads((bundle / BUNDLE_META).read_text()) == meta

        loaded, loaded_meta = load_separator(str(bundle), device="cpu")
        assert loaded_meta == meta and not loaded.training
        x = torch.randn(1, 4000)
        with torch.no_grad():
            assert torch.equal(loaded(x), model(x))

    def test_checkpoint_without_sample_rate_is_8k(self, tmp_path):
        checkpoint_path, _ = self._make_checkpoint(tmp_path)
        assert export(checkpoint_path, tmp_path / "bundle", device="cpu")["sample_rate"] == 8000

    def test_directory_that_is_not_a_bundle(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Not a separator bundle"):
            load_separator(str(tmp_path), device="cpu")

    def test_unknown_format_version(self, bundle):
        bundle, meta = bundle
        (bundle / BUNDLE_META).write_text(json.dumps({**meta, "format_version": 99}))
        with pytest.raises(ValueError, match="bundle format 99"):
            load_separator(str(bundle), device="cpu")

    def test_unknown_architecture_names_both_versions(self, bundle):
        bundle, meta = bundle
        (bundle / BUNDLE_META).write_text(
            json.dumps({**meta, "model_type": "from_the_future", "polsess_models_version": "9.0.0"})
        )
        with pytest.raises(ValueError, match=r"Unknown model type.*9\.0\.0.*installed"):
            load_separator(str(bundle), device="cpu")

    def test_weights_that_do_not_fit_the_architecture(self, bundle):
        bundle, meta = bundle
        (bundle / BUNDLE_META).write_text(
            json.dumps({**meta, "model_params": {**self.PARAMS, "N": 32}})
        )
        with pytest.raises(RuntimeError, match="size mismatch"):
            load_separator(str(bundle), device="cpu")

    def test_kwargs_the_installed_version_does_not_know(self, bundle):
        bundle, meta = bundle
        (bundle / BUNDLE_META).write_text(json.dumps({
            **meta, "polsess_models_version": "9.0.0",
            "model_params": {**self.PARAMS, "knob_from_the_future": 1},
        }))
        with pytest.raises(TypeError, match=r"knob_from_the_future.*9\.0\.0.*installed"):
            load_separator(str(bundle), device="cpu")

    def test_metadata_without_required_keys(self, bundle):
        bundle, meta = bundle
        del meta["model_type"]
        (bundle / BUNDLE_META).write_text(json.dumps(meta))
        with pytest.raises(ValueError, match=r"missing required keys \['model_type'\]"):
            load_separator(str(bundle), device="cpu")

    def test_per_variant_runs_record_their_metric(self, tmp_path):
        checkpoint_path, _ = self._make_checkpoint(tmp_path)
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        checkpoint["config"]["training"] = {"per_variant_validation": True}
        torch.save(checkpoint, checkpoint_path)
        meta = export(checkpoint_path, tmp_path / "bundle", device="cpu")
        assert meta["val_metric"] == "si_sdri_mean_over_variants"

    @pytest.mark.parametrize("monitored, label", [
        (["C"], "si_sdri_variant_C"),
        (["SER", "C"], "si_sdri_mean_over_SER_C"),
    ])
    def test_monitor_variant_runs_record_their_subset(self, tmp_path, monitored, label):
        """An older checkpoint (no val_metric key) of a monitor_variants run holds
        the subset's SI-SDRi, not the mean over all variants."""
        checkpoint_path, _ = self._make_checkpoint(tmp_path)
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        checkpoint["config"]["training"] = {
            "per_variant_validation": True, "monitor_variants": monitored,
        }
        torch.save(checkpoint, checkpoint_path)
        assert export(checkpoint_path, tmp_path / "bundle", device="cpu")["val_metric"] == label

    def test_checkpoint_val_metric_wins(self, tmp_path):
        checkpoint_path, _ = self._make_checkpoint(tmp_path)
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        checkpoint["config"]["training"] = {"per_variant_validation": True}
        checkpoint["val_metric"] = "si_sdri_mean_over_SER_SR"
        torch.save(checkpoint, checkpoint_path)
        meta = export(checkpoint_path, tmp_path / "bundle", device="cpu")
        assert meta["val_metric"] == "si_sdri_mean_over_SER_SR"

    def test_unvalidated_checkpoint_is_refused(self, tmp_path):
        """A *_last.pt is written before its epoch is validated (val_sisdr None):
        refused before anything is written, instead of a bundle with a null score."""
        checkpoint_path, _ = self._make_checkpoint(tmp_path)
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        checkpoint.update(val_sisdr=None, validated=False)
        torch.save(checkpoint, checkpoint_path)
        with pytest.raises(SystemExit, match="no validation score"):
            export(checkpoint_path, tmp_path / "bundle", device="cpu")
        assert not (tmp_path / "bundle").exists()

    def test_failed_export_leaves_no_files(self, tmp_path, monkeypatch):
        """Any failure after the first write, not only a round-trip mismatch."""
        checkpoint_path, _ = self._make_checkpoint(tmp_path)
        bundle = tmp_path / "bundle"

        def boom(*args, **kwargs):
            raise RuntimeError("disk full")
        monkeypatch.setattr(json, "dump", boom)
        with pytest.raises(RuntimeError, match="disk full"):
            export(checkpoint_path, bundle, device="cpu")
        assert not list(bundle.iterdir())

    @pytest.mark.parametrize("model_type", MAMBA_MODELS)
    def test_mamba_checkpoints_are_refused(self, tmp_path, monkeypatch, model_type):
        """No polsess-models wheel ships the family, so the bundle would load nowhere."""
        import scripts.export_separator as exporter

        config = {"model": {"model_type": model_type, model_type: {}}, "data": {}}
        monkeypatch.setattr(
            exporter, "load_model_for_inference",
            lambda *a, **k: (torch.nn.Identity(), {"config": config}),
        )
        with pytest.raises(SystemExit, match="Mamba-family"):
            exporter.export(tmp_path / "x.pt", tmp_path / "bundle", device="cpu")
        assert not (tmp_path / "bundle").exists()

    @pytest.mark.parametrize("task", ["ES", "EB"])
    def test_one_output_model_exports_and_round_trips(self, tmp_path, task):
        """A one-output model returns [batch, time]; the bundle records n_src 1
        and its loaded model returns the same [batch, time] (the export's
        channel axis exists only for its own shape check and comparison)."""
        params = {**self.PARAMS, "C": 1}
        torch.manual_seed(0)
        model = ConvTasNet(**params).eval()
        checkpoint_path = tmp_path / task / f"convtasnet_{task}_best.pt"
        checkpoint_path.parent.mkdir()
        config = {"model": {"model_type": "convtasnet", "convtasnet": params},
                  "data": {"task": task, "dataset_type": "polsess", "sample_rate": 8000}}
        torch.save({"model_state_dict": model.state_dict(), "config": config,
                    "epoch": 3, "val_sisdr": 1.5}, checkpoint_path)

        meta = export(checkpoint_path, tmp_path / "bundle", device="cpu")

        assert meta["n_src"] == 1 and meta["task"] == task
        loaded, loaded_meta = load_separator(str(tmp_path / "bundle"), device="cpu")
        assert loaded_meta["n_src"] == 1
        x = torch.randn(1, 4000)
        with torch.no_grad():
            from_bundle = loaded(x)
            assert tuple(from_bundle.shape) == (1, x.shape[-1])   # [batch, time], not [batch, 1, time]
            assert torch.equal(from_bundle, model(x))

    def test_weights_file_has_the_umask_governed_mode(self, bundle):
        """safetensors writes 0600 by itself; a released bundle is an ordinary
        data file, so the export gives it the mode a plain write would."""
        import stat

        from scripts.export_separator import umask_governed_mode

        bundle_dir, _ = bundle
        assert stat.S_IMODE((bundle_dir / BUNDLE_WEIGHTS).stat().st_mode) == umask_governed_mode()

    def test_corrupt_metadata_names_the_file(self, bundle):
        bundle, _ = bundle
        (bundle / BUNDLE_META).write_text("{not json")
        with pytest.raises(ValueError, match=r"separator\.json: not valid JSON"):
            load_separator(str(bundle), device="cpu")

    def test_truncated_weights_name_the_file(self, bundle):
        """A badly copied bundle: safetensors' own exception type, wrapped."""
        bundle, _ = bundle
        data = (bundle / BUNDLE_WEIGHTS).read_bytes()
        (bundle / BUNDLE_WEIGHTS).write_bytes(data[: len(data) // 2])
        with pytest.raises(RuntimeError, match=r"weights\.safetensors: cannot be read.*truncated or corrupt"):
            load_separator(str(bundle), device="cpu")
