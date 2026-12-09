"""``load_separator``: the round trip of an inference bundle, and its failures.

Builds a tiny TF-MossFormer and a tiny MossFormer2, writes each as a bundle
(``weights.safetensors`` + ``separator.json``) and loads it back. Needs nothing
outside ``models/``, so it also runs in the published polsess-models repository.
The failure tests break one part of a valid bundle each and check that the
error names the file, or both polsess-models versions where a newer package
is the likely fix.
"""

import json

import pytest
import torch
from safetensors.torch import save_file

from models import MAMBA_AVAILABLE, MAMBA_MODELS, get_model
from models.inference import load_separator

TINY = {
    "tf_mossformer": dict(
        C=2, D=16, num_blocks=1, ffn_hidden_dim=32, n_heads=2, num_groups=2,
        window_t=5, window_f=3, n_fft=64, hop_length=32,
    ),
    "mossformer2": dict(N=32, kernel_size=16, num_blocks=1, C=2),
}

# The bundle the failure tests break: a small ConvTasNet.
CONVTASNET = {"N": 64, "B": 64, "H": 128, "P": 3, "X": 4, "R": 2, "C": 2}


def write_meta(folder, meta):
    (folder / "separator.json").write_text(json.dumps(meta), encoding="utf-8")


def write_bundle(folder, model_type, model_params, model):
    """Write a bundle into ``folder`` and return its metadata."""
    # Cloned tensors: safetensors refuses buffers that share memory, as the
    # rotary-embedding buffers do.
    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(folder / "weights.safetensors"))
    meta = {
        "format_version": 1,
        "model_type": model_type,
        "model_params": model_params,
        "sample_rate": 16000,
        "n_src": 2,
    }
    write_meta(folder, meta)
    return meta


@pytest.mark.parametrize("model_type", sorted(TINY))
def test_bundle_round_trip(tmp_path, model_type):
    torch.manual_seed(0)
    model = get_model(model_type)(**TINY[model_type]).eval()
    write_bundle(tmp_path, model_type, TINY[model_type], model)

    loaded, info = load_separator(str(tmp_path), device="cpu")

    assert not loaded.training
    assert info["sample_rate"] == 16000 and info["n_src"] == 2
    mixture = torch.randn(1, 1600)
    with torch.no_grad():
        expected = model(mixture)
        estimates = loaded(mixture)
    assert estimates.shape == (1, 2, 1600)
    assert torch.equal(estimates, expected)


def test_missing_bundle_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="Not a separator bundle"):
        load_separator(str(tmp_path), device="cpu")


@pytest.fixture
def bundle(tmp_path):
    """A valid bundle and its metadata: ``(bundle_dir, meta)``."""
    torch.manual_seed(0)
    meta = write_bundle(tmp_path, "convtasnet", CONVTASNET, get_model("convtasnet")(**CONVTASNET))
    return tmp_path, meta


def test_unknown_format_version(bundle):
    bundle_dir, meta = bundle
    write_meta(bundle_dir, {**meta, "format_version": 99})
    with pytest.raises(ValueError, match=r"separator\.json: bundle format 99"):
        load_separator(str(bundle_dir), device="cpu")


def test_metadata_without_required_keys(bundle):
    bundle_dir, meta = bundle
    del meta["model_type"]
    write_meta(bundle_dir, meta)
    with pytest.raises(ValueError, match=r"separator\.json: missing required keys \['model_type'\]"):
        load_separator(str(bundle_dir), device="cpu")


def test_corrupt_metadata_names_the_file(bundle):
    bundle_dir, _ = bundle
    (bundle_dir / "separator.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match=r"separator\.json: not valid JSON"):
        load_separator(str(bundle_dir), device="cpu")


def test_truncated_weights_name_the_file(bundle):
    """A badly copied bundle: safetensors' own exception type, wrapped."""
    bundle_dir, _ = bundle
    weights = bundle_dir / "weights.safetensors"
    data = weights.read_bytes()
    weights.write_bytes(data[: len(data) // 2])
    with pytest.raises(RuntimeError, match=r"weights\.safetensors: cannot be read.*truncated or corrupt"):
        load_separator(str(bundle_dir), device="cpu")


def test_unknown_architecture_names_both_versions(bundle):
    bundle_dir, meta = bundle
    write_meta(bundle_dir, {**meta, "model_type": "from_the_future", "polsess_models_version": "9.0.0"})
    with pytest.raises(ValueError, match=r"Unknown model type.*9\.0\.0.*installed"):
        load_separator(str(bundle_dir), device="cpu")


@pytest.mark.skipif(MAMBA_AVAILABLE, reason="a source tree that carries the Mamba family loads these")
@pytest.mark.parametrize("model_type", MAMBA_MODELS)
def test_mamba_bundle_names_the_missing_family(bundle, model_type):
    """No polsess-models wheel ships the Mamba family."""
    bundle_dir, meta = bundle
    write_meta(bundle_dir, {**meta, "model_type": model_type, "model_params": {}})
    with pytest.raises(ValueError, match=r"Mamba family.*not part of the polsess-models distribution.*installed"):
        load_separator(str(bundle_dir), device="cpu")


def test_kwargs_the_installed_version_does_not_know(bundle):
    bundle_dir, meta = bundle
    write_meta(bundle_dir, {
        **meta, "polsess_models_version": "9.0.0",
        "model_params": {**CONVTASNET, "knob_from_the_future": 1},
    })
    with pytest.raises(TypeError, match=r"knob_from_the_future.*9\.0\.0.*installed"):
        load_separator(str(bundle_dir), device="cpu")


def test_weights_that_do_not_fit_the_architecture(bundle):
    bundle_dir, meta = bundle
    write_meta(bundle_dir, {
        **meta, "polsess_models_version": "9.0.0",
        "model_params": {**CONVTASNET, "N": 32},
    })
    with pytest.raises(RuntimeError, match=r"size mismatch.*9\.0\.0.*installed"):
        load_separator(str(bundle_dir), device="cpu")
