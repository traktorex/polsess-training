"""Guards for silently-misleading model constructor knobs.

Three models (ConvTasNet, DPRNN, SepFormer) pass a `stride` argument to a
SpeechBrain `Decoder`, but their matching SpeechBrain `Encoder`
(speechbrain.lobes.models.dual_path.Encoder) hardcodes
`stride=kernel_size // 2` and has no `stride` parameter at all. A non-default
`stride` therefore desyncs the encoder/decoder frame rate silently. Each of
these constructors asserts `stride == kernel_size // 2` as its first statement
(before any layer is built), so the guard fires on CPU.

MossFormer2 and TF-MossFormer are intentionally excluded: MossFormer2 doesn't
expose a `stride` parameter at all, and TF-MossFormer has no SpeechBrain
encoder either — its `conv_stride` is the Conv-SwiGLU FFN's own
Conv1d/Deconv1d stride and its STFT geometry is `n_fft`/`hop_length`, all of
which its forward pass genuinely honours (no cosmetic knob to guard).
"""

import pytest

from models import ConvTasNet, DPRNN, SepFormer

# (model_class, kwargs with a *valid* stride == kernel_size // 2, sized small
# to keep construction fast). Only construction is exercised, never forward().
STRIDE_GUARD_CASES = [
    pytest.param(
        ConvTasNet,
        dict(N=8, B=8, H=16, P=3, X=1, R=1, C=1, kernel_size=16),
        id="convtasnet",
    ),
    pytest.param(
        DPRNN,
        dict(N=8, C=1, num_layers=1, chunk_size=10, hidden_size=8, kernel_size=16),
        id="dprnn",
    ),
    pytest.param(
        SepFormer,
        dict(
            N=8, C=2, num_blocks=1, num_layers=1, d_model=8, nhead=2, d_ffn=16,
            chunk_size=10, kernel_size=16,
        ),
        id="sepformer",
    ),
]


@pytest.mark.parametrize("model_class, kwargs", STRIDE_GUARD_CASES)
def test_non_default_stride_raises(model_class, kwargs):
    """stride != kernel_size // 2 must raise before any layer is constructed."""
    kernel_size = kwargs["kernel_size"]
    bad_stride = kernel_size // 2 + 1  # anything other than kernel_size // 2
    with pytest.raises(AssertionError, match="kernel_size // 2"):
        model_class(**kwargs, stride=bad_stride)


@pytest.mark.parametrize("model_class, kwargs", STRIDE_GUARD_CASES)
def test_default_stride_constructs_without_error(model_class, kwargs):
    """The guard must not reject the legitimate stride == kernel_size // 2 case."""
    kernel_size = kwargs["kernel_size"]
    model = model_class(**kwargs, stride=kernel_size // 2)
    assert model is not None

