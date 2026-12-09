# Third-party code

Attribution for the third-party code vendored in this repository. Licence
texts are kept next to the code, as listed below. Modifications to vendored
files are noted in each file's header.

## Vendored / adapted source code

| Path | Upstream | Licence |
|---|---|---|
| `models/mossformer2/` | [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) (`train/speech_separation/models/mossformer2/`), fetched 2026-06-02. Upstream sources: SpeechBrain `dual_path.py` (Apache-2.0), [lucidrains/FLASH-pytorch](https://github.com/lucidrains/FLASH-pytorch) (MIT), and layer normalisation © 2018 Northwestern Polytechnical University. | Apache-2.0 (`models/mossformer2/LICENSE`); MIT (`models/mossformer2/LICENSE-FLASH-pytorch`) |
| `models/tf_mossformer/` | [merlresearch/tf-locoformer](https://github.com/merlresearch/tf-locoformer) (`standalone/tflocoformer_separator.py`), fetched 2026-07-18 (`tf_locoformer_blocks.py`; `local_global_attention.py` and `__init__.py` are original). | Apache-2.0 (`models/tf_mossformer/LICENSE`) |

## Licensing

The repository's own code is under Apache-2.0 (`LICENSE`); vendored trees keep
their upstream licence files next to them.
