"""Tests for PolSESSDataset."""

import os
import pytest
from datasets import PolSESSDataset


def test_dataset_variant_constants():
    """Test dataset has correct variant constants."""
    assert PolSESSDataset.INDOOR_VARIANTS == ["SER", "SR", "ER", "R", "C"]
    assert PolSESSDataset.OUTDOOR_VARIANTS == ["SE", "S", "E", "C"]


def test_dataset_all_variants():
    """Test that all variants are accounted for."""
    all_variants = PolSESSDataset.INDOOR_VARIANTS + PolSESSDataset.OUTDOOR_VARIANTS
    expected = ["SER", "SR", "ER", "R", "C", "SE", "S", "E", "C"]
    assert sorted(all_variants) == sorted(expected)


_POLSESS_ROOT = os.getenv("POLSESS_DATA_ROOT")
# A set variable that points at a missing folder is a configuration mistake,
# not a corpus: the real-corpus test skips then too (there is no fallback path).
_POLSESS_CORPUS = bool(_POLSESS_ROOT) and os.path.isdir(_POLSESS_ROOT)


@pytest.mark.skipif(
    not _POLSESS_CORPUS,
    reason="POLSESS_DATA_ROOT is not set or does not name a directory "
           "(set it to a PolSESS corpus root to run this test)",
)
def test_dataset_loading_with_data():
    """Test dataset can load samples (requires actual data)."""
    dataset = PolSESSDataset(
        data_root=_POLSESS_ROOT,
        subset="train",
        task="ES",
    )

    assert len(dataset) > 0, "Dataset should have samples"


# max_samples limiting is exercised with mocked pandas data in
# tests/test_dataset_variants.py::TestMaxSamples
# (test_max_samples_limits_dataset_size / test_max_samples_none_uses_all_samples),
# so this file has no test of its own for it.


# ---------------------------------------------------------------------------
# Metadata CSV lookup (synthetic corpus, CPU)
# ---------------------------------------------------------------------------

def test_renamed_corpus_folder_still_finds_its_csv(tmp_path):
    from tests import synthetic_polsess

    original = tmp_path / synthetic_polsess.CORPUS
    synthetic_polsess.build_corpus(original, subsets=("val",))
    renamed = tmp_path / "MyCorpus"
    original.rename(renamed)
    ds = PolSESSDataset(renamed, subset="val", task="SB")
    assert len(ds) == synthetic_polsess.N_ROWS


def test_missing_or_ambiguous_csv_is_explained(tmp_path):
    from tests import synthetic_polsess

    root = tmp_path / "MyCorpus"
    synthetic_polsess.build_corpus(root, subsets=("val",))
    csv = root / "val" / f"corpus_{synthetic_polsess.CORPUS}_val_final.csv"
    (root / "val" / "corpus_Other_val_final.csv").write_text(csv.read_text())
    with pytest.raises(FileNotFoundError, match="several candidates"):
        PolSESSDataset(root, subset="val", task="SB")
    csv.unlink()
    (root / "val" / "corpus_Other_val_final.csv").unlink()
    with pytest.raises(FileNotFoundError, match=r"corpus_<name>_<subset>_final\.csv"):
        PolSESSDataset(root, subset="val", task="SB")
