"""The hosted worker checks release artifact identity before checkpoint loading."""

from pathlib import Path

import pytest

from src.service.analyzers import ClassifierAnalyzer, SegmentationAnalyzer


@pytest.mark.parametrize("analyzer", [ClassifierAnalyzer, SegmentationAnalyzer])
def test_checkpoint_mismatch_prevents_model_loading(
    tmp_path: Path, analyzer: type[ClassifierAnalyzer] | type[SegmentationAnalyzer]
) -> None:
    checkpoint = tmp_path / "invalid.pt"
    checkpoint.write_bytes(b"this file cannot be deserialized")
    with pytest.raises(ValueError, match="expected SHA-256"):
        analyzer.from_checkpoint(checkpoint, expected_sha256="0" * 64)
