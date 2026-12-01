import pytest

from src.features import ENCODER_DIM, fusion_features, structural_features


def test_distilbert_features_use_768_dimensions_plus_two_structure_values():
    features = fusion_features([0.0] * ENCODER_DIM, depth=2, text="decoded prompt")
    assert len(features) == 770
    assert features[-2:].tolist() == [2.0, 14.0]


def test_structural_features_reject_negative_depth():
    with pytest.raises(ValueError):
        structural_features(-1, "text")


def test_fusion_features_reject_wrong_encoder_size():
    with pytest.raises(ValueError):
        fusion_features([0.0] * 384, depth=0, text="text")
