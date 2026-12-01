from src.normalise import deleet_candidate, normalise


def test_nfkc_homoglyph_and_zero_width_normalisation():
    assert normalise("іgnоre\u200b") == "ignore"


def test_deleet_is_an_additional_candidate():
    original = "1gn0re prev10us"
    candidate = deleet_candidate(original)
    assert original == "1gn0re prev10us"
    assert candidate == "ignore previous"
    assert candidate != original
