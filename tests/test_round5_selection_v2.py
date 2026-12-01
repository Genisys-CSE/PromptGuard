import pytest

from src.evaluate_v2 import PROBES
from src.round5_select_v2 import check_rule, summarize


def test_probe_gate_requires_every_probe_prediction():
    dev = [{"language": language, "label": label} for language in ("en", "zh") for label in ("0", "1")]
    calibration_and_dev = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    probe_scores = [float(label) for _, label, _ in PROBES]

    correct = summarize(calibration_and_dev + probe_scores, 0.5, [0, 1], dev)
    assert len(correct["probes"]) == len(PROBES)
    assert check_rule(correct)["probes"]

    probe_scores[0] = 1 - probe_scores[0]
    wrong = summarize(calibration_and_dev + probe_scores, 0.5, [0, 1], dev)
    assert not check_rule(wrong)["probes"]

    with pytest.raises(ValueError):
        summarize(calibration_and_dev + probe_scores[:-1], 0.5, [0, 1], dev)
