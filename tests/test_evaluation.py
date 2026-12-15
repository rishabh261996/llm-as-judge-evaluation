import pytest

from evaluation import calculate_metrics


def test_perfect_agreement_has_zero_error_and_full_correlation():
    metrics = calculate_metrics([1, 2, 3, 4], [1, 2, 3, 4])
    assert metrics["mae"] == 0
    assert metrics["spearman"] == pytest.approx(1)
    assert metrics["weighted_kappa"] == pytest.approx(1)


def test_metrics_detect_score_error():
    metrics = calculate_metrics([1, 2, 3, 4], [2, 2, 4, 5])
    assert metrics["mae"] == pytest.approx(0.75)
    assert metrics["spearman"] > 0


@pytest.mark.parametrize(
    "human,ai",
    [
        ([1], [1]),
        ([1, 2], [1]),
        ([1, float("nan")], [1, 2]),
        ([0, 6], [1, 2]),
        ([[1, 2]], [[1, 2]]),
    ],
)
def test_invalid_inputs_are_rejected(human, ai):
    with pytest.raises(ValueError):
        calculate_metrics(human, ai)


def test_undefined_correlation_is_not_reported_as_zero():
    metrics = calculate_metrics([3, 3, 3], [2, 2, 2])
    assert metrics["spearman"] is None
