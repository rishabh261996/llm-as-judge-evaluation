"""Agreement metrics for AI-generated grades versus human reference grades."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, mean_absolute_error


def _validate_scores(
    human_scores: Sequence[float], ai_scores: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Validate paired scores on the project's 0-5 scale."""
    try:
        human = np.asarray(human_scores, dtype=float)
        ai = np.asarray(ai_scores, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Scores must be numeric.") from exc

    if human.ndim != 1 or ai.ndim != 1:
        raise ValueError("Scores must be one-dimensional.")
    if len(human) != len(ai):
        raise ValueError("Human and AI score lists must have equal length.")
    if len(human) < 2:
        raise ValueError("At least two paired scores are required.")
    if not np.isfinite(human).all() or not np.isfinite(ai).all():
        raise ValueError("Scores must be finite numbers.")
    if ((human < 0) | (human > 5) | (ai < 0) | (ai > 5)).any():
        raise ValueError("Scores must be between 0 and 5.")
    return human, ai


def calculate_metrics(
    human_scores: Sequence[float], ai_scores: Sequence[float]
) -> dict[str, float | None]:
    """Calculate MAE, Spearman rank correlation, and quadratic weighted kappa.

    Kappa uses integer grades, rounding half-up to the nearest 0-5 category.
    MAE and Spearman use original scores. A statistic that is undefined for
    the supplied sample is returned as None rather than being reported as 0.
    """
    human, ai = _validate_scores(human_scores, ai_scores)

    if np.ptp(human) == 0 or np.ptp(ai) == 0:
        correlation_value = None
    else:
        correlation = spearmanr(human, ai).statistic
        correlation_value = float(correlation) if np.isfinite(correlation) else None

    human_categories = np.floor(human + 0.5).astype(int)
    ai_categories = np.floor(ai + 0.5).astype(int)
    kappa = cohen_kappa_score(
        human_categories,
        ai_categories,
        labels=list(range(6)),
        weights="quadratic",
    )

    return {
        "mae": float(mean_absolute_error(human, ai)),
        "spearman": correlation_value,
        "weighted_kappa": float(kappa) if np.isfinite(kappa) else None,
    }
