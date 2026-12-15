"""Agreement metrics for AI-generated grades versus human reference grades."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, mean_absolute_error


def _validate_scores(human_scores: Sequence[float], ai_scores: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    human = np.asarray(human_scores, dtype=float)
    ai = np.asarray(ai_scores, dtype=float)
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


def calculate_metrics(human_scores: Sequence[float], ai_scores: Sequence[float]) -> dict[str, float]:
    """Calculate MAE, Spearman rank correlation, and quadratic weighted kappa.

    Weighted kappa is calculated after rounding scores to the project's
    integer 0-5 grading scale. Correlation and MAE use original values.
    """
    human, ai = _validate_scores(human_scores, ai_scores)
    correlation = spearmanr(human, ai).statistic
    kappa = cohen_kappa_score(
        np.rint(human).astype(int),
        np.rint(ai).astype(int),
        labels=list(range(6)),
        weights="quadratic",
    )
    return {
        "mae": float(mean_absolute_error(human, ai)),
        "spearman": float(correlation) if np.isfinite(correlation) else 0.0,
        "weighted_kappa": float(kappa) if np.isfinite(kappa) else 0.0,
    }
