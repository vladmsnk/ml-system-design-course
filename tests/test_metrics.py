import numpy as np
import pytest

from bot_detector import metrics

IS_BOT = np.array([False] * 100 + [True] * 4)
SCORE = np.r_[np.arange(100) / 100, [0.5, 0.985, 0.995, 2.0]]


def test_threshold_allows_at_most_one_percent_of_humans() -> None:
    threshold = metrics.threshold_at_fpr(SCORE[~IS_BOT])
    assert threshold == pytest.approx(0.98)
    assert metrics.fpr(IS_BOT, SCORE, threshold) == pytest.approx(0.01)
    assert metrics.recall(IS_BOT, SCORE, threshold) == pytest.approx(0.75)
    assert metrics.recall_at_fpr(IS_BOT, SCORE) == pytest.approx(0.75)


def test_small_sample_threshold_is_the_highest_human_score() -> None:
    assert metrics.threshold_at_fpr(np.array([0.1, 0.4, 0.2])) == pytest.approx(0.4)


def test_proportion_interval_matches_rule_of_three() -> None:
    low, high = metrics.proportion_ci(0, 56)
    assert low == 0
    assert high == pytest.approx(0.064, abs=0.001)
    assert metrics.proportion_ci(84, 84)[1] == 1


def test_bootstrap_interval_contains_the_estimate() -> None:
    low, high = metrics.bootstrap_ci(metrics.pr_auc, IS_BOT, SCORE)
    assert low <= metrics.pr_auc(IS_BOT, SCORE) <= high
