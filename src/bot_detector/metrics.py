"""Метрики из этапа 2 дизайн-документа и доверительные интервалы бутстрепом."""

from collections.abc import Callable

import numpy as np
from scipy.stats import beta
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

MAX_FPR = 0.01
BOOTSTRAP_ROUNDS = 1000

Metric = Callable[[np.ndarray, np.ndarray], float]


def threshold_at_fpr(human_scores: np.ndarray, max_fpr: float = MAX_FPR) -> float:
    """Порог скора, выше которого оказывается не больше max_fpr людей.

    Сессию считаем ботом, если её скор строго больше порога.
    """
    allowed = int(np.floor(max_fpr * len(human_scores)))
    return float(np.sort(human_scores)[::-1][allowed])


def recall(is_bot: np.ndarray, score: np.ndarray, threshold: float) -> float:
    return float(np.mean(score[is_bot] > threshold))


def fpr(is_bot: np.ndarray, score: np.ndarray, threshold: float) -> float:
    return float(np.mean(score[~is_bot] > threshold))


def recall_at_fpr(is_bot: np.ndarray, score: np.ndarray, max_fpr: float = MAX_FPR) -> float:
    """Recall при лучшем пороге, который даёт FPR не больше max_fpr на этой же выборке."""
    return recall(is_bot, score, threshold_at_fpr(score[~is_bot], max_fpr))


def pr_auc(is_bot: np.ndarray, score: np.ndarray) -> float:
    return float(average_precision_score(is_bot, score))


def roc_auc(is_bot: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(is_bot, score))


def brier(is_bot: np.ndarray, probability: np.ndarray) -> float:
    return float(brier_score_loss(is_bot, probability))


def bootstrap_ci(
    metric: Metric, is_bot: np.ndarray, score: np.ndarray, seed: int = 0
) -> tuple[float, float]:
    """95% интервал: сессии выбираем с возвращением отдельно среди людей и среди ботов."""
    rng = np.random.default_rng(seed)
    bots, humans = np.flatnonzero(is_bot), np.flatnonzero(~is_bot)
    values = []
    for _ in range(BOOTSTRAP_ROUNDS):
        sample = np.r_[rng.choice(bots, len(bots)), rng.choice(humans, len(humans))]
        values.append(metric(is_bot[sample], score[sample]))
    bounds: np.ndarray = np.percentile(values, [2.5, 97.5])
    return float(bounds[0]), float(bounds[1])


def proportion_ci(successes: int, total: int) -> tuple[float, float]:
    """95% интервал Клоппера-Пирсона для доли. Бутстреп для долей 0% и 100% вырождается."""
    low = beta.ppf(0.025, successes, total - successes + 1) if successes > 0 else 0.0
    high = beta.ppf(0.975, successes + 1, total - successes) if successes < total else 1.0
    return float(low), float(high)
