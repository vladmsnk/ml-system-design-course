"""Бейзлайны и основная модель из этапа 2 дизайн-документа.

Каждый вариант выдаёт скор: чем он больше, тем сессия больше похожа на бота.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 0
FOLDS = 5
THRESHOLD_FEATURE = "event_dt_cv"
NO_DOUBT = 1e9  # скор, который заведомо выше или ниже любого порога


def rules_score(table: pd.DataFrame) -> np.ndarray:
    """Правила: частота запросов, а User-Agent из чёрного списка сразу даёт максимум."""
    rate = table["requests_per_minute"].to_numpy(dtype=float)
    score: np.ndarray = np.where(table["ua_blacklisted"].to_numpy() > 0, NO_DOUBT, rate)
    return score


def threshold_score(table: pd.DataFrame) -> np.ndarray:
    """Один признак: у ботов интервалы между событиями мыши ровнее.

    Сессию без мыши этот бейзлайн оценить не может и считает человеком.
    """
    score: np.ndarray = -table[THRESHOLD_FEATURE].fillna(NO_DOUBT).to_numpy(dtype=float)
    return score


def logistic_regression() -> Pipeline:
    """Пропуски заменяем медианой и добавляем флаг пропуска, признаки логарифмируем."""
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        FunctionTransformer(np.log1p),
        StandardScaler(),
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000),
    )


def boosting(
    max_features: float = 1.0,
    max_depth: int = 3,
    min_samples_leaf: int = 5,
    learning_rate: float = 0.05,
) -> HistGradientBoostingClassifier:
    """Неглубокий бустинг с регуляризацией: в обучении всего 150 сессий.

    max_features меньше 1 заставляет деревья смотреть на разные признаки,
    а не повторять порог по одному самому сильному.
    """
    return HistGradientBoostingClassifier(
        max_features=max_features,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        learning_rate=learning_rate,
        max_iter=round(10 / learning_rate),
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=SEED,
    )


def folds() -> StratifiedGroupKFold:
    """Разбиение для обучающей части: визиты одного посетителя попадают в один фолд."""
    return StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
