"""Модель-заглушка для тестов и нагрузки, когда датасета нет под рукой.

Та же архитектура и тот же формат файла, что у make train (бустинг с калибровкой),
но учится на случайных признаках. Для оценки качества не подходит, только для
проверки сервиса и замеров скорости. Запуск: python -m bot_detector.demo_model.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV

from bot_detector import models
from bot_detector.experiments import MODEL_FEATURES

ROWS = 300


def synthetic_table(rows: int = ROWS, seed: int = models.SEED) -> tuple[pd.DataFrame, np.ndarray]:
    """У ботов паузы короче и ровнее, движения мыши прямее."""
    rng = np.random.default_rng(seed)
    bot = rng.random(rows) < 0.5  # noqa: PLR2004
    table = pd.DataFrame(
        {
            "pages": rng.integers(1, 30, rows).astype(float),
            "gap_median": np.where(bot, rng.gamma(2, 2, rows), rng.gamma(3, 8, rows)),
            "gap_min": np.where(bot, rng.gamma(1, 1, rows), rng.gamma(2, 3, rows)),
            "gap_cv": np.where(bot, rng.random(rows) * 0.4, 0.3 + rng.random(rows)),
            "has_mouse": (rng.random(rows) < 0.9).astype(float),  # noqa: PLR2004
            "speed_cv": np.where(bot, rng.random(rows) * 0.5, 0.5 + rng.random(rows)),
            "event_dt_cv": np.where(bot, rng.random(rows) * 0.3, 0.3 + rng.random(rows)),
            "straightness": np.where(
                bot, 0.9 + rng.random(rows) * 0.1, 0.5 + rng.random(rows) * 0.4
            ),
        }
    )
    return table[list(MODEL_FEATURES)], bot


def build() -> dict[str, object]:
    table, bot = synthetic_table()
    model = CalibratedClassifierCV(models.boosting(), method="isotonic", cv=models.FOLDS)
    model.fit(table, bot)
    return {
        "model": model,
        "features": list(MODEL_FEATURES),
        "threshold": 0.5,
        "sklearn_version": sklearn.__version__,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("models/demo_model.joblib"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(build(), args.out)


if __name__ == "__main__":
    main()
