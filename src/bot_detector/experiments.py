"""Обучение и оценка бейзлайнов и основной модели по схеме из этапа 2 дизайн-документа.

Запуск: make train. Результат: reports/metrics.json, графики в reports/figures
и модель в models/base_model.joblib.
"""

import argparse
import json
import logging
import time
import warnings
from collections.abc import Callable, Sequence
from functools import partial
from itertools import product
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold, cross_val_predict

from bot_detector import metrics, models
from bot_detector.dataset import HUMAN, Session, load_sessions
from bot_detector.features import FEATURES, LOG_FEATURES, feature_table

log = logging.getLogger(__name__)

TRAIN_PHASE, TEST_PHASE = "phase1", "phase2"
BOT_TYPES = ("moderate_bot", "advanced_bot")
PREFIX_PAGES = (1, 3, 5, 10)
UNSTABLE_FEATURE = "pause_median"  # не переносится между фазами, см. reports/modeling.md
MODEL_FEATURES = tuple(name for name in FEATURES if name != UNSTABLE_FEATURE)
GRID = {
    "max_features": (1.0, 0.5, 0.3),
    "max_depth": (2, 3),
    "min_samples_leaf": (5, 10),
    "learning_rate": (0.05, 0.1),
}
TIMING_ROUNDS = 200

Maker = Callable[[], Any]


def split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Обучение на фазе 1, тест на фазе 2."""
    train = table[table["phase"] == TRAIN_PHASE].reset_index(drop=True)
    test = table[table["phase"] == TEST_PHASE].reset_index(drop=True)
    return train, test


def is_bot(table: pd.DataFrame) -> np.ndarray:
    flags: np.ndarray = table["is_bot"].to_numpy(dtype=bool)
    return flags


def evaluate(
    test: pd.DataFrame, score: np.ndarray, threshold: float, *, probability: bool = False
) -> dict[str, Any]:
    """Метрики на тесте при пороге, выбранном на обучающей части."""
    bot = is_bot(test)
    caught, bots = int(np.sum(score[bot] > threshold)), int(bot.sum())
    false_positives, humans = int(np.sum(score[~bot] > threshold)), int((~bot).sum())
    result: dict[str, Any] = {
        "threshold": threshold,
        "recall": caught / bots,
        "recall_ci": metrics.proportion_ci(caught, bots),
        "fpr": false_positives / humans,
        "fpr_ci": metrics.proportion_ci(false_positives, humans),
        "false_positives": false_positives,
        "humans": humans,
        "recall_by_type": {
            label: metrics.recall(test["label"].to_numpy() == label, score, threshold)
            for label in BOT_TYPES
            if (test["label"] == label).any()
        },
        "recall_at_fpr": metrics.recall_at_fpr(bot, score),
        "recall_at_fpr_ci": metrics.bootstrap_ci(metrics.recall_at_fpr, bot, score),
        "pr_auc": metrics.pr_auc(bot, score),
        "pr_auc_ci": metrics.bootstrap_ci(metrics.pr_auc, bot, score),
        "roc_auc": metrics.roc_auc(bot, score),
    }
    if probability:
        result["brier"] = metrics.brier(bot, score)
    return result


def out_of_fold(make: Maker, train: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """Скоры обучающей части от моделей, которые этих сессий не видели."""
    scores = cross_val_predict(
        make(),
        train[list(columns)],
        is_bot(train),
        cv=models.folds(),
        groups=train["group"],
        method="predict_proba",
    )
    bot_probability: np.ndarray = scores[:, 1]
    return bot_probability


def fit_and_evaluate(
    make: Maker, train: pd.DataFrame, test: pd.DataFrame, columns: Sequence[str]
) -> tuple[dict[str, Any], Any, np.ndarray]:
    """Порог берём по скорам вне фолда на обучении: FPR не больше 1%."""
    oof = out_of_fold(make, train, columns)
    threshold = metrics.threshold_at_fpr(oof[~is_bot(train)])
    model = make().fit(train[list(columns)], is_bot(train))
    score = model.predict_proba(test[list(columns)])[:, 1]
    result = evaluate(test, score, threshold, probability=True)
    result["train_recall"] = metrics.recall(is_bot(train), oof, threshold)
    result["train_brier"] = metrics.brier(is_bot(train), oof)
    return result, model, score


def score_and_evaluate(
    scorer: Callable[[pd.DataFrame], np.ndarray], train: pd.DataFrame, test: pd.DataFrame
) -> dict[str, Any]:
    """Бейзлайны без обучения: порог подбираем прямо по обучающей части."""
    train_score = scorer(train)
    threshold = metrics.threshold_at_fpr(train_score[~is_bot(train)])
    result = evaluate(test, scorer(test), threshold)
    result["train_recall"] = metrics.recall(is_bot(train), train_score, threshold)
    return result


def unseen_type_loss(make: Maker, train: pd.DataFrame, columns: Sequence[str]) -> float:
    """Log loss на типе ботов, которого не было в обучении. Считаем только внутри фазы 1."""
    humans = np.flatnonzero(train["label"] == HUMAN)
    truth, predicted = [], []
    for held_out, seen in (BOT_TYPES, BOT_TYPES[::-1]):
        folds = KFold(models.FOLDS, shuffle=True, random_state=models.SEED).split(humans)
        for fit_part, check_part in folds:
            fit_rows = np.r_[humans[fit_part], np.flatnonzero(train["label"] == seen)]
            check_rows = np.r_[humans[check_part], np.flatnonzero(train["label"] == held_out)]
            model = make().fit(train.loc[fit_rows, list(columns)], is_bot(train)[fit_rows])
            truth.append(is_bot(train)[check_rows])
            predicted.append(model.predict_proba(train.loc[check_rows, list(columns)])[:, 1])
    return float(log_loss(np.concatenate(truth), np.concatenate(predicted)))


def select_boosting(train: pd.DataFrame, columns: Sequence[str]) -> list[dict[str, Any]]:
    """Перебор гиперпараметров бустинга на фазе 1. Лучший вариант первый."""
    rows = []
    for values in product(*GRID.values()):
        params: dict[str, Any] = dict(zip(GRID, values, strict=True))
        loss = unseen_type_loss(partial(models.boosting, **params), train, columns)
        rows.append({**params, "unseen_type_log_loss": loss})
    return sorted(rows, key=lambda row: row["unseen_type_log_loss"])


def unseen_bot_type(
    train: pd.DataFrame, test: pd.DataFrame, make_boosting: Maker
) -> dict[str, Any]:
    """Учимся на фазе 1 без одного типа ботов, проверяем на этом типе в фазе 2."""
    result = {}
    for held_out in BOT_TYPES:
        fit = train[train["label"] != held_out].reset_index(drop=True)
        check = test[test["label"].isin([HUMAN, held_out])].reset_index(drop=True)
        result[held_out] = {
            "threshold": score_and_evaluate(models.threshold_score, fit, check),
            "logreg": fit_and_evaluate(models.logistic_regression, fit, check, MODEL_FEATURES)[0],
            "boosting": fit_and_evaluate(make_boosting, fit, check, MODEL_FEATURES)[0],
        }
    return result


def early_detection(sessions: Sequence[Session], make_boosting: Maker) -> dict[str, Any]:
    """Скор по началу сессии: модель учим и проверяем на первых k страницах."""
    result: dict[str, Any] = {}
    blocked: dict[str, np.ndarray] = {}
    for pages in PREFIX_PAGES:
        train, test = split(add_group(feature_table(sessions, pages)))
        # После первой страницы пауз между страницами ещё нет: пустые признаки убираем
        columns = [name for name in MODEL_FEATURES if train[name].notna().any()]
        for name, (metrics_row, score) in {
            "threshold": threshold_with_score(train, test),
            "boosting": fit_and_evaluate(make_boosting, train, test, columns)[::2],
        }.items():
            # Решение не отменяем: сессия считается пойманной, если скор хоть раз превысил порог
            flagged = score > metrics_row["threshold"]
            blocked[name] = flagged | blocked.get(name, np.zeros(len(test), dtype=bool))
            metrics_row["recall_by_this_page"] = float(np.mean(blocked[name][is_bot(test)]))
            metrics_row["fpr_by_this_page"] = float(np.mean(blocked[name][~is_bot(test)]))
            result.setdefault(name, {})[str(pages)] = metrics_row
    return result


def threshold_with_score(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[dict[str, Any], np.ndarray]:
    return score_and_evaluate(models.threshold_score, train, test), models.threshold_score(test)


def add_group(table: pd.DataFrame) -> pd.DataFrame:
    """Группа это посетитель: session ID без номера визита."""
    return table.assign(group=table["session"].str.replace(r"_\d+$", "", regex=True))


def shap_importance(model: Any, test: pd.DataFrame, columns: Sequence[str]) -> dict[str, float]:
    """Средний модуль SHAP по тестовым сессиям."""
    import shap  # noqa: PLC0415

    values = shap.TreeExplainer(model).shap_values(test[list(columns)])
    importance = np.abs(values).mean(axis=0)
    return dict(sorted(zip(columns, map(float, importance), strict=True), key=lambda x: -x[1]))


def measure_speed(sessions: Sequence[Session], model: Any) -> dict[str, float]:
    """Время на одну сессию в миллисекундах: расчёт признаков и предсказание."""
    start = time.perf_counter()
    table = feature_table(sessions)
    features_ms = (time.perf_counter() - start) / len(sessions) * 1000
    row = table.loc[[0], list(MODEL_FEATURES)]
    timings = []
    for _ in range(TIMING_ROUNDS):
        start = time.perf_counter()
        model.predict_proba(row)
        timings.append((time.perf_counter() - start) * 1000)
    return {
        "features_ms_per_session": features_ms,
        "predict_ms_median": float(np.median(timings)),
        "predict_ms_p99": float(np.percentile(timings, 99)),
    }


def run(data: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Все эксперименты. Возвращает метрики и то, что нужно для графиков и сохранения модели."""
    sessions = load_sessions(data)
    train, test = split(add_group(feature_table(sessions)))
    counts = {
        phase: part["label"].value_counts().to_dict()
        for phase, part in (("train", train), ("test", test))
    }
    log.info("Сессий: обучение %s, тест %s", counts["train"], counts["test"])

    grid = select_boosting(train, MODEL_FEATURES)
    best = {name: grid[0][name] for name in GRID}
    log.info("Гиперпараметры бустинга: %s", best)

    def raw_boosting() -> Any:
        return models.boosting(**best)

    def calibrated_boosting() -> Any:
        return CalibratedClassifierCV(raw_boosting(), method="isotonic", cv=models.FOLDS)

    boosting_raw, raw_model, _ = fit_and_evaluate(raw_boosting, train, test, MODEL_FEATURES)
    boosting, model, score = fit_and_evaluate(calibrated_boosting, train, test, MODEL_FEATURES)
    logreg, _, logreg_score = fit_and_evaluate(
        models.logistic_regression, train, test, MODEL_FEATURES
    )
    by_phase = {
        "rules": score_and_evaluate(models.rules_score, train, test),
        "threshold": score_and_evaluate(models.threshold_score, train, test),
        "logreg": logreg,
        "boosting": boosting,
        "boosting_not_calibrated": boosting_raw,
        "boosting_untuned": fit_and_evaluate(models.boosting, train, test, MODEL_FEATURES)[0],
        "boosting_with_pause": fit_and_evaluate(calibrated_boosting, train, test, FEATURES)[0],
        "logreg_with_pause": fit_and_evaluate(models.logistic_regression, train, test, FEATURES)[0],
        "boosting_logs_only": fit_and_evaluate(calibrated_boosting, train, test, LOG_FEATURES)[0],
        "logreg_logs_only": fit_and_evaluate(models.logistic_regression, train, test, LOG_FEATURES)[
            0
        ],
    }
    with_pause_model = raw_boosting().fit(train[list(FEATURES)], is_bot(train))
    results = {
        "data": counts,
        "features": list(MODEL_FEATURES),
        "selection": {
            "best": best,
            "logreg_unseen_type_log_loss": unseen_type_loss(
                models.logistic_regression, train, MODEL_FEATURES
            ),
            "grid": grid,
        },
        "by_phase": by_phase,
        "unseen_bot_type": unseen_bot_type(train, test, calibrated_boosting),
        "early_detection": early_detection(sessions, calibrated_boosting),
        "importance": shap_importance(raw_model, test, MODEL_FEATURES),
        "importance_with_pause": shap_importance(with_pause_model, test, FEATURES),
        "speed": measure_speed(sessions, model),
    }
    extras = {
        "model": model,
        "test": test,
        "scores": {
            "threshold": models.threshold_score(test),
            "logreg": logreg_score,
            "boosting": score,
        },
    }
    return results, extras


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/web_bot_detection_dataset"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore", message="X does not have valid feature names")

    results, extras = run(args.data)
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.models.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": extras["model"],
            "features": list(MODEL_FEATURES),
            "threshold": results["by_phase"]["boosting"]["threshold"],
            "sklearn_version": sklearn.__version__,
        },
        args.models / "base_model.joblib",
    )

    from bot_detector import plots  # noqa: PLC0415

    plots.save_all(results, extras, args.reports / "figures")
    for name, row in results["by_phase"].items():
        log.info(
            "%-24s recall %.3f  FPR %.3f  recall@FPR<=1%% %.3f  PR-AUC %.3f",
            name,
            row["recall"],
            row["fpr"],
            row["recall_at_fpr"],
            row["pr_auc"],
        )


if __name__ == "__main__":
    main()
