"""Графики к отчёту reports/modeling.md."""

from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

from bot_detector.features import FEATURE_NAMES

CLASSES = {"human": "Люди", "moderate_bot": "Moderate-боты", "advanced_bot": "Advanced-боты"}
COLORS = {"human": "#2a78d6", "moderate_bot": "#eb6834", "advanced_bot": "#1baf7a"}
ACCENT, INK, MUTED, GRID, SURFACE = "#6250d6", "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "text.color": INK,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": MUTED,
    "axes.edgecolor": "#c3c2b7",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
}


def scores_figure(results: dict[str, Any], extras: dict[str, Any], path: Path) -> None:
    """Скоры сессий фазы 2 и порог, выбранный на фазе 1. Точка это сессия."""
    panels = {
        "threshold": "Порог по одному признаку",
        "logreg": "Логистическая регрессия",
        "boosting": "Градиентный бустинг",
    }
    labels = extras["test"]["label"].to_numpy()
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (name, title) in zip(axes, panels.items(), strict=True):
        row = results["by_phase"][name]
        # У бейзлайна скор это признак со знаком минус: показываем сам признак
        sign = -1 if name == "threshold" else 1
        values, threshold = sign * extras["scores"][name], sign * row["threshold"]
        low, high = (0, 2.4) if name == "threshold" else (-0.03, 1.03)
        bot_side = (low, threshold) if name == "threshold" else (threshold, high)
        ax.axvspan(*bot_side, color=GRID, alpha=0.6, linewidth=0)
        ax.axvline(threshold, color=INK, linewidth=1.2)
        for position, label in enumerate(CLASSES):
            points = values[labels == label]
            jitter = rng.uniform(-0.26, 0.26, len(points))
            ax.scatter(
                points, position + jitter, s=14, color=COLORS[label], alpha=0.6, linewidths=0
            )
        ax.set_xlim(low, high)
        ax.set_ylim(len(CLASSES) - 0.45, -0.6)
        ax.set_yticks(range(len(CLASSES)), list(CLASSES.values()))
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
        ax.set_xlabel(
            "Разброс интервалов между событиями мыши (CV)"
            if name == "threshold"
            else "Вероятность того, что это бот"
        )
        ax.text(
            0.5,
            -0.34,
            f"Ложных срабатываний: {row['false_positives']} из {row['humans']}",
            transform=ax.transAxes,
            ha="center",
            color=INK,
            fontsize=9.5,
        )
    fig.text(
        0.125,
        1.0,
        "Серая зона: сессию считаем ботом. Порог выбран на фазе 1 так, чтобы FPR был не больше 1%.",
        color=MUTED,
        fontsize=9.5,
    )
    fig.savefig(path)
    plt.close(fig)


def importance_figure(results: dict[str, Any], path: Path) -> None:
    """Средний модуль SHAP на фазе 2: до и после удаления медианы паузы."""
    panels = {
        "importance_with_pause": "Все признаки из дизайн-документа",
        "importance": "Итоговый набор, без медианы паузы",
    }
    order = list(results["importance_with_pause"])[::-1]
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 6.4), sharex=True, gridspec_kw={"hspace": 0.32})
    for ax, (key, title) in zip(axes, panels.items(), strict=True):
        names = [name for name in order if name in results[key]]
        values = [results[key][name] for name in names]
        bars = ax.barh(range(len(names)), values, height=0.55, color=ACCENT)
        ax.bar_label(bars, fmt="%.2f", padding=3, color=INK, fontsize=9)
        ax.set_yticks(range(len(names)), [FEATURE_NAMES[name] for name in names])
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
        ax.set_xlim(0, max(results["importance"].values()) * 1.12)
    axes[-1].set_xlabel("Средний |SHAP| на фазе 2")
    fig.savefig(path)
    plt.close(fig)


def save_all(results: dict[str, Any], extras: dict[str, Any], figures: Path) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        scores_figure(results, extras, figures / "07_scores.png")
        importance_figure(results, figures / "08_importance.png")
