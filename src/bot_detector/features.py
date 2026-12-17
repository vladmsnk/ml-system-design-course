"""Признаки сессии по логам и по движениям мыши.

Признаки-утечки (User-Agent, адрес, размер окна, время сбора), длительность сессии
и медиану скорости мыши не считаем: причины в reports/eda.md и reports/modeling.md.
"""

import re
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pandas as pd

from bot_detector.dataset import MS, Session

STROKE_GAP_MS = 200  # пауза, которая разделяет два движения мыши
MIN_STROKE_POINTS = 5
MIN_STROKE_LENGTH = 50  # в пикселях
MIN_MOVES = 10  # если событий меньше, признаки мыши не считаем
MIN_GAPS_FOR_CV = 2
MINUTE_S = 60

LOG_FEATURES = ("pages", "gap_median", "gap_min", "gap_cv")
MOUSE_FEATURES = ("has_mouse", "speed_cv", "event_dt_cv", "pause_median", "straightness")
FEATURES = LOG_FEATURES + MOUSE_FEATURES

FEATURE_NAMES = {
    "pages": "Просмотров страниц",
    "gap_median": "Медиана паузы между страницами, с",
    "gap_min": "Минимальная пауза между страницами, с",
    "gap_cv": "Разброс пауз между страницами (CV)",
    "has_mouse": "Есть движения мыши",
    "speed_cv": "Разброс скорости мыши (CV)",
    "event_dt_cv": "Разброс интервалов между событиями мыши (CV)",
    "pause_median": "Медиана паузы между движениями, с",
    "straightness": "Прямолинейность движений",
}

BLACKLIST_RE = re.compile(
    r"bot|crawl|spider|scrap|curl|wget|python|java/|go-http|httpclient|headless|phantom|selenium",
    re.IGNORECASE,
)


def prefix(session: Session, pages: int) -> Session:
    """Начало сессии: всё, что произошло до запроса страницы с номером pages + 1."""
    if len(session.page_times) <= pages:
        return session
    cut = np.sort(session.page_times)[pages]
    return replace(
        session,
        page_times=session.page_times[session.page_times < cut],
        request_times=session.request_times[session.request_times < cut],
        mouse_t=session.mouse_t[session.mouse_t < cut * MS],
        mouse_x=session.mouse_x[session.mouse_t < cut * MS],
        mouse_y=session.mouse_y[session.mouse_t < cut * MS],
        click_t=session.click_t[session.click_t < cut * MS],
    )


def cv(values: np.ndarray) -> float:
    """Коэффициент вариации: стандартное отклонение, делённое на среднее."""
    mean = float(np.mean(values)) if len(values) else 0.0
    return float(np.std(values)) / mean if mean > 0 else float("nan")


def log_features(session: Session) -> dict[str, float]:
    gaps = np.diff(np.sort(session.page_times))
    return {
        "pages": float(len(session.page_times)),
        "gap_median": float(np.median(gaps)) if len(gaps) else float("nan"),
        "gap_min": float(np.min(gaps)) if len(gaps) else float("nan"),
        "gap_cv": cv(gaps) if len(gaps) >= MIN_GAPS_FOR_CV else float("nan"),
    }


def mouse_features(session: Session) -> dict[str, float]:
    features = dict.fromkeys(MOUSE_FEATURES, float("nan"))
    features["has_mouse"] = float(len(session.mouse_t) >= MIN_MOVES)
    if not features["has_mouse"]:
        return features

    order = np.argsort(session.mouse_t, kind="stable")
    t, x, y = session.mouse_t[order], session.mouse_x[order], session.mouse_y[order]
    dt, step = np.diff(t), np.hypot(np.diff(x), np.diff(y))
    moving = (dt > 0) & (dt <= STROKE_GAP_MS)
    pauses = dt[dt > STROKE_GAP_MS]
    bounds: np.ndarray = np.flatnonzero(dt > STROKE_GAP_MS) + 1
    straightness = []
    for start, end in zip(np.r_[0, bounds], np.r_[bounds, len(t)], strict=True):
        length = step[start : end - 1].sum()
        if end - start >= MIN_STROKE_POINTS and length >= MIN_STROKE_LENGTH:
            straightness.append(np.hypot(x[end - 1] - x[start], y[end - 1] - y[start]) / length)

    if moving.any():
        features["speed_cv"] = cv(step[moving] / dt[moving])
        features["event_dt_cv"] = cv(dt[moving])
    if len(pauses):
        features["pause_median"] = float(np.median(pauses)) / MS
    if straightness:
        features["straightness"] = float(np.median(straightness))
    return features


def session_features(session: Session) -> dict[str, float]:
    return {**log_features(session), **mouse_features(session)}


def max_requests_per_minute(session: Session) -> float:
    """Наибольшее число запросов (страницы и статика) в окне 60 секунд."""
    times = np.sort(session.request_times)
    if not len(times):
        return 0.0
    window_end = np.searchsorted(times, times + MINUTE_S, side="left")
    return float(np.max(window_end - np.arange(len(times))))


def user_agent_blacklisted(session: Session) -> bool:
    return BLACKLIST_RE.search(session.user_agent) is not None


def feature_table(sessions: Sequence[Session], pages: int | None = None) -> pd.DataFrame:
    """Таблица признаков: строка на сессию. pages задаёт, сколько первых страниц учитывать."""
    rows = []
    for session in sessions:
        part = session if pages is None else prefix(session, pages)
        rows.append(
            {
                "phase": session.phase,
                "session": session.session_id,
                "label": session.label,
                "is_bot": int(session.is_bot),
                **session_features(part),
                "requests_per_minute": max_requests_per_minute(part),
                "ua_blacklisted": float(user_agent_blacklisted(part)),
            }
        )
    return pd.DataFrame(rows)
