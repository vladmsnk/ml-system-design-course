"""HTTP-сервис скоринга: по событиям сессии возвращает вероятность бота и действие.

Запуск: make serve (или uvicorn bot_detector.service:app). Модель берётся из файла,
который сохраняет make train: models/base_model.joblib. Путь меняет MODEL_PATH.

В схеме из раздела 4 дизайн-документа этот сервис считает скор асинхронно,
а прокси перед сайтом читает только готовое решение.
"""

import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, FiniteFloat

from bot_detector.dataset import Session
from bot_detector.features import session_features

log = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path("models/base_model.joblib")
CHALLENGE_SHARE = 0.5  # невидимая проверка начинается с половины порога блокировки
MAX_EVENTS = 50_000  # больше событий в одной сессии не принимаем

Action = Literal["allow", "challenge", "block"]


@dataclass(frozen=True)
class Scorer:
    """Модель и то, что сохранено вместе с ней: порядок признаков и порог."""

    model: Any
    features: list[str]
    threshold: float

    def score(self, session: Session) -> tuple[float, bool]:
        """Вероятность бота и флаг, были ли в сессии движения мыши."""
        features = session_features(session)
        row = pd.DataFrame([features])[self.features]
        return float(self.model.predict_proba(row)[0, 1]), bool(features["has_mouse"])

    def action(self, probability: float, *, has_mouse: bool = True) -> Action:
        """Сессию без мыши не блокируем, самое строгое для неё это проверка.

        В обучающих данных у всех сессий была мышь, поэтому скор без неё ничего не значит,
        а человек без мыши не должен попадать под блок (раздел 1.2 дизайн-документа).
        """
        if probability > self.threshold and has_mouse:
            return "block"
        if probability > self.threshold * CHALLENGE_SHARE:
            return "challenge"
        return "allow"


class MouseEvent(BaseModel):
    t: FiniteFloat = Field(description="время в миллисекундах с 1970 года")
    x: FiniteFloat
    y: FiniteFloat


class ScoreRequest(BaseModel):
    """События одной сессии. NaN и Infinity не принимаем: с ними признаки получаются пустыми."""

    session_id: str = Field(min_length=1, max_length=128)
    user_agent: str = Field(default="", max_length=1024)
    page_times: list[FiniteFloat] = Field(
        min_length=1, max_length=MAX_EVENTS, description="просмотры страниц, секунды с 1970 года"
    )
    request_times: list[FiniteFloat] | None = Field(
        default=None, max_length=MAX_EVENTS, description="все запросы; по умолчанию page_times"
    )
    mouse: list[MouseEvent] = Field(default_factory=list, max_length=MAX_EVENTS)
    clicks: list[FiniteFloat] = Field(
        default_factory=list, max_length=MAX_EVENTS, description="клики, миллисекунды с 1970 года"
    )

    def to_session(self) -> Session:
        return Session(
            phase="online",
            session_id=self.session_id,
            label="unknown",
            user_agent=self.user_agent,
            page_times=np.array(self.page_times, dtype=float),
            request_times=np.array(
                self.page_times if self.request_times is None else self.request_times, dtype=float
            ),
            mouse_t=np.array([event.t for event in self.mouse], dtype=float),
            mouse_x=np.array([event.x for event in self.mouse], dtype=float),
            mouse_y=np.array([event.y for event in self.mouse], dtype=float),
            click_t=np.array(self.clicks, dtype=float),
        )


class ScoreResponse(BaseModel):
    session_id: str
    bot_probability: float
    action: Action
    has_mouse: bool
    threshold: float
    latency_ms: float


def model_path() -> Path:
    return Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


def load_scorer(path: Path) -> tuple[Scorer | None, str]:
    """Модель и пустая строка, либо None и причина, по которой сервис не готов.

    Файл joblib читаем только той версией scikit-learn, на которой модель обучили:
    в другой версии он может загрузиться, но предсказывать иначе.
    """
    if not path.exists():
        return None, f"model file not found: {path}"
    bundle = joblib.load(path)
    trained_with = bundle.get("sklearn_version")
    if trained_with is None:
        log.warning("В файле модели нет версии scikit-learn, проверить совместимость нельзя")
    elif trained_with != sklearn.__version__:
        return None, (
            f"model was trained with scikit-learn {trained_with}, "
            f"the service has {sklearn.__version__}"
        )
    return Scorer(bundle["model"], list(bundle["features"]), float(bundle["threshold"])), ""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.scorer, app.state.not_ready_reason = load_scorer(model_path())
    if app.state.scorer is None:
        log.error("Сервис не готов: %s", app.state.not_ready_reason)
    yield


app = FastAPI(title="Bot Detector", version="0.1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
    """Ответ 422 без присланных значений: в них может быть NaN, а сессия весит мегабайты."""
    details = [{"loc": item["loc"], "msg": item["msg"]} for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


def scorer() -> Scorer:
    loaded: Scorer | None = app.state.scorer
    if loaded is None:
        raise HTTPException(status_code=503, detail=app.state.not_ready_reason)
    return loaded


@app.get("/health")
def health() -> dict[str, str]:
    """Процесс жив. Модель не проверяем: для этого /ready."""
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, Any]:
    """Готов принимать запросы: модель загружена."""
    loaded = scorer()
    return {"status": "ready", "features": loaded.features, "threshold": loaded.threshold}


@app.post("/v1/score")
def score(request: ScoreRequest) -> ScoreResponse:
    """Скор одной сессии. Синхронный обработчик: FastAPI выполнит его в пуле потоков."""
    loaded = scorer()
    start = time.perf_counter()
    probability, has_mouse = loaded.score(request.to_session())
    return ScoreResponse(
        session_id=request.session_id,
        bot_probability=probability,
        action=loaded.action(probability, has_mouse=has_mouse),
        has_mouse=has_mouse,
        threshold=loaded.threshold,
        latency_ms=(time.perf_counter() - start) * 1000,
    )
