from collections.abc import Iterator
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from bot_detector import demo_model, service

HUMAN_SESSION = {
    "session_id": "s1",
    "user_agent": "Mozilla/5.0",
    "page_times": [1_700_000_000.0, 1_700_000_030.0, 1_700_000_095.0],
    "mouse": [
        {"t": 1_700_000_000_000.0 + i * (10 + i % 7 * 13), "x": 100 + i * 3 % 17, "y": 50 + i % 11}
        for i in range(40)
    ],
}


@pytest.fixture(scope="module")
def model_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("models") / "model.joblib"
    joblib.dump(demo_model.build(), path)
    return path


@pytest.fixture
def client(model_file: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    with TestClient(service.app) as test_client:
        yield test_client


def test_health_and_ready(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready").json()
    assert ready["status"] == "ready"
    assert "gap_median" in ready["features"]


def test_score_returns_probability_and_action(client: TestClient) -> None:
    response = client.post("/v1/score", json=HUMAN_SESSION)
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == "s1"
    assert 0 <= body["bot_probability"] <= 1
    assert body["action"] in {"allow", "challenge", "block"}


def test_session_without_mouse_is_scored(client: TestClient) -> None:
    payload = {**HUMAN_SESSION, "mouse": []}
    assert client.post("/v1/score", json=payload).status_code == 200


def test_empty_session_is_rejected(client: TestClient) -> None:
    assert client.post("/v1/score", json={**HUMAN_SESSION, "page_times": []}).status_code == 422


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_times_are_rejected(client: TestClient, value: str) -> None:
    body = f'{{"session_id": "s1", "page_times": [1700000000, {value}]}}'
    response = client.post("/v1/score", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_bot_scores_above_human(client: TestClient) -> None:
    """Признаки доходят до модели в нужном порядке: ровный бот получает скор выше человека."""
    bot = {
        "session_id": "bot",
        "page_times": [1_700_000_000.0 + i * 1.5 for i in range(15)],
        "mouse": [
            {"t": 1_700_000_000_000.0 + i * 16, "x": 500.0 + 5 * i, "y": 400.0 + 3 * i}
            for i in range(300)
        ],
    }
    bot_score = client.post("/v1/score", json=bot).json()["bot_probability"]
    human_score = client.post("/v1/score", json=HUMAN_SESSION).json()["bot_probability"]
    assert bot_score > human_score


def test_not_ready_without_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(service.app) as test_client:
        assert test_client.get("/health").status_code == 200
        assert test_client.get("/ready").status_code == 503
        assert test_client.post("/v1/score", json=HUMAN_SESSION).status_code == 503


@pytest.mark.parametrize(
    ("probability", "action"), [(0.1, "allow"), (0.3, "challenge"), (0.9, "block")]
)
def test_action_thresholds(probability: float, action: str) -> None:
    scorer = service.Scorer(model=None, features=[], threshold=0.5)
    assert scorer.action(probability) == action


def test_session_without_mouse_is_never_blocked() -> None:
    scorer = service.Scorer(model=None, features=[], threshold=0.5)
    assert scorer.action(0.99, has_mouse=False) == "challenge"
    assert scorer.action(0.99, has_mouse=True) == "block"


def test_response_reports_missing_mouse(client: TestClient) -> None:
    body = client.post("/v1/score", json={**HUMAN_SESSION, "mouse": []}).json()
    assert body["has_mouse"] is False
    assert body["action"] != "block"


def test_model_from_other_sklearn_version_is_not_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "old.joblib"
    joblib.dump({**demo_model.build(), "sklearn_version": "0.0.1"}, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(service.app) as test_client:
        response = test_client.get("/ready")
        assert response.status_code == 503
        assert "0.0.1" in response.json()["detail"]
