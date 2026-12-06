import numpy as np
import pytest

from bot_detector.dataset import Session, parse_log_line, request_kind, restore_times
from bot_detector.features import (
    MIN_MOVES,
    feature_table,
    max_requests_per_minute,
    mouse_features,
    prefix,
    session_features,
)

LOG_LINE = (
    '- - [29/Oct/2019:13:30:01 +0200] "GET /index.php?id=4 HTTP/1.1" 200 5120 '
    '"http://example.org/" abc123 "Mozilla/5.0 (X11; Linux x86_64)"'
)


def make_session(pages: list[float], mouse_t: list[float], label: str = "human") -> Session:
    steps: np.ndarray = np.arange(len(mouse_t), dtype=float)
    return Session(
        phase="phase1",
        session_id="abc123",
        label=label,
        user_agent="Mozilla/5.0",
        page_times=np.array(pages, dtype=float),
        request_times=np.array(pages, dtype=float),
        mouse_t=np.array(mouse_t, dtype=float),
        mouse_x=steps * 3,
        mouse_y=steps * 4,
        click_t=np.array([], dtype=float),
    )


def test_log_line_is_parsed() -> None:
    fields = parse_log_line(LOG_LINE)
    assert fields is not None
    assert fields[1] == "GET /index.php?id=4 HTTP/1.1"
    assert fields[4] == "abc123"
    assert parse_log_line("not a log line") is None


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("/", "page"),
        ("/index.php?id=4", "page"),
        ("/storage/store_mousemv_db.php", "beacon"),
        ("/css/main.css", "static"),
        ("/robots.txt", "other"),
    ],
)
def test_request_kind(path: str, kind: str) -> None:
    assert request_kind(path) == kind


def test_truncated_times_are_restored() -> None:
    start_ms = 1_572_616_752_000
    restored = restore_times(np.array([616_752_013, 616_752_022]), start_ms)
    assert restored.tolist() == [1_572_616_752_013, 1_572_616_752_022]


def test_constant_speed_gives_zero_spread() -> None:
    session = make_session([0, 10, 30], [float(t) for t in range(0, 1000, 20)])
    features = session_features(session)
    assert features["pages"] == 3
    assert features["gap_median"] == 15
    assert features["gap_min"] == 10
    assert features["event_dt_cv"] == pytest.approx(0)
    assert features["speed_cv"] == pytest.approx(0)
    assert features["straightness"] == pytest.approx(1)


def test_session_without_mouse_has_flag_and_no_mouse_features() -> None:
    features = mouse_features(make_session([0, 10], [float(t) for t in range(MIN_MOVES - 1)]))
    assert features["has_mouse"] == 0
    assert np.isnan(features["event_dt_cv"])


def test_prefix_keeps_only_events_before_the_next_page() -> None:
    session = make_session([0, 10, 30], [1000.0, 9000.0, 11000.0, 31000.0])
    start = prefix(session, 1)
    assert start.page_times.tolist() == [0]
    assert start.mouse_t.tolist() == [1000.0, 9000.0]
    assert prefix(session, 5) is session


def test_requests_per_minute_uses_sliding_window() -> None:
    session = make_session([0, 10, 59, 61, 200], [])
    assert max_requests_per_minute(session) == 3


def test_feature_table_has_one_row_per_session() -> None:
    table = feature_table([make_session([0, 10], []), make_session([0, 5], [], "advanced_bot")])
    assert table["is_bot"].tolist() == [0, 1]
