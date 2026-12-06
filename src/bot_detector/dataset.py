"""Чтение открытого Web Bot Detection Dataset: логи Apache, метки и события мыши.

Формат и его дефекты описаны в reports/eda.md. На выходе размеченные сессии:
время просмотров страниц и события мыши на общей шкале времени.
"""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SESSION_GAP_S = 30 * 60  # после такой паузы начинается новый визит
MS = 1000
TRUNCATED = 10**9  # часть времён мыши записана без старших разрядов: остаток от 10^9 мс
FULL_TIME = 10**12  # время в миллисекундах с 1970 года больше этого числа

HUMAN = "human"
PHASES = ("phase1", "phase2")

LOG_RE = re.compile(r'^\S+ \S+ \[([^\]]+)\] "([^"]*)" (\d{3}) \S+ "([^"]*)" (\S+) "([^"]*)"\s*$')
LOG_COLUMNS = ["phase", "time", "request", "status", "referrer", "sid", "user_agent"]
MOVE_RE = re.compile(r"m\((-?\d+),(-?\d+)\)")
PAIR_RE = re.compile(r"\[(-?\d+),(-?\d+)\]")


@dataclass(frozen=True)
class Session:
    """Один визит. Времена запросов в секундах, события мыши в миллисекундах с 1970 года."""

    phase: str
    session_id: str
    label: str
    user_agent: str
    page_times: np.ndarray  # просмотры страниц
    request_times: np.ndarray  # страницы и статика, без служебной отправки движений мыши
    mouse_t: np.ndarray
    mouse_x: np.ndarray
    mouse_y: np.ndarray
    click_t: np.ndarray

    @property
    def is_bot(self) -> bool:
        return self.label != HUMAN


@dataclass(frozen=True)
class Mouse:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    click_t: np.ndarray


NO_MOUSE = Mouse(np.array([]), np.array([]), np.array([]), np.array([]))


def request_kind(path: str) -> str:
    """Тип запроса по пути: page, static, beacon (отправка движений мыши) или other."""
    path = path.split("?", 1)[0]
    if path.startswith("/storage/"):
        return "beacon"
    if path == "/" or path.endswith(".php"):
        return "page"
    if path.endswith((".css", ".js", ".ico", ".png", ".jpg", ".gif")):
        return "static"
    return "other"


def parse_log_line(line: str) -> tuple[str, ...] | None:
    """Поля строки лога: время, запрос, код, referrer, session ID, User-Agent."""
    match = LOG_RE.match(line)
    return None if match is None else match.groups()


def read_logs(data: Path) -> pd.DataFrame:
    """Все разобранные строки логов с номером визита и идентификатором сессии."""
    rows = []
    for path in sorted(data.glob("phase*/data/web_logs/*/*.log")):
        phase = path.parts[-5]
        with path.open(encoding="utf-8", errors="replace") as file:
            for line in file:
                fields = parse_log_line(line)
                if fields is not None:
                    rows.append((phase, *fields))
    requests = pd.DataFrame(rows, columns=LOG_COLUMNS)
    stamps = pd.to_datetime(requests["time"], format="%d/%b/%Y:%H:%M:%S %z", utc=True)
    requests["ts"] = (stamps - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    requests["kind"] = requests["request"].str.split(" ").str[1].fillna("").map(request_kind)
    requests = requests.sort_values(["phase", "sid", "ts"], kind="stable").reset_index(drop=True)
    by_sid = requests.groupby(["phase", "sid"])["ts"]
    requests["visit"] = (
        (by_sid.diff() > SESSION_GAP_S).groupby([requests["phase"], requests["sid"]]).cumsum()
    )
    # В фазе 2 метка стоит у визита: к session ID добавлен его номер
    requests["session"] = requests["sid"].where(
        requests["phase"] == "phase1", requests["sid"] + "_" + requests["visit"].astype(str)
    )
    return requests


def read_labels(data: Path) -> dict[tuple[str, str], str]:
    """Метки сессий: (фаза, сессия) -> human, moderate_bot или advanced_bot."""
    labels = {}
    for path in sorted(data.glob("phase*/annotations/*/*")):
        for line in path.read_text().splitlines():
            if line.strip():
                session, label = line.split()
                labels[path.parts[-4], session] = label
    return labels


def restore_times(times: np.ndarray, anchor_ms: float) -> np.ndarray:
    """Возвращает обрезанным временам старшие разряды.

    Полные времена оставляем как есть. Обрезанным берём разряды у соседнего полного
    времени, а если полных нет, то у начала сессии по логам (anchor_ms).
    """
    times = np.asarray(times, dtype=np.int64)
    full = times >= FULL_TIME
    if full.all():
        return times
    neighbours = pd.Series(np.where(full, times // TRUNCATED, np.nan)).ffill().bfill()
    prefix: np.ndarray = neighbours.fillna(anchor_ms // TRUNCATED).to_numpy().astype(np.int64)
    restored = prefix * TRUNCATED + times % TRUNCATED
    # Сессия могла перейти через границу 10^9 мс
    restored[restored < anchor_ms - TRUNCATED / 2] += TRUNCATED
    result: np.ndarray = np.where(full, times, restored)
    return result


def split_times(text: str) -> np.ndarray:
    times: np.ndarray = np.array([int(value) for value in text.split(",") if value], dtype=np.int64)
    return times


def read_mouse_phase1(data: Path, starts_ms: dict[str, float]) -> dict[str, Mouse]:
    """Фаза 1: один файл на сессию. Время есть только у движений.

    Клику ставим время предыдущего движения.
    """
    result = {}
    for path in sorted(data.glob("phase1/data/mouse_movements/*/*/mouse_movements.json")):
        record = json.loads(path.read_text())
        sid = record["session_id"]
        if sid not in starts_ms:
            continue
        times = restore_times(split_times(record["mousemove_times"]), starts_ms[sid])
        xy = np.array(PAIR_RE.findall(record["mousemove_total_behaviour"]), dtype=float)
        size = min(len(times), len(xy))
        tokens = record["total_behaviour"].strip("[]").split("][")
        moves_before: np.ndarray = np.cumsum([token.startswith("m(") for token in tokens])
        clicks = [n for token, n in zip(tokens, moves_before, strict=True) if token[0] == "c"]
        click_t = times[np.clip(np.array(clicks, dtype=int) - 1, 0, size - 1)] if size else times
        result[sid] = Mouse(times[:size], xy[:size, 0], xy[:size, 1], click_t)
    return result


def phase2_records(data: Path) -> Iterator[dict[str, str]]:
    for path in sorted(data.glob("phase2/data/mouse_movements/*/*.json")):
        with path.open() as file:
            for line in file:
                yield json.loads(line)


def read_mouse_phase2(data: Path, starts_ms: dict[str, float]) -> dict[str, Mouse]:
    """Фаза 2: одна запись на session ID, время есть у каждого события."""
    result = {}
    for record in phase2_records(data):
        sid = record["session_id"]
        if sid not in starts_ms:
            continue
        tokens = record["mousemove_total_behaviour"].strip("[]").split("][")
        times = restore_times(split_times(record["mousemove_times"]), starts_ms[sid])
        size = min(len(times), len(tokens))
        tokens, times = tokens[:size], times[:size]
        is_move = np.array([token.startswith("m(") for token in tokens], dtype=bool)
        is_click = np.array([token[:1] == "c" for token in tokens], dtype=bool)
        xy = np.array(MOVE_RE.findall("".join(np.array(tokens)[is_move])), dtype=float)
        xy = xy.reshape(-1, 2)
        result[sid] = Mouse(times[is_move], xy[:, 0], xy[:, 1], times[is_click])
    return result


def load_sessions(data: Path) -> list[Session]:
    """Размеченные сессии датасета."""
    requests = read_logs(data)
    labels = read_labels(data)
    keys = pd.Series(list(zip(requests["phase"], requests["session"], strict=True)))
    labeled = requests[keys.isin(set(labels)).to_numpy()]
    starts_ms = {
        phase: (part.groupby("sid")["ts"].min() * MS).to_dict()
        for phase, part in labeled.groupby("phase")
    }
    mouse = {
        "phase1": read_mouse_phase1(data, starts_ms.get("phase1", {})),
        "phase2": read_mouse_phase2(data, starts_ms.get("phase2", {})),
    }

    sessions = []
    for (phase, sid), visits in labeled.groupby(["phase", "sid"]):
        record = mouse[phase].get(sid, NO_MOUSE)
        bounds = visits.groupby("visit")["ts"].agg(["min", "max"]) * MS
        # События мыши относим к визиту, к которому они ближе по времени
        cuts = (bounds["max"].to_numpy()[:-1] + bounds["min"].to_numpy()[1:]) / 2
        move_visit = np.searchsorted(cuts, record.t)
        click_visit = np.searchsorted(cuts, record.click_t)
        for number, (_, visit) in enumerate(visits.groupby("visit")):
            session = str(visit["session"].iloc[0])
            if (phase, session) not in labels:
                continue
            moves = move_visit == number
            sessions.append(
                Session(
                    phase=str(phase),
                    session_id=session,
                    label=labels[phase, session],
                    user_agent=str(visit["user_agent"].iloc[0]),
                    page_times=visit.loc[visit["kind"] == "page", "ts"].to_numpy(dtype=float),
                    request_times=visit.loc[visit["kind"] != "beacon", "ts"].to_numpy(dtype=float),
                    mouse_t=record.t[moves],
                    mouse_x=record.x[moves],
                    mouse_y=record.y[moves],
                    click_t=record.click_t[click_visit == number],
                )
            )
    return sessions
