"""Нагрузочный тест сервиса скоринга.

Запуск без интерфейса, по умолчанию на 60 секунд, результаты в reports/load/:
    make load USERS=50 DURATION=40s
Каждый пользователь шлёт сессию человека или бота: 2–20 страниц и до 600 событий мыши,
то есть запрос примерно того размера, который сервис получит от сенсора на сайте.
"""

import random
import time

from locust import FastHttpUser, between, task

MS = 1000


def session(bot: bool) -> dict[str, object]:
    now = time.time() - 600
    pages = random.randint(2, 20)
    gaps = [random.uniform(1, 3) if bot else random.uniform(3, 60) for _ in range(pages)]
    page_times = [now + sum(gaps[:i]) for i in range(pages)]
    events = random.randint(0, 600)
    t, x, y, mouse = now * MS, 500.0, 400.0, []
    for _ in range(events):
        t += 16 if bot else random.uniform(8, 120)
        x += 5 if bot else random.gauss(0, 8)
        y += 3 if bot else random.gauss(0, 8)
        mouse.append({"t": t, "x": x, "y": y})
    return {
        "session_id": f"load-{random.getrandbits(48):x}",
        "user_agent": "Mozilla/5.0 (load test)",
        "page_times": page_times,
        "mouse": mouse,
    }


class SiteVisitor(FastHttpUser):
    wait_time = between(0.05, 0.2)

    @task
    def score(self) -> None:
        self.client.post("/v1/score", json=session(bot=random.random() < 0.5))
