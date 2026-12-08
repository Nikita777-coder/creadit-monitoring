"""HTTP-экспортер /metrics для Prometheus.

На каждом scrape заново читает reports/summary.json, поэтому повторный
запуск credit_monitor.py обновляет F1 без перезапуска сервера.
"""

from __future__ import annotations

import os
import time

from prometheus_client import REGISTRY
from prometheus_client import start_http_server

from prometheus_export import CreditCollector
from prometheus_export import summary_path


def main() -> None:
    path = summary_path()
    REGISTRY.register(CreditCollector(path))
    port = int(os.environ.get("METRICS_PORT", "8000"))
    start_http_server(port, addr="0.0.0.0")
    print(f"Prometheus metrics: http://127.0.0.1:{port}/metrics")
    print(f"Источник: {path}")
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
