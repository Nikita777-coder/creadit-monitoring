"""Общие метрики Prometheus для кредитной модели.

И файл metrics.prom, и HTTP-экспортер читают один и тот же summary.json,
поэтому имена и значения не расходятся.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from prometheus_client import CollectorRegistry
from prometheus_client import write_to_textfile
from prometheus_client.core import GaugeMetricFamily


def summary_path() -> Path:
    env = os.environ.get("CREDIT_SUMMARY")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    if here.name == "src":
        return here.parent / "reports" / "summary.json"
    return here / "reports" / "summary.json"


def load_summary(path: Path | None = None) -> dict:
    target = path or summary_path()
    return json.loads(target.read_text(encoding="utf-8"))


def iter_metric_families(summary: dict):
    f1 = GaugeMetricFamily(
        "credit_model_f1",
        "Macro F1 модели CatBoost на credit-g",
        labels=["dataset"],
    )
    f1.add_metric(["reference"], summary["f1_macro_reference"])
    f1.add_metric(["current"], summary["f1_macro_current"])
    yield f1

    f1_bad = GaugeMetricFamily(
        "credit_model_f1_bad",
        "F1 класса bad (дефолт) модели CatBoost",
        labels=["dataset"],
    )
    f1_bad.add_metric(["reference"], summary["f1_bad_reference"])
    f1_bad.add_metric(["current"], summary["f1_bad_current"])
    yield f1_bad

    drop = GaugeMetricFamily(
        "credit_model_f1_drop",
        "Падение macro F1: reference минус current",
    )
    drop.add_metric([], summary["f1_macro_drop"])
    yield drop

    dataset_drift = GaugeMetricFamily(
        "credit_dataset_drift",
        "1, если доля дрейфующих колонок не ниже порога Evidently",
    )
    dataset_drift.add_metric([], 1 if summary["dataset_drift"] else 0)
    yield dataset_drift

    share = GaugeMetricFamily(
        "credit_drifted_columns_share",
        "Доля колонок, в которых Evidently нашел дрифт",
    )
    share.add_metric([], summary["drifted_columns_share"])
    yield share

    column_flag = GaugeMetricFamily(
        "credit_column_drift",
        "1, если Evidently обнаружил дрифт колонки",
        labels=["column"],
    )
    column_score = GaugeMetricFamily(
        "credit_column_drift_score",
        "Оценка дрифта колонки из Evidently",
        labels=["column"],
    )
    for column, item in summary["columns"].items():
        detected = item.get("drift_detected")
        score = item.get("drift_score")
        if detected is not None:
            column_flag.add_metric([column], 1 if detected else 0)
        if isinstance(score, (int, float)):
            column_score.add_metric([column], float(score))
    yield column_flag
    yield column_score

    bad_share = GaugeMetricFamily(
        "credit_target_bad_share",
        "Доля класса bad",
        labels=["dataset"],
    )
    bad_share.add_metric(["reference"], summary["bad_share_reference"])
    bad_share.add_metric(["current"], summary["bad_share_current"])
    yield bad_share

    selection = GaugeMetricFamily(
        "credit_fairness_selection_rate",
        "Доля одобрений (прогноз good) по полу",
        labels=["sex"],
    )
    for group in summary["fairness"]["groups"]:
        selection.add_metric([group["sex"]], group["selection_rate"])
    yield selection

    parity = GaugeMetricFamily(
        "credit_fairness_demographic_parity_difference",
        "selection_rate(male) минус selection_rate(female)",
    )
    parity.add_metric([], summary["fairness"]["demographic_parity_difference"])
    yield parity

    impact = GaugeMetricFamily(
        "credit_fairness_disparate_impact",
        "selection_rate(female) делить на selection_rate(male)",
    )
    impact.add_metric([], summary["fairness"]["disparate_impact"])
    yield impact

    opportunity = GaugeMetricFamily(
        "credit_fairness_equal_opportunity_difference",
        "TPR одобрения(male) минус TPR одобрения(female)",
    )
    opportunity.add_metric([], summary["fairness"]["equal_opportunity_difference"])
    yield opportunity

    ready = GaugeMetricFamily(
        "credit_model_metrics_up",
        "1, если summary.json прочитан",
    )
    ready.add_metric([], 1)
    yield ready


class CreditCollector:
    def __init__(self, path: Path | None = None):
        self.path = path or summary_path()

    def collect(self):
        if not self.path.exists():
            ready = GaugeMetricFamily(
                "credit_model_metrics_up",
                "1, если summary.json прочитан",
            )
            ready.add_metric([], 0)
            yield ready
            return
        summary = load_summary(self.path)
        yield from iter_metric_families(summary)


def write_metrics(summary: dict, path: Path) -> None:
    registry = CollectorRegistry()

    class _Once:
        def collect(self):
            yield from iter_metric_families(summary)

    registry.register(_Once())
    write_to_textfile(str(path), registry)
