"""Мониторинг кредитной модели на credit-g.

01 датасет OpenML credit-g
02 CatBoost
03 сдвиг age на +5 лет и доли класса bad до 55%
04 отчёт Evidently и поиск дрифта
05 fairness по полу
06 macro F1 в Prometheus и алерты
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.datasets import fetch_openml
from sklearn.metrics import f1_score
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split

os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("ITERATIVE_DO_NOT_TRACK", "1")

from prometheus_export import write_metrics

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
ALERT_RULES = ROOT / "prometheus" / "alert_rules.yml"

SEED = 42
TEST_SIZE = 0.2
AGE_SHIFT = 5.0
BAD_SHARE = 0.55
F1_SLA = 0.60
F1_DROP_SLA = 0.05

NUMERIC_COLUMNS = {
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
}


def step(number: str, title: str) -> None:
    print(f"\n{number}  {title}")
    print("-" * 60)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def assert_alert_rules() -> None:
    text = ALERT_RULES.read_text(encoding="utf-8")
    low = f'credit_model_f1{{dataset="current"}} < {F1_SLA:.2f}'
    drop = f"credit_model_f1_drop > {F1_DROP_SLA:.2f}"
    if low not in text or drop not in text:
        raise SystemExit(
            "Пороги в prometheus/alert_rules.yml не совпадают с F1_SLA и F1_DROP_SLA."
        )


def to_sex(value: object) -> str:
    text = str(value).strip().lower()
    if text.startswith("female"):
        return "female"
    if text.startswith("male"):
        return "male"
    raise ValueError(f"Не удалось извлечь пол из personal_status={value!r}")


def load_credit() -> pd.DataFrame:
    bunch = fetch_openml(
        "credit-g",
        version=1,
        as_frame=True,
        parser="auto",
        data_home=str(ROOT / ".data"),
    )
    frame = bunch.frame.copy()
    if "class" not in frame.columns:
        frame["class"] = bunch.target
    missing = {"class", "age", "personal_status"} - set(frame.columns)
    if missing:
        raise SystemExit(f"В credit-g нет колонок {sorted(missing)}")

    labels = set(frame["class"].astype(str).unique())
    if labels != {"good", "bad"}:
        raise SystemExit(f"Ожидались классы good/bad, получены {sorted(labels)}")

    for column in frame.columns:
        if isinstance(frame[column].dtype, pd.CategoricalDtype) or frame[column].dtype == object:
            frame[column] = frame[column].astype(str)
    for column in NUMERIC_COLUMNS:
        if column in frame.columns:
            frame[column] = frame[column].astype(float)

    frame["sex"] = frame["personal_status"].map(to_sex)
    return frame


def feature_columns(frame: pd.DataFrame) -> list[str]:
    skipped = {"class", "sex"}
    return [column for column in frame.columns if column not in skipped]


def train_model(frame: pd.DataFrame):
    features = feature_columns(frame)
    x = frame[features]
    y = (frame["class"] == "bad").astype(int)
    sex = frame["sex"]
    x_train, x_test, y_train, y_test, sex_train, sex_test = train_test_split(
        x,
        y,
        sex,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )
    categorical = [column for column in features if column not in NUMERIC_COLUMNS]
    model = CatBoostClassifier(
        iterations=200,
        learning_rate=0.1,
        depth=6,
        loss_function="Logloss",
        auto_class_weights="Balanced",
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x_train, y_train, cat_features=categorical)
    return model, x_train, x_test, y_train, y_test, sex_test, categorical


def binary_scores(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    precision, recall, f1_bad, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        pos_label=1,
        zero_division=0,
    )
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_bad": float(f1_bad),
        "precision_bad": float(precision),
        "recall_bad": float(recall),
    }


def simulate_drift(reference: pd.DataFrame) -> pd.DataFrame:
    """Тот же тестовый батч: age += 5 и доля bad доведена до BAD_SHARE.

    Долю меняем переразметкой части good в bad. Так в данных остаются ровно
    два заданных сдвига: возраст и распределение целевого класса.
    """
    current = reference.copy()
    current["age"] = current["age"].astype(float) + AGE_SHIFT
    target_bad = int(round(len(current) * BAD_SHARE))
    bad_now = int((current["class"] == "bad").sum())
    need = target_bad - bad_now
    if need <= 0:
        raise SystemExit("Целевая доля bad не выше текущей, сдвиг классов не задан.")
    good_index = current.index[current["class"] == "good"].to_numpy()
    flip = np.random.default_rng(SEED).choice(good_index, size=need, replace=False)
    current.loc[flip, "class"] = "bad"
    return current


def labels_from_class(classes: pd.Series) -> pd.Series:
    return (classes == "bad").astype(int)


def run_evidently(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    from evidently import DataDefinition
    from evidently import Dataset
    from evidently import Report
    from evidently.presets import DataDriftPreset

    numeric = [column for column in reference.columns if column in NUMERIC_COLUMNS]
    categorical = [column for column in reference.columns if column not in numeric]
    definition = DataDefinition(numerical_columns=numeric, categorical_columns=categorical)
    report = Report([DataDriftPreset()], include_tests=True)
    snapshot = report.run(
        Dataset.from_pandas(current, data_definition=definition),
        Dataset.from_pandas(reference, data_definition=definition),
    )
    html_path = REPORTS / "drift_report.html"
    json_path = REPORTS / "drift_report.json"
    snapshot.save_html(str(html_path))
    snapshot.save_json(str(json_path))
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    parsed = parse_drift(payload)
    parsed["html"] = str(html_path.relative_to(ROOT))
    parsed["json"] = str(json_path.relative_to(ROOT))
    return parsed


def parse_drift(payload: dict) -> dict:
    columns: dict[str, dict] = {}
    dataset_count = None
    dataset_share = None
    drift_share_threshold = 0.5

    for metric in payload.get("metrics", []):
        config = metric.get("config") or {}
        value = metric.get("value")
        column = config.get("column")
        if column is not None and isinstance(value, (int, float)):
            columns[str(column)] = {
                "drift_score": float(value),
                "method": config.get("method"),
                "threshold": config.get("threshold"),
                "drift_detected": None,
            }
        if isinstance(value, dict) and {"count", "share"} <= set(value) and "drift_share" in config:
            dataset_count = int(value["count"])
            dataset_share = float(value["share"])
            drift_share_threshold = float(config["drift_share"])

    score_re = re.compile(r"Drift score is ([0-9.]+)")
    method_re = re.compile(r"drift detection method is ([^.]+)")
    threshold_re = re.compile(r"drift threshold is ([0-9.]+)")
    for test in payload.get("tests", []):
        name = str(test.get("name", ""))
        prefix = "Value Drift for column "
        if not name.startswith(prefix):
            continue
        column = name[len(prefix) :]
        item = columns.setdefault(column, {})
        status = str(test.get("status", ""))
        item["drift_detected"] = status == "FAIL"
        item["status"] = status
        description = str(test.get("description", ""))
        item["description"] = description
        score_match = score_re.search(description)
        method_match = method_re.search(description)
        threshold_match = threshold_re.search(description)
        if score_match and "drift_score" not in item:
            item["drift_score"] = float(score_match.group(1))
        if method_match and not item.get("method"):
            item["method"] = method_match.group(1).strip()
        if threshold_match and item.get("threshold") is None:
            item["threshold"] = float(threshold_match.group(1))

    if dataset_share is None:
        detected = [item for item in columns.values() if item.get("drift_detected")]
        dataset_count = len(detected)
        dataset_share = (len(detected) / len(columns)) if columns else 0.0

    return {
        "columns": columns,
        "drifted_columns_count": dataset_count,
        "drifted_columns_share": dataset_share,
        "drift_share_threshold": drift_share_threshold,
        "dataset_drift": bool(dataset_share >= drift_share_threshold),
    }


def fairness_by_sex(y_true: pd.Series, y_pred: np.ndarray, sex: pd.Series) -> dict:
    """Одобрение кредита — прогноз good. Пол извлечён из personal_status."""
    frame = pd.DataFrame(
        {
            "y_true": np.where(y_true.to_numpy() == 1, "bad", "good"),
            "y_pred": np.where(y_pred.astype(int) == 1, "bad", "good"),
            "sex": sex.to_numpy(),
        }
    )
    groups = []
    for name, part in frame.groupby("sex", sort=True):
        true_good = part["y_true"].eq("good")
        pred_good = part["y_pred"].eq("good")
        tp = int((true_good & pred_good).sum())
        fn = int((true_good & ~pred_good).sum())
        fp = int((~true_good & pred_good).sum())
        tn = int((~true_good & ~pred_good).sum())
        tpr = tp / (tp + fn) if (tp + fn) else float("nan")
        fpr = fp / (fp + tn) if (fp + tn) else float("nan")
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        f1 = (
            2 * precision * tpr / (precision + tpr)
            if precision == precision and tpr == tpr and (precision + tpr)
            else float("nan")
        )
        groups.append(
            {
                "sex": str(name),
                "n": int(len(part)),
                "base_rate_good": float(true_good.mean()),
                "selection_rate": float(pred_good.mean()),
                "tpr_good": float(tpr),
                "fpr_good": float(fpr),
                "precision_good": float(precision),
                "f1_good": float(f1),
            }
        )

    by_sex = {row["sex"]: row for row in groups}
    male = by_sex["male"]
    female = by_sex["female"]
    parity = male["selection_rate"] - female["selection_rate"]
    impact = female["selection_rate"] / male["selection_rate"]
    opportunity = male["tpr_good"] - female["tpr_good"]
    rates = [male["selection_rate"], female["selection_rate"]]
    four_fifths = min(rates) / max(rates)
    return {
        "favorable_outcome": "good",
        "groups": groups,
        "demographic_parity_difference": float(parity),
        "disparate_impact": float(impact),
        "equal_opportunity_difference": float(opportunity),
        "four_fifths_ratio": float(four_fifths),
        "four_fifths_violated": bool(four_fifths < 0.8),
    }


def format_score(score: object, method: object) -> str:
    if not isinstance(score, float):
        return "n/a"
    text = f"{score:.3e}" if score < 0.001 else f"{score:.4f}"
    if method and "p_value" in str(method):
        return f"p={text}"
    return text


def print_scores(title: str, scores: dict[str, float]) -> None:
    print(
        f"{title}: macro F1 {scores['f1_macro']:.3f}, "
        f"F1 bad {scores['f1_bad']:.3f}, "
        f"precision bad {scores['precision_bad']:.3f}, "
        f"recall bad {scores['recall_bad']:.3f}"
    )


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    assert_alert_rules()

    step("01", "Датасет sklearn.datasets.fetch_openml('credit-g')")
    frame = load_credit()
    bad_share = float((frame["class"] == "bad").mean())
    print(
        f"строк: {len(frame)}, признаков модели: {len(feature_columns(frame))}, целевая: class"
    )
    print(f"доля bad: {bad_share:.3f}, доля good: {1 - bad_share:.3f}")
    print("пол из personal_status:", frame["sex"].value_counts().to_dict())

    step("02", "Обучение CatBoost")
    model, x_train, x_test, y_train, y_test, sex_test, categorical = train_model(frame)
    model_path = MODELS / "credit_catboost.cbm"
    model.save_model(str(model_path))
    pred_reference = model.predict(x_test).astype(int)
    reference_scores = binary_scores(y_test, pred_reference)
    print(f"train {len(x_train)}, test {len(x_test)}, категориальных признаков {len(categorical)}")
    print(f"модель: {model_path.relative_to(ROOT)}")
    print_scores("reference test", reference_scores)
    importances = sorted(
        zip(x_train.columns, model.get_feature_importance()),
        key=lambda item: item[1],
        reverse=True,
    )[:5]
    print("топ-5 важностей:", ", ".join(f"{name} {score:.1f}" for name, score in importances))

    step("03", "Имитация дрифта: age +5 и доля bad -> 55%")
    reference = x_test.copy()
    reference["class"] = np.where(y_test.to_numpy() == 1, "bad", "good")
    current = simulate_drift(reference)
    pred_current = model.predict(current.drop(columns=["class"])).astype(int)
    y_current = labels_from_class(current["class"])
    current_scores = binary_scores(y_current, pred_current)
    age_delta = float(current["age"].mean() - reference["age"].mean())
    bad_reference = float((reference["class"] == "bad").mean())
    bad_current = float((current["class"] == "bad").mean())
    flipped = int((reference["class"].to_numpy() != current["class"].to_numpy()).sum())
    print(f"средний age: {reference['age'].mean():.2f} -> {current['age'].mean():.2f} (сдвиг {age_delta:.2f})")
    print(f"доля bad: {bad_reference:.3f} -> {bad_current:.3f}, переразмечено good->bad: {flipped}")
    print_scores("current drifted", current_scores)

    step("04", "Evidently: отчёт и поиск дрифта")
    drift = run_evidently(reference, current)
    drifted = sorted(
        column for column, item in drift["columns"].items() if item.get("drift_detected")
    )
    print(
        f"дрейфующих колонок: {drift['drifted_columns_count']} "
        f"из {len(drift['columns'])} "
        f"(доля {drift['drifted_columns_share']:.3f}, порог датасета {drift['drift_share_threshold']:.2f})"
    )
    print(f"дрифт всего датасета: {'да' if drift['dataset_drift'] else 'нет'}")
    if not drift["dataset_drift"]:
        print("Порог датасета 50% не пройден: заметно сдвинулись только age и class.")
    print("колонки с дрифтом:", ", ".join(drifted) if drifted else "нет")
    for column in ("age", "class"):
        item = drift["columns"].get(column)
        if item is None:
            raise SystemExit(f"Evidently не вернул метрику для колонки {column}")
        detected = "да" if item.get("drift_detected") else "нет"
        print(
            f"  {column}: дрифт {detected}, {format_score(item.get('drift_score'), item.get('method'))}, "
            f"метод {item.get('method')}, порог {item.get('threshold')}"
        )
    print(f"отчёт: {drift['html']}")
    if not drift["columns"].get("age", {}).get("drift_detected"):
        raise SystemExit("Ожидался дрифт age после сдвига +5 лет.")
    if not drift["columns"].get("class", {}).get("drift_detected"):
        raise SystemExit("Ожидался дрифт class после смены доли bad.")

    drift_table = pd.DataFrame(
        [
            {"column": column, **item}
            for column, item in sorted(drift["columns"].items())
        ]
    )
    drift_table.to_csv(REPORTS / "drift_columns.csv", index=False)

    step("05", "Fairness по sex на референсном тесте")
    fairness = fairness_by_sex(y_test, pred_reference, sex_test)
    fairness_frame = pd.DataFrame(fairness["groups"])
    print(fairness_frame.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(
        "demographic parity (male - female): "
        f"{fairness['demographic_parity_difference']:+.3f}"
    )
    print(f"disparate impact (female / male): {fairness['disparate_impact']:.3f}")
    print(
        "equal opportunity (TPR male - TPR female): "
        f"{fairness['equal_opportunity_difference']:+.3f}"
    )
    print(
        "four-fifths ratio: "
        f"{fairness['four_fifths_ratio']:.3f}, "
        f"нарушение: {'да' if fairness['four_fifths_violated'] else 'нет'}"
    )
    print("Модель видит personal_status, а в этом поле уже записан пол.")
    print(f"На тесте женщин {int((sex_test == 'female').sum())}, мужчин {int((sex_test == 'male').sum())}.")
    fairness_frame.to_csv(REPORTS / "fairness.csv", index=False)

    step("06", "Экспорт F1 в Prometheus и алерты")
    f1_drop = reference_scores["f1_macro"] - current_scores["f1_macro"]
    summary = {
        "f1_macro_reference": reference_scores["f1_macro"],
        "f1_macro_current": current_scores["f1_macro"],
        "f1_macro_drop": f1_drop,
        "f1_bad_reference": reference_scores["f1_bad"],
        "f1_bad_current": current_scores["f1_bad"],
        "f1_sla": F1_SLA,
        "f1_drop_sla": F1_DROP_SLA,
        "f1_sla_breached": current_scores["f1_macro"] < F1_SLA,
        "f1_drop_breached": f1_drop > F1_DROP_SLA,
        "dataset_drift": drift["dataset_drift"],
        "drifted_columns_count": drift["drifted_columns_count"],
        "drifted_columns_share": drift["drifted_columns_share"],
        "drift_share_threshold": drift["drift_share_threshold"],
        "bad_share_reference": bad_reference,
        "bad_share_current": bad_current,
        "age_mean_reference": float(reference["age"].mean()),
        "age_mean_current": float(current["age"].mean()),
        "age_shift": age_delta,
        "labels_flipped": flipped,
        "columns": {
            column: {
                "drift_detected": bool(item.get("drift_detected")),
                "drift_score": item.get("drift_score"),
                "method": item.get("method"),
                "threshold": item.get("threshold"),
            }
            for column, item in drift["columns"].items()
        },
        "fairness": fairness,
        "drifted_columns": drifted,
        "report_html": drift["html"],
    }
    write_json(REPORTS / "summary.json", summary)
    write_metrics(summary, REPORTS / "metrics.prom")
    low = "сработает" if summary["f1_sla_breached"] else "не сработает"
    drop_state = "сработает" if summary["f1_drop_breached"] else "не сработает"
    print(f"credit_model_f1{{dataset=\"reference\"}} {reference_scores['f1_macro']:.3f}")
    print(f"credit_model_f1{{dataset=\"current\"}} {current_scores['f1_macro']:.3f}")
    print(f"credit_model_f1_drop {f1_drop:.3f}")
    print(f"алерт CreditModelF1Low (current < {F1_SLA:.2f}): {low}")
    print(f"алерт CreditModelF1Drop (drop > {F1_DROP_SLA:.2f}): {drop_state}")
    print(f"метрики: {(REPORTS / 'metrics.prom').relative_to(ROOT)}")
    print(f"правила: {ALERT_RULES.relative_to(ROOT)}")

    if abs(age_delta - AGE_SHIFT) > 1e-6:
        raise SystemExit(f"Сдвиг age получился {age_delta}, ожидалось {AGE_SHIFT}")
    if abs(bad_current - BAD_SHARE) > 0.02:
        raise SystemExit(f"Доля bad получилась {bad_current:.3f}, ожидалось около {BAD_SHARE:.2f}")


if __name__ == "__main__":
    main()
