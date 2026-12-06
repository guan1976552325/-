"""Durable SQLite ledger and auditable forward-prediction reports."""
import json
import sqlite3
from pathlib import Path

import pandas as pd

from .data import atomic_output_path, closed_5m_history
from .features import TARGETS
from .model import PRIMARY_TARGET, _metrics

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    target TEXT NOT NULL,
    model TEXT NOT NULL,
    model_version TEXT NOT NULL,
    validation_id TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    candle_timestamp TEXT NOT NULL,
    target_open_time TEXT NOT NULL,
    target_close_time TEXT NOT NULL,
    seconds_after_source_close REAL NOT NULL,
    probability_up REAL NOT NULL,
    predicted_direction TEXT NOT NULL,
    signal TEXT NOT NULL,
    baseline_probability_up REAL NOT NULL,
    baseline_direction TEXT NOT NULL,
    training_up_rate REAL NOT NULL,
    trend_regime TEXT NOT NULL,
    volatility_regime TEXT NOT NULL,
    market_regime TEXT NOT NULL,
    min_move_bps REAL NOT NULL,
    training_data_hash TEXT NOT NULL,
    prediction_data_hash TEXT NOT NULL,
    code_version TEXT NOT NULL,
    actual_direction TEXT,
    actual_label INTEGER,
    is_correct INTEGER,
    scored_at TEXT,
    UNIQUE(symbol, target, model, model_version, candle_timestamp)
);
CREATE INDEX IF NOT EXISTS idx_predictions_pending
ON predictions(symbol, actual_direction, target_open_time);
CREATE INDEX IF NOT EXISTS idx_predictions_audit
ON predictions(symbol, target, model, candle_timestamp, market_regime);
"""


def _connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("PRAGMA busy_timeout=30000")
    return connection


def initialize_ledger(path):
    with _connect(path) as connection:
        connection.executescript(SCHEMA)


def record_predictions(path, rows):
    if not rows:
        return 0
    initialize_ledger(path)
    columns = list(rows[0])
    sql = (
        f"INSERT OR IGNORE INTO predictions ({','.join(columns)}) "
        f"VALUES ({','.join('?' for _ in columns)})"
    )
    values = [tuple(row.get(column) for column in columns) for row in rows]
    with _connect(path) as connection:
        before = connection.total_changes
        connection.executemany(sql, values)
        return connection.total_changes - before


def score_pending_predictions(path, symbol, candles):
    """Score each target/model row independently once its target candle is closed."""
    initialize_ledger(path)
    indexed = closed_5m_history(candles).set_index("timestamp")
    now = pd.Timestamp.now(tz="UTC").isoformat()
    scored = 0
    with _connect(path) as connection:
        rows = connection.execute(
            """SELECT id, target, candle_timestamp, target_open_time,
                      min_move_bps, predicted_direction
               FROM predictions
               WHERE symbol=? AND actual_direction IS NULL""",
            (symbol,),
        ).fetchall()
        for row in rows:
            source_time = pd.Timestamp(row["candle_timestamp"])
            target_time = pd.Timestamp(row["target_open_time"])
            if source_time not in indexed.index or target_time not in indexed.index:
                continue
            source = indexed.loc[source_time]
            target = indexed.loc[target_time]
            if row["target"] == "next_candle_color":
                move = float(target["close"]) / float(target["open"]) - 1.0
            elif row["target"] == "forward_5m_return":
                move = float(target["close"]) / float(source["close"]) - 1.0
            else:
                continue
            threshold = float(row["min_move_bps"]) / 10000.0
            if move > threshold:
                actual, label = "UP", 1
            elif move < -threshold:
                actual, label = "DOWN", 0
            else:
                actual, label = "FLAT", None
            correct = None if label is None else int(row["predicted_direction"] == actual)
            connection.execute(
                """UPDATE predictions
                   SET actual_direction=?, actual_label=?, is_correct=?, scored_at=?
                   WHERE id=? AND actual_direction IS NULL""",
                (actual, label, correct, now, row["id"]),
            )
            scored += connection.execute("SELECT changes()").fetchone()[0]
    return scored


def _metric_rows(frame, group_columns, grouping):
    if frame.empty:
        return []
    records = []
    grouped = frame.groupby(group_columns, dropna=False, sort=True) if group_columns else [((), frame)]
    for keys, rows in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_values = dict(zip(group_columns, keys))
        metrics = _metrics(
            rows["actual_label"],
            rows["probability_up"],
            rows["baseline_probability_up"],
            rows["candle_timestamp"],
        )
        records.append({"grouping": grouping, **key_values, **metrics})
    return records


def _observed_sample_days(frame):
    if frame.empty:
        return 0
    return int(pd.to_datetime(frame["target_close_time"], utc=True).dt.floor("D").nunique())


def build_forward_report(path, output=None):
    """Build version-isolated monthly, regime and forward-acceptance reports."""
    initialize_ledger(path)
    with _connect(path) as connection:
        rows = connection.execute(
            """SELECT symbol, target, model, model_version, validation_id, observed_at,
                      candle_timestamp, target_close_time, probability_up,
                      baseline_probability_up, actual_label, trend_regime,
                      volatility_regime, market_regime, training_data_hash, code_version
               FROM predictions
               WHERE actual_label IS NOT NULL
               ORDER BY symbol, target, model, model_version, candle_timestamp"""
        ).fetchall()
        lineage_rows = connection.execute(
            """SELECT symbol, target, model, model_version, validation_id,
                      training_data_hash, code_version
               FROM predictions
               GROUP BY symbol, target, model, model_version, validation_id,
                        training_data_hash, code_version
               ORDER BY symbol, target, model, model_version"""
        ).fetchall()
        hash_counts = connection.execute(
            """SELECT symbol, target, model, model_version,
                      COUNT(*) AS prediction_rows,
                      COUNT(DISTINCT prediction_data_hash) AS unique_prediction_data_hashes
               FROM predictions
               GROUP BY symbol, target, model, model_version
               ORDER BY symbol, target, model, model_version"""
        ).fetchall()

    columns = [
        "symbol", "target", "model", "model_version", "validation_id", "observed_at",
        "candle_timestamp", "target_close_time", "probability_up",
        "baseline_probability_up", "actual_label", "trend_regime",
        "volatility_regime", "market_regime", "training_data_hash", "code_version",
    ]
    frame = pd.DataFrame([dict(row) for row in rows], columns=columns)
    stratified = []
    if not frame.empty:
        frame["month"] = pd.to_datetime(frame["candle_timestamp"], utc=True).dt.strftime("%Y-%m")
        base = ["symbol", "target", "model", "model_version"]
        stratified.extend(_metric_rows(
            frame, base + ["month", "trend_regime", "volatility_regime", "market_regime"],
            "month_and_regime",
        ))
        stratified.extend(_metric_rows(frame, base + ["month"], "month"))
        stratified.extend(_metric_rows(
            frame, base + ["trend_regime", "volatility_regime", "market_regime"], "regime"
        ))
        stratified.extend(_metric_rows(frame, base, "overall"))

    required_regimes = [
        f"{trend}_{volatility}"
        for trend in ("UP", "DOWN", "RANGE")
        for volatility in ("LOW", "MID", "HIGH")
    ]

    def acceptance_for_version(subset, version):
        metrics = _metrics(
            subset["actual_label"] if not subset.empty else [],
            subset["probability_up"] if not subset.empty else [],
            subset["baseline_probability_up"] if not subset.empty else [],
            subset["candle_timestamp"] if not subset.empty else None,
        )
        # Count UTC dates with actual scored forecasts, not the elapsed span
        # between two isolated observations.
        days = _observed_sample_days(subset)
        regime_counts = (
            subset.groupby("market_regime").size().to_dict() if not subset.empty else {}
        )
        under_sampled = {
            regime: int(regime_counts.get(regime, 0))
            for regime in required_regimes
            if regime_counts.get(regime, 0) < 200
        }

        if metrics["test_samples"] < 1000 or days < 30:
            status = "INSUFFICIENT_DATA"
        elif (
            (metrics["brier_improvement_ci_95"] and metrics["brier_improvement_ci_95"][1] < 0)
            or (
                metrics["calibration_error_improvement_ci_95"]
                and metrics["calibration_error_improvement_ci_95"][1] < 0
            )
        ):
            status = "CALIBRATION_REGRESSION"
        elif (
            not metrics["accuracy_delta_ci_95"]
            or metrics["accuracy_delta_ci_95"][0] <= 0
        ):
            status = "NO_CONFIRMED_POSITIVE_INCREMENT"
        elif (
            not metrics["brier_improvement_ci_95"]
            or metrics["brier_improvement_ci_95"][0] < 0
            or not metrics["calibration_error_improvement_ci_95"]
            or metrics["calibration_error_improvement_ci_95"][0] < 0
        ):
            status = "CALIBRATION_NOT_CONFIRMED"
        elif days < 90:
            status = "PROVISIONAL_POSITIVE_INCREMENT"
        elif under_sampled:
            status = "INSUFFICIENT_REGIME_SAMPLES"
        else:
            status = "STABLE_POSITIVE_INCREMENT"

        return {
            "model_version": version,
            "primary_target": PRIMARY_TARGET,
            "model": "ensemble",
            "status": status,
            "observed_days": round(days, 2),
            "samples": metrics["test_samples"],
            "metrics": metrics,
            "regime_sample_counts": {
                regime: int(regime_counts.get(regime, 0)) for regime in required_regimes
            },
            "regimes_below_200_samples": under_sampled,
        }

    acceptance = {}
    for symbol in ("BTC/USDT", "ETH/USDT", "SOL/USDT"):
        subset = frame.loc[
            (frame["symbol"] == symbol)
            & (frame["target"] == PRIMARY_TARGET)
            & (frame["model"] == "ensemble")
        ] if not frame.empty else frame
        by_version = {}
        latest_version = None
        if not subset.empty:
            for version, version_rows in subset.groupby("model_version", sort=False):
                by_version[version] = acceptance_for_version(version_rows, version)
            latest_version = (
                subset.sort_values("observed_at").iloc[-1]["model_version"]
            )
        latest = (
            by_version[latest_version]
            if latest_version is not None
            else acceptance_for_version(subset, None)
        )
        acceptance[symbol] = {
            **latest,
            "latest_model_version": latest_version,
            "by_model_version": by_version,
        }

    report = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "database": str(path),
        "primary_target": PRIMARY_TARGET,
        "auxiliary_targets": [target for target in TARGETS if target != PRIMARY_TARGET],
        "model_lineage": [dict(row) for row in lineage_rows],
        "prediction_hash_coverage": [dict(row) for row in hash_counts],
        "confidence_interval_method": "95% circular moving-block bootstrap; up to 12 contiguous five-minute bars; 400 resamples",
        "acceptance_minimums": {
            "initial_days": 30,
            "initial_samples_per_symbol": 1000,
            "preferred_stable_days": 90,
            "samples_per_market_regime": 200,
        },
        "acceptance_by_symbol": acceptance,
        "all_symbols_stable": all(
            acceptance[symbol]["status"] == "STABLE_POSITIVE_INCREMENT"
            for symbol in ("BTC/USDT", "ETH/USDT", "SOL/USDT")
        ),
        "stratified_metrics": stratified,
    }
    if output is not None:
        with atomic_output_path(Path(output)) as temp:
            temp.write_text(
                json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
    return report
