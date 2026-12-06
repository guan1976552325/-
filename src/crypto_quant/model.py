"""Prediction models and chronological validation for five-minute crypto direction."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FIVE_MINUTES, atomic_output_path, closed_5m_history
from .features import (
    FEATURE_COLUMNS,
    REGIME_COLUMNS,
    TARGETS,
    fit_regime_thresholds,
    make_features,
    make_labels,
    make_market_regimes,
)

MODEL_NAMES = ("logistic", "boosting")
PRIMARY_TARGET = "next_candle_color"
BOOTSTRAP_BLOCK_BARS = 12
BOOTSTRAP_RESAMPLES = 400


class ProbabilityCalibratedModel:
    """Chronological holdout sigmoid calibration wrapped around a classifier."""

    def __init__(self, base_model, calibrator):
        self.base_model = base_model
        self.calibrator = calibrator

    @staticmethod
    def _logit(probabilities):
        clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(clipped / (1 - clipped)).reshape(-1, 1)

    def predict_proba(self, features):
        raw = self.base_model.predict_proba(features)[:, 1]
        calibrated = self.calibrator.predict_proba(self._logit(raw))[:, 1]
        return np.column_stack((1 - calibrated, calibrated))


def _new_model(name: str):
    if name == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=42),
        )
    if name == "boosting":
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=150,
            max_leaf_nodes=15,
            l2_regularization=2.0,
            random_state=42,
        )
    raise ValueError(f"Unknown model: {name}")


def _fit_calibrated_model(name: str, train: pd.DataFrame):
    calibration_size = max(50, int(len(train) * 0.2))
    if len(train) - calibration_size - 1 < 100:
        raise ValueError("Not enough historical samples for chronological calibration")

    core = train.iloc[:-calibration_size - 1]
    calibration = train.iloc[-calibration_size:]
    if core["target"].nunique() < 2 or calibration["target"].nunique() < 2:
        raise ValueError("Training and calibration windows must each contain both classes")

    base = _new_model(name)
    base.fit(core[FEATURE_COLUMNS], core["target"].astype(int))
    calibration_probability = base.predict_proba(calibration[FEATURE_COLUMNS])[:, 1]
    calibrator = LogisticRegression(C=1000.0, max_iter=1000, random_state=42)
    calibrator.fit(
        ProbabilityCalibratedModel._logit(calibration_probability),
        calibration["target"].astype(int),
    )
    return ProbabilityCalibratedModel(base, calibrator)


def _wilson_interval(successes, total, z=1.959963984540054):
    if total == 0:
        return None
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    margin = z * np.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return [float(max(0.0, centre - margin)), float(min(1.0, centre + margin))]


def _expected_calibration_error(y, probabilities, bins=10):
    if not len(y):
        return None
    bucket = np.minimum((probabilities * bins).astype(int), bins - 1)
    error = 0.0
    for index in range(bins):
        selected = bucket == index
        if selected.any():
            error += float(selected.mean()) * abs(
                float(probabilities[selected].mean()) - float(y[selected].mean())
            )
    return float(error)


def _block_bootstrap_intervals(y, probabilities, baseline_probabilities, timestamps=None):
    count = len(y)
    if count < 30:
        return None, None, None
    rng = np.random.default_rng(42)
    model_correct = (probabilities >= 0.5) == y
    baseline_correct = (baseline_probabilities >= 0.5) == y
    model_brier = (probabilities - y) ** 2
    baseline_brier = (baseline_probabilities - y) ** 2
    accuracy_deltas = np.empty(BOOTSTRAP_RESAMPLES)
    brier_improvements = np.empty(BOOTSTRAP_RESAMPLES)
    calibration_improvements = np.empty(BOOTSTRAP_RESAMPLES)

    if timestamps is None:
        block_size = min(BOOTSTRAP_BLOCK_BARS, count)
        windows = [
            (start + np.arange(block_size)) % count
            for start in range(count)
        ]
    else:
        time_values = pd.to_datetime(timestamps, utc=True).asi8
        breaks = np.flatnonzero(np.diff(time_values) != FIVE_MINUTES.value) + 1
        segments = np.split(np.arange(count), breaks)
        longest_run = max((len(segment) for segment in segments), default=1)
        block_size = min(BOOTSTRAP_BLOCK_BARS, longest_run)
        windows = [
            segment[start:start + block_size]
            for segment in segments
            for start in range(max(0, len(segment) - block_size + 1))
        ]
        if not windows:
            windows = [segment[start:start + 1] for segment in segments for start in range(len(segment))]

    for sample in range(BOOTSTRAP_RESAMPLES):
        selected = []
        while len(selected) < count:
            selected.extend(windows[int(rng.integers(0, len(windows)))])
        indices = np.asarray(selected[:count], dtype=int)
        accuracy_deltas[sample] = (
            model_correct[indices].mean() - baseline_correct[indices].mean()
        )
        brier_improvements[sample] = (
            baseline_brier[indices].mean() - model_brier[indices].mean()
        )
        calibration_improvements[sample] = (
            _expected_calibration_error(y[indices], baseline_probabilities[indices])
            - _expected_calibration_error(y[indices], probabilities[indices])
        )

    return (
        [float(value) for value in np.quantile(accuracy_deltas, [0.025, 0.975])],
        [float(value) for value in np.quantile(brier_improvements, [0.025, 0.975])],
        [float(value) for value in np.quantile(calibration_improvements, [0.025, 0.975])],
    )


def _metrics(y_true, probabilities, baseline_probabilities, timestamps=None):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    baseline = np.asarray(baseline_probabilities, dtype=float)
    valid = np.isfinite(y) & np.isfinite(p) & np.isfinite(baseline)
    total = len(y)
    if timestamps is not None:
        times = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
        times = times[valid]
    y, p, baseline = y[valid].astype(int), p[valid], baseline[valid]
    if timestamps is not None:
        order = np.argsort(times.asi8)
        y, p, baseline, times = y[order], p[order], baseline[order], times[order]
    predictions = p >= 0.5
    baseline_predictions = baseline >= 0.5
    both_classes = len(np.unique(y)) == 2
    accuracy = float(accuracy_score(y, predictions)) if len(y) else None
    baseline_accuracy = float(accuracy_score(y, baseline_predictions)) if len(y) else None
    brier = float(np.mean((p - y) ** 2)) if len(y) else None
    baseline_brier = float(np.mean((baseline - y) ** 2)) if len(y) else None
    (
        accuracy_delta_ci,
        brier_improvement_ci,
        calibration_improvement_ci,
    ) = _block_bootstrap_intervals(y, p, baseline, times if timestamps is not None else None)
    accuracy_successes = int(np.sum(predictions == y))
    return {
        "test_bars": total,
        "test_samples": int(len(y)),
        "up_rate": float(np.mean(y)) if len(y) else None,
        "accuracy": accuracy,
        "accuracy_ci_95": _wilson_interval(accuracy_successes, len(y)),
        "baseline_accuracy": baseline_accuracy,
        "majority_class_baseline_accuracy": baseline_accuracy,
        "accuracy_delta": (
            accuracy - baseline_accuracy
            if accuracy is not None and baseline_accuracy is not None else None
        ),
        "accuracy_delta_ci_95": accuracy_delta_ci,
        "balanced_accuracy": (
            float(balanced_accuracy_score(y, predictions)) if both_classes else None
        ),
        "brier_score": brier,
        "baseline_brier_score": baseline_brier,
        "brier_improvement": (
            baseline_brier - brier if brier is not None and baseline_brier is not None else None
        ),
        "brier_improvement_ci_95": brier_improvement_ci,
        "expected_calibration_error": _expected_calibration_error(y, p),
        "baseline_expected_calibration_error": _expected_calibration_error(y, baseline),
        "calibration_error_improvement": (
            _expected_calibration_error(y, baseline) - _expected_calibration_error(y, p)
            if len(y) else None
        ),
        "calibration_error_improvement_ci_95": calibration_improvement_ci,
        "roc_auc": float(roc_auc_score(y, p)) if both_classes else None,
    }


def _group_metrics(oof, columns):
    result = {}
    if oof.empty:
        return result
    for keys, rows in oof.groupby(columns, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key = "|".join(str(value) for value in keys)
        result[key] = _metrics(
            rows["target"], rows["probability"], rows["baseline_probability"], rows["timestamp"]
        )
    return result


def _prediction_reports(oof):
    frame = oof.copy()
    frame["month"] = pd.to_datetime(frame["timestamp"], utc=True).dt.strftime("%Y-%m")
    return {
        "overall": _metrics(
            frame["target"], frame["probability"], frame["baseline_probability"], frame["timestamp"]
        ),
        "by_month": _group_metrics(frame, ["month"]),
        "by_trend_regime": _group_metrics(frame, ["trend_regime"]),
        "by_volatility_regime": _group_metrics(frame, ["volatility_regime"]),
        "by_market_regime": _group_metrics(frame, ["market_regime"]),
        "by_month_and_market_regime": _group_metrics(frame, ["month", "market_regime"]),
    }


def signal_from_probability(probability: float) -> str:
    if probability >= 0.55:
        return "UP"
    if probability <= 0.45:
        return "DOWN"
    return "NO_CLEAR_EDGE"


def predicted_direction(probability: float) -> str:
    return "UP" if probability >= 0.5 else "DOWN"


def _symbol_key(symbol):
    return symbol.replace("/", "").replace(":", "").replace("-", "")


def model_path(model_dir: str | Path, symbol: str, target: str, model_name: str, model_version: str) -> Path:
    return Path(model_dir) / model_version / f"{_symbol_key(symbol)}__{target}__{model_name}.joblib"


def _manifest_path(model_dir, symbol, model_version=None):
    key = _symbol_key(symbol)
    if model_version:
        return Path(model_dir) / model_version / f"{key}__manifest.json"
    return Path(model_dir) / f"{key}__latest.json"


def _save_json(path, payload):
    with atomic_output_path(Path(path)) as temp:
        temp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def _code_version():
    from . import __version__
    supplied = os.environ.get("GITHUB_SHA") or os.environ.get("CRYPTO_QUANT_GIT_SHA")
    if supplied:
        return supplied
    repository = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
        return result.stdout.strip() or __version__
    except (OSError, subprocess.SubprocessError):
        return __version__


def hash_ohlcv(candles):
    canonical = candles.copy()
    canonical["timestamp"] = pd.to_datetime(canonical["timestamp"], utc=True)
    payload = canonical.to_csv(
        index=False,
        date_format="%Y-%m-%dT%H:%M:%S.%f%z",
        float_format="%.12g",
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _save_artifact(path, payload):
    with atomic_output_path(Path(path)) as temp:
        joblib.dump(payload, temp)


def _latest_features(features, symbol):
    latest = features.tail(1)
    if latest.empty or latest.isna().any().any():
        raise ValueError(f"{symbol}: latest completed candle has insufficient features")
    return latest


def _evaluate_target(
    candles: pd.DataFrame,
    target: str,
    symbol: str,
    model_names: list[str],
    folds: int,
    min_move_bps: float,
    model_dir: str | Path | None,
    validation_id: str,
    training_data_hash: str,
    code_version: str,
):
    if folds < 2:
        raise ValueError("folds must be at least 2")
    features = make_features(candles)
    latest_features = _latest_features(features, symbol)
    labels = make_labels(candles, target=target, min_move_bps=min_move_bps)
    metadata = pd.DataFrame({"timestamp": pd.to_datetime(candles["timestamp"], utc=True)})
    first = features.dropna().index[0]
    dataset = features.join(labels).join(metadata).loc[first:].iloc[:-1]
    if len(dataset) < 500:
        raise ValueError(f"{symbol} {target}: need at least 500 historical candles after warmup")

    initial_train = max(300, int(len(dataset) * 0.5))
    if initial_train >= len(dataset) - 50:
        raise ValueError(f"{symbol} {target}: not enough rows for walk-forward testing")
    fold_width = (len(dataset) - initial_train) // folds
    if not fold_width:
        raise ValueError("Too many folds for the available test candles")

    model_reports = {}
    oof_by_model = {}
    for name in model_names:
        oof_parts = []
        fold_reports = []
        for fold in range(folds):
            start = initial_train + fold * fold_width
            end = len(dataset) if fold == folds - 1 else min(len(dataset), start + fold_width)
            train_features = dataset.iloc[: start - 1].dropna(subset=FEATURE_COLUMNS)
            train = train_features.dropna(subset=["target"])
            test = dataset.iloc[start:end]

            fitted = _fit_calibrated_model(name, train)
            training_prior = float(train["target"].mean())
            thresholds = fit_regime_thresholds(train_features[FEATURE_COLUMNS])
            regimes = make_market_regimes(test[FEATURE_COLUMNS], thresholds)
            part = test[["timestamp", "target"]].copy()
            part["baseline_probability"] = training_prior
            part["probability"] = np.nan
            for column in REGIME_COLUMNS:
                part[column] = regimes[column]
            valid = test[FEATURE_COLUMNS].dropna()
            if not valid.empty:
                part.loc[valid.index, "probability"] = fitted.predict_proba(valid)[:, 1]
            fold_training_hash = hash_ohlcv(candles.loc[train_features.index])
            part["fold"] = fold + 1
            part["fold_training_data_hash"] = fold_training_hash
            fold_metrics = _metrics(
                part["target"], part["probability"], part["baseline_probability"]
            )
            fold_reports.append({
                "fold": fold + 1,
                "training_up_rate": training_prior,
                "fold_training_data_hash": fold_training_hash,
                **fold_metrics,
            })
            oof_parts.append(part)

        oof = pd.concat(oof_parts).sort_values("timestamp").reset_index(drop=True)
        oof_by_model[name] = oof

        feature_training = dataset.dropna(subset=FEATURE_COLUMNS)
        final_training = feature_training.dropna(subset=["target"])
        final_prior = float(final_training["target"].mean())
        final_regime_thresholds = fit_regime_thresholds(feature_training[FEATURE_COLUMNS])
        final_model = _fit_calibrated_model(name, final_training)
        latest_probability = float(
            final_model.predict_proba(latest_features[FEATURE_COLUMNS])[:, 1][0]
        )
        latest_regime = make_market_regimes(
            latest_features[FEATURE_COLUMNS], final_regime_thresholds
        ).iloc[0].to_dict()

        if model_dir is not None:
            _save_artifact(
                model_path(model_dir, symbol, target, name, validation_id),
                {
                    "model": final_model,
                    "feature_columns": FEATURE_COLUMNS,
                    "model_name": name,
                    "symbol": symbol,
                    "target": target,
                    "validation_id": validation_id,
                    "model_version": validation_id,
                    "training_first_open": pd.Timestamp(candles["timestamp"].iloc[0]).isoformat(),
                    "trained_through": (
                        pd.Timestamp(candles["timestamp"].iloc[-1]) + FIVE_MINUTES
                    ).isoformat(),
                    "training_up_rate": final_prior,
                    "regime_thresholds": final_regime_thresholds,
                    "training_data_hash": training_data_hash,
                    "code_version": code_version,
                    "min_move_bps": min_move_bps,
                },
            )

        model_reports[name] = {
            "walk_forward_metrics": _prediction_reports(oof),
            "folds": fold_reports,
            "latest_prediction": {
                "candle_timestamp": pd.Timestamp(candles["timestamp"].iloc[-1]).isoformat(),
                "estimated_up_probability": latest_probability,
                "estimated_down_probability": 1.0 - latest_probability,
                "baseline_up_probability": final_prior,
                "signal": signal_from_probability(latest_probability),
                "market_regime": latest_regime,
            },
        }

    ensemble = oof_by_model[model_names[0]].copy()
    ensemble["probability"] = np.mean(
        [oof_by_model[name]["probability"].to_numpy() for name in model_names], axis=0
    )
    latest_probabilities = [
        model_reports[name]["latest_prediction"]["estimated_up_probability"]
        for name in model_names
    ]
    latest_probability = float(np.mean(latest_probabilities))
    ensemble_reports = _prediction_reports(ensemble)
    return {
        "report": {
            "models": model_reports,
            "ensemble": {
                "walk_forward_metrics": ensemble_reports,
                "latest_up_probability": latest_probability,
                "latest_down_probability": 1.0 - latest_probability,
                "latest_baseline_up_probability": final_prior,
                "latest_signal": signal_from_probability(latest_probability),
                "latest_market_regime": latest_regime,
            },
        },
        "regime_thresholds": final_regime_thresholds,
        "training_up_rate": final_prior,
        "oof_by_model": oof_by_model,
        "ensemble_oof": ensemble,
    }


def run_direction_research(
    candles: pd.DataFrame,
    model_name: str = "both",
    target: str = PRIMARY_TARGET,
    folds: int = 4,
    min_move_bps: float = 0.0,
    model_dir: str | Path | None = None,
    symbol: str = "BTC/USDT",
) -> dict:
    """Run walk-forward validation for one symbol and one direction target."""
    if model_name not in ("both", *MODEL_NAMES):
        raise ValueError("model_name must be both, logistic, or boosting")
    if target not in TARGETS:
        raise ValueError(f"target must be one of: {', '.join(TARGETS)}")
    names = list(MODEL_NAMES) if model_name == "both" else [model_name]
    history = closed_5m_history(candles)
    validation_id = uuid4().hex
    digest = hash_ohlcv(history)
    code_version = _code_version()
    result = _evaluate_target(
        history, target, symbol, names, folds, min_move_bps,
        model_dir, validation_id, digest, code_version,
    )
    return {
        "symbol": symbol,
        "target": target,
        "primary_target": PRIMARY_TARGET,
        "history_bars": len(history),
        "validation_id": validation_id,
        "model_version": validation_id,
        "training_data_hash": digest,
        "code_version": code_version,
        **result["report"],
    }


def run_multi_symbol_research(
    candles_by_symbol: dict[str, pd.DataFrame],
    model_name: str = "both",
    folds: int = 4,
    min_move_bps: float = 0.0,
    model_dir: str | Path = "models",
    walk_forward_output: str | Path | None = None,
) -> dict:
    """Train frozen prediction artifacts and walk-forward reports for each symbol."""
    if model_name not in ("both", *MODEL_NAMES):
        raise ValueError("model_name must be both, logistic, or boosting")
    if not candles_by_symbol:
        raise ValueError("At least one symbol is required")
    names = list(MODEL_NAMES) if model_name == "both" else [model_name]
    validation_id = uuid4().hex
    code_version = _code_version()
    symbol_results = {}
    audit_rows = []

    for symbol, source in candles_by_symbol.items():
        candles = closed_5m_history(source)
        digest = hash_ohlcv(candles)
        target_results = {}
        target_metadata = {}
        for target in TARGETS:
            evaluated = _evaluate_target(
                candles, target, symbol, names, folds, min_move_bps,
                model_dir, validation_id, digest, code_version,
            )
            target_results[target] = evaluated["report"]
            for model_key, model_oof in {
                **evaluated["oof_by_model"],
                "ensemble": evaluated["ensemble_oof"],
            }.items():
                audit = model_oof.copy()
                audit["symbol"] = symbol
                audit["target_name"] = target
                audit["model"] = model_key
                audit["model_version"] = validation_id
                audit["validation_id"] = validation_id
                audit["month"] = pd.to_datetime(audit["timestamp"], utc=True).dt.strftime("%Y-%m")
                audit["probability_up"] = audit["probability"]
                audit["baseline_probability_up"] = audit["baseline_probability"]
                audit["baseline_direction"] = np.where(
                    audit["baseline_probability"] >= 0.5, "UP", "DOWN"
                )
                audit["predicted_direction"] = np.where(
                    np.isfinite(audit["probability"]),
                    np.where(audit["probability"] >= 0.5, "UP", "DOWN"),
                    "NOT_SCORED",
                )
                audit["actual_direction"] = np.where(
                    audit["target"].isna(),
                    "FLAT",
                    np.where(audit["target"] >= 0.5, "UP", "DOWN"),
                )
                audit["training_data_hash"] = digest
                audit["code_version"] = code_version
                audit_rows.append(audit[[
                    "symbol", "target_name", "model", "model_version", "validation_id",
                    "timestamp", "month", "fold", "probability_up", "baseline_probability_up",
                    "baseline_direction", "predicted_direction", "actual_direction", "target",
                    "trend_regime", "volatility_regime", "market_regime",
                    "fold_training_data_hash", "training_data_hash", "code_version",
                ]])
            target_metadata[target] = {
                "training_up_rate": evaluated["training_up_rate"],
                "regime_thresholds": evaluated["regime_thresholds"],
            }

        color = make_labels(candles, PRIMARY_TARGET, min_move_bps)
        forward = make_labels(candles, "forward_5m_return", min_move_bps)
        comparable = color.notna() & forward.notna()
        history_days = len(candles) / 288
        manifest = {
            "symbol": symbol,
            "model_version": validation_id,
            "validation_id": validation_id,
            "models": names,
            "targets": list(TARGETS),
            "primary_target": PRIMARY_TARGET,
            "training_first_open": candles["timestamp"].iloc[0].isoformat(),
            "trained_through": (candles["timestamp"].iloc[-1] + FIVE_MINUTES).isoformat(),
            "training_data_hash": digest,
            "code_version": code_version,
            "min_move_bps": min_move_bps,
            "target_metadata": target_metadata,
        }
        if model_dir is not None:
            _save_json(_manifest_path(model_dir, symbol, validation_id), manifest)
            _save_json(_manifest_path(model_dir, symbol), {"model_version": validation_id})

        symbol_results[symbol] = {
            "history": {
                "bars": len(candles),
                "days": round(history_days, 2),
                "first_open": candles["timestamp"].iloc[0].isoformat(),
                "last_open": candles["timestamp"].iloc[-1].isoformat(),
                "last_close": manifest["trained_through"],
                "meets_90_day_recommendation": len(candles) >= 90 * 288,
            },
            "targets": target_results,
            "target_agreement": {
                "comparable_bars": int(comparable.sum()),
                "fraction": float(color[comparable].eq(forward[comparable]).mean())
                if comparable.any() else None,
            },
            "validation_id": validation_id,
            "model_version": validation_id,
            "training_data_hash": digest,
            "code_version": code_version,
        }

    if walk_forward_output is not None:
        audit_frame = pd.concat(audit_rows, ignore_index=True)
        audit_path = Path(walk_forward_output)
        with atomic_output_path(audit_path) as temp:
            audit_frame.to_csv(temp, index=False)

    return {
        "exchange": "Binance Spot",
        "timeframe": "5m",
        "walk_forward_predictions_file": (
            str(walk_forward_output) if walk_forward_output is not None else None
        ),
        "primary_target": PRIMARY_TARGET,
        "auxiliary_targets": [target for target in TARGETS if target != PRIMARY_TARGET],
        "symbols": symbol_results,
        "configuration": {
            "models": names,
            "targets": list(TARGETS),
            "walk_forward_folds": folds,
            "min_move_bps": min_move_bps,
            "recommended_history_days": 90,
            "confidence_interval_method": (
                f"95% circular moving-block bootstrap; up to {BOOTSTRAP_BLOCK_BARS} contiguous five-minute bars; "
                f"{BOOTSTRAP_RESAMPLES} resamples"
            ),
        },
        "warning": (
            "Historical walk-forward results are not live forward evidence. "
            "The model version and training data hash are frozen for subsequent predictions."
        ),
    }


def load_model_manifest(model_dir, symbol, model_version=None):
    if model_version is None:
        pointer_path = _manifest_path(model_dir, symbol)
        if not pointer_path.exists():
            raise ValueError(f"{symbol}: train a frozen model version before predicting")
        model_version = json.loads(pointer_path.read_text(encoding="utf-8"))["model_version"]
    path = _manifest_path(model_dir, symbol, model_version)
    if not path.exists():
        raise ValueError(f"{symbol}: model manifest {model_version} was not found")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["symbol"] != symbol or manifest["model_version"] != model_version:
        raise ValueError(f"{symbol}: model manifest identity mismatch")
    return manifest


def load_prediction_bundle(model_dir, symbol, model_version=None, model_names=None):
    manifest = load_model_manifest(model_dir, symbol, model_version)
    names = model_names or manifest["models"]
    if not names or len(set(names)) != len(names) or not set(names).issubset(manifest["models"]):
        raise ValueError(f"{symbol}: requested models are not present in this frozen model version")
    artifacts = {}
    for target in manifest["targets"]:
        for name in names:
            path = model_path(model_dir, symbol, target, name, manifest["model_version"])
            if not path.exists():
                raise ValueError(f"{symbol}: missing frozen model artifact {path}")
            artifact = joblib.load(path)
            if (
                artifact["validation_id"] != manifest["validation_id"]
                or artifact["training_data_hash"] != manifest["training_data_hash"]
                or artifact["code_version"] != manifest["code_version"]
            ):
                raise ValueError(f"{symbol}: model artifact does not match its frozen manifest")
            artifacts[(target, name)] = artifact
    return {"manifest": manifest, "models": names, "artifacts": artifacts}


def required_history_start(model_dir: str | Path, symbol: str, model_version=None) -> pd.Timestamp:
    manifest = load_model_manifest(model_dir, symbol, model_version)
    return pd.Timestamp(manifest["training_first_open"])


def predict_latest_from_artifacts(
    candles: pd.DataFrame,
    symbol: str,
    model_dir: str | Path | None = None,
    model_names: list[str] | None = None,
    model_bundle: dict | None = None,
) -> dict:
    """Predict with an already frozen bundle; this function never fits or reloads models."""
    candles = closed_5m_history(candles)
    if model_bundle is None:
        if model_dir is None:
            raise ValueError("model_dir or a preloaded model_bundle is required")
        model_bundle = load_prediction_bundle(model_dir, symbol, model_names)
    manifest = model_bundle["manifest"]
    names = model_bundle["models"]
    artifacts = model_bundle["artifacts"]
    if manifest["symbol"] != symbol:
        raise ValueError(f"{symbol}: frozen model bundle belongs to another symbol")

    first_open = pd.Timestamp(manifest["training_first_open"])
    if candles["timestamp"].iloc[0] > first_open:
        raise ValueError(f"{symbol}: prediction requires history from {first_open}")
    candles = candles.loc[candles["timestamp"] >= first_open].reset_index(drop=True)
    if candles.empty or candles["timestamp"].iloc[0] != first_open:
        raise ValueError(f"{symbol}: required training history is incomplete")
    candle_open = candles["timestamp"].iloc[-1]
    feature_close = candle_open + FIVE_MINUTES
    if feature_close < pd.Timestamp(manifest["trained_through"]):
        raise ValueError(f"{symbol}: model was trained after this prediction cutoff")

    latest = _latest_features(make_features(candles), symbol)
    predictions = {}
    for target in manifest["targets"]:
        model_probabilities = {}
        target_artifacts = [artifacts[(target, name)] for name in names]
        baseline_values = {float(item["training_up_rate"]) for item in target_artifacts}
        if len(baseline_values) != 1:
            raise ValueError(f"{symbol}: model baselines differ within the frozen target")
        baseline_probability = next(iter(baseline_values))
        for name in names:
            artifact = artifacts[(target, name)]
            model_probabilities[name] = float(
                artifact["model"].predict_proba(latest[artifact["feature_columns"]])[:, 1][0]
            )
        probability = float(np.mean(list(model_probabilities.values())))
        predictions[target] = {
            "up_probability": probability,
            "down_probability": 1.0 - probability,
            "predicted_direction": predicted_direction(probability),
            "signal": signal_from_probability(probability),
            "model_probabilities": model_probabilities,
            "baseline_probability_up": baseline_probability,
            "baseline_direction": predicted_direction(baseline_probability),
        }

    primary_artifact = artifacts[(manifest["primary_target"], names[0])]
    regimes = make_market_regimes(
        latest[primary_artifact["feature_columns"]],
        primary_artifact["regime_thresholds"],
    ).iloc[0].to_dict()
    predictions.update({
        "symbol": symbol,
        "candle_timestamp": candle_open.isoformat(),
        "target_open_time": feature_close.isoformat(),
        "target_close_time": (feature_close + FIVE_MINUTES).isoformat(),
        "min_move_bps": float(manifest["min_move_bps"]),
        "validation_id": manifest["validation_id"],
        "model_version": manifest["model_version"],
        "training_data_hash": manifest["training_data_hash"],
        "prediction_data_hash": hash_ohlcv(candles),
        "code_version": manifest["code_version"],
        "training_first_open": manifest["training_first_open"],
        "trained_through": manifest["trained_through"],
        "market_regime": regimes,
    })
    return predictions
