"""Prediction models and chronological validation for five-minute crypto direction."""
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
from .features import FEATURE_COLUMNS, TARGETS, make_features, make_labels

MODEL_NAMES = ("logistic", "boosting")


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


def _metrics(y_true, probabilities, training_priors):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    prior = np.asarray(training_priors, dtype=float)
    scored = np.isfinite(y) & np.isfinite(p) & np.isfinite(prior)
    total = len(y)
    y, p, prior = y[scored].astype(int), p[scored], prior[scored]
    predictions = (p >= 0.5).astype(int)
    both_classes = len(np.unique(y)) == 2
    return {
        "accuracy": float(accuracy_score(y, predictions)) if len(y) else None,
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)) if both_classes else None,
        "brier_score": float(np.mean((p - y) ** 2)) if len(y) else None,
        "majority_class_baseline_accuracy": float(np.mean((prior >= .5) == y)) if len(y) else None,
        "baseline_brier_score": float(np.mean((prior - y) ** 2)) if len(y) else None,
        "test_bars": total,
        "test_samples": int(len(y)),
        "test_up_rate": float(np.mean(y)) if len(y) else None,
        "roc_auc": float(roc_auc_score(y, p)) if both_classes else None,
    }


def _monthly_metrics(oof):
    result = {}
    months = pd.to_datetime(oof["timestamp"], utc=True).dt.strftime("%Y-%m")
    for month, rows in oof.groupby(months):
        result[month] = _metrics(rows["target"], rows["probability"], rows["training_prior"])
    return result


def signal_from_probability(probability: float) -> str:
    if probability >= 0.55:
        return "UP"
    if probability <= 0.45:
        return "DOWN"
    return "NO_CLEAR_EDGE"


def predicted_direction(probability: float) -> str:
    return "UP" if probability >= 0.5 else "DOWN"


def model_path(model_dir: str | Path, symbol: str, target: str, model_name: str) -> Path:
    symbol_key = symbol.replace("/", "").replace(":", "").replace("-", "")
    return Path(model_dir) / f"{symbol_key}__{target}__{model_name}.joblib"


def _save_artifact(path, payload):
    with atomic_output_path(path) as temp:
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
):
    if folds < 2:
        raise ValueError("folds must be at least 2")
    features = make_features(candles)
    latest_features = _latest_features(features, symbol)
    labels = make_labels(candles, target=target, min_move_bps=min_move_bps)
    metadata = pd.DataFrame({
        "timestamp": pd.to_datetime(candles["timestamp"], utc=True),
    })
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
            train = dataset.iloc[: start - 1].dropna(subset=[*FEATURE_COLUMNS, "target"])
            test = dataset.iloc[start:end]

            fitted = _fit_calibrated_model(name, train)
            part = test[["timestamp", "target"]].copy()
            training_prior = float(train["target"].mean())
            part["training_prior"] = training_prior
            part["probability"] = np.nan
            valid = test[FEATURE_COLUMNS].dropna()
            if not valid.empty:
                part.loc[valid.index, "probability"] = fitted.predict_proba(valid)[:, 1]
            fold_metrics = _metrics(part["target"], part["probability"], part["training_prior"])
            fold_reports.append({"fold": fold + 1, "training_up_rate": training_prior, **fold_metrics})
            oof_parts.append(part)

        oof = pd.concat(oof_parts).sort_values("timestamp").reset_index(drop=True)
        oof_by_model[name] = oof

        final_training = dataset.dropna(subset=[*FEATURE_COLUMNS, "target"])
        final_model = _fit_calibrated_model(name, final_training)
        latest_probability = float(
            final_model.predict_proba(latest_features[FEATURE_COLUMNS])[:, 1][0]
        )
        if model_dir is not None:
            _save_artifact(model_path(model_dir, symbol, target, name), {
                "model": final_model,
                "feature_columns": FEATURE_COLUMNS,
                "model_name": name,
                "symbol": symbol,
                "target": target,
                "validation_id": validation_id,
                "training_first_open": pd.Timestamp(candles["timestamp"].iloc[0]).isoformat(),
                "trained_through": (pd.Timestamp(candles["timestamp"].iloc[-1]) + FIVE_MINUTES).isoformat(),
                "min_move_bps": min_move_bps,
            })

        model_reports[name] = {
            "walk_forward_metrics": _metrics(oof["target"], oof["probability"], oof["training_prior"]),
            "monthly_metrics": _monthly_metrics(oof),
            "folds": fold_reports,
            "latest_prediction": {
                "candle_timestamp": pd.Timestamp(candles["timestamp"].iloc[-1]).isoformat(),
                "estimated_up_probability": latest_probability,
                "estimated_down_probability": 1.0 - latest_probability,
                "signal": signal_from_probability(latest_probability),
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
    return {
        "report": {
            "models": model_reports,
            "ensemble": {
                "walk_forward_metrics": _metrics(ensemble["target"], ensemble["probability"], ensemble["training_prior"]),
                "monthly_metrics": _monthly_metrics(ensemble),
                "latest_up_probability": latest_probability,
                "latest_down_probability": 1.0 - latest_probability,
                "latest_signal": signal_from_probability(latest_probability),
            },
        },
    }


def run_direction_research(
    candles: pd.DataFrame,
    model_name: str = "both",
    target: str = "forward_5m_return",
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
    result = _evaluate_target(history, target, symbol, names, folds, min_move_bps, model_dir, validation_id)
    return {"symbol": symbol, "target": target, "history_bars": len(history), **result["report"]}


def run_multi_symbol_research(
    candles_by_symbol: dict[str, pd.DataFrame],
    model_name: str = "both",
    folds: int = 4,
    min_move_bps: float = 0.0,
    model_dir: str | Path = "models",
) -> dict:
    """Train and validate prediction models for multiple symbols and both targets."""
    if model_name not in ("both", *MODEL_NAMES):
        raise ValueError("model_name must be both, logistic, or boosting")
    if not candles_by_symbol:
        raise ValueError("At least one symbol is required")
    names = list(MODEL_NAMES) if model_name == "both" else [model_name]
    symbol_results = {}

    for symbol, source in candles_by_symbol.items():
        candles = closed_5m_history(source)
        validation_id = uuid4().hex
        target_results = {}
        for target in TARGETS:
            evaluated = _evaluate_target(
                candles, target, symbol, names, folds, min_move_bps, model_dir, validation_id
            )
            target_results[target] = evaluated["report"]

        color = make_labels(candles, "next_candle_color", min_move_bps)
        forward = make_labels(candles, "forward_5m_return", min_move_bps)
        comparable = color.notna() & forward.notna()
        history_days = len(candles) / 288
        symbol_results[symbol] = {
            "history": {
                "bars": len(candles),
                "days": round(history_days, 2),
                "first_open": candles["timestamp"].iloc[0].isoformat(),
                "last_open": candles["timestamp"].iloc[-1].isoformat(),
                "last_close": (candles["timestamp"].iloc[-1] + FIVE_MINUTES).isoformat(),
                "meets_90_day_recommendation": len(candles) >= 90 * 288,
            },
            "targets": target_results,
            "target_agreement": {
                "comparable_bars": int(comparable.sum()),
                "fraction": float(color[comparable].eq(forward[comparable]).mean()) if comparable.any() else None,
            },
            "validation_id": validation_id,
        }

    return {
        "exchange": "Binance Spot",
        "timeframe": "5m",
        "symbols": symbol_results,
        "configuration": {
            "models": names,
            "targets": list(TARGETS),
            "walk_forward_folds": folds,
            "min_move_bps": min_move_bps,
            "recommended_history_days": 90,
        },
        "warning": "Predictions are research estimates, not guarantees. Historical validation does not prove future performance.",
    }


def required_history_start(model_dir: str | Path, symbol: str) -> pd.Timestamp:
    starts = []
    for target in TARGETS:
        for name in MODEL_NAMES:
            path = model_path(model_dir, symbol, target, name)
            if path.exists():
                artifact = joblib.load(path)
                starts.append(pd.Timestamp(artifact["training_first_open"]))
    if not starts:
        raise ValueError(f"{symbol}: train prediction models before running predict")
    return min(starts)


def predict_latest_from_artifacts(
    candles: pd.DataFrame,
    symbol: str,
    model_dir: str | Path,
    model_names: list[str] | None = None,
) -> dict:
    """Predict both five-minute targets using trained models; no refit occurs."""
    candles = closed_5m_history(candles)
    available = [
        name for name in MODEL_NAMES
        if all(model_path(model_dir, symbol, target, name).exists() for target in TARGETS)
    ]
    names = model_names or available
    if not names or len(set(names)) != len(names) or not set(names).issubset(available):
        raise ValueError(f"{symbol}: matching trained models for both targets are required")

    artifacts = {
        (target, name): joblib.load(model_path(model_dir, symbol, target, name))
        for target in TARGETS for name in names
    }
    validation_ids = {item["validation_id"] for item in artifacts.values()}
    first_opens = {pd.Timestamp(item["training_first_open"]) for item in artifacts.values()}
    trained_through = {pd.Timestamp(item["trained_through"]) for item in artifacts.values()}
    if len(validation_ids) != 1 or len(first_opens) != 1 or len(trained_through) != 1:
        raise ValueError(f"{symbol}: model artifacts do not belong to the same training run")

    first_open = next(iter(first_opens))
    if candles["timestamp"].iloc[0] > first_open:
        raise ValueError(f"{symbol}: prediction requires history from {first_open}")
    candles = candles.loc[candles["timestamp"] >= first_open].reset_index(drop=True)
    if candles.empty or candles["timestamp"].iloc[0] != first_open:
        raise ValueError(f"{symbol}: required training history is incomplete")
    candle_open = candles["timestamp"].iloc[-1]
    feature_close = candle_open + FIVE_MINUTES
    if feature_close < next(iter(trained_through)):
        raise ValueError(f"{symbol}: model was trained after this prediction cutoff")

    latest = _latest_features(make_features(candles), symbol)
    predictions = {}
    thresholds = {float(item["min_move_bps"]) for item in artifacts.values()}
    if len(thresholds) != 1:
        raise ValueError(f"{symbol}: model targets use different neutral thresholds")
    for target in TARGETS:
        model_probabilities = {}
        for name in names:
            artifact = artifacts[(target, name)]
            probability = float(
                artifact["model"].predict_proba(latest[artifact["feature_columns"]])[:, 1][0]
            )
            model_probabilities[name] = probability
        average = float(np.mean(list(model_probabilities.values())))
        predictions[target] = {
            "up_probability": average,
            "down_probability": 1.0 - average,
            "predicted_direction": predicted_direction(average),
            "signal": signal_from_probability(average),
            "model_probabilities": model_probabilities,
        }

    directions = [predictions[target]["predicted_direction"] for target in TARGETS]
    predictions["combined_signal"] = directions[0] if directions[0] == directions[1] else "MIXED"
    predictions["symbol"] = symbol
    predictions["candle_timestamp"] = candle_open.isoformat()
    predictions["target_open_time"] = feature_close.isoformat()
    predictions["target_close_time"] = (feature_close + FIVE_MINUTES).isoformat()
    predictions["min_move_bps"] = next(iter(thresholds))
    predictions["validation_id"] = next(iter(validation_ids))
    return predictions
