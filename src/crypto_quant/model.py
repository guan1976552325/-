"""Calibrated models and walk-forward validation for short-horizon direction."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS, TARGETS, make_features, make_labels

MODEL_NAMES = ("logistic", "boosting")


class ProbabilityCalibratedModel:
    """Chronological holdout sigmoid calibration wrapped around a classifier."""

    def __init__(self, base_model, calibrator):
        self.base_model = base_model
        self.calibrator = calibrator
        self.classes_ = np.array([0, 1])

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
    if len(train) - calibration_size < 100:
        raise ValueError("Not enough historical samples for chronological calibration")

    core = train.iloc[:-calibration_size]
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


def _metrics(y_true, probabilities):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    predictions = (p >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "brier_score": float(brier_score_loss(y, p)),
        "majority_class_baseline_accuracy": float(max(np.mean(y == 0), np.mean(y == 1))),
        "test_samples": int(len(y)),
        "test_up_rate": float(np.mean(y)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
    }


def signal_from_probability(probability: float) -> str:
    if probability >= 0.55:
        return "UP"
    if probability <= 0.45:
        return "DOWN"
    return "NO_CLEAR_EDGE"


def model_path(model_dir: str | Path, symbol: str, target: str, model_name: str) -> Path:
    symbol_key = symbol.replace("/", "").replace(":", "").replace("-", "")
    return Path(model_dir) / f"{symbol_key}__{target}__{model_name}.joblib"


def _evaluate_target(
    candles: pd.DataFrame,
    target: str,
    symbol: str,
    model_names: list[str],
    folds: int,
    min_move_bps: float,
    model_dir: str | Path | None,
):
    features = make_features(candles)
    labels = make_labels(candles, target=target, min_move_bps=min_move_bps)
    metadata = pd.DataFrame({
        "timestamp": pd.to_datetime(candles["timestamp"], utc=True),
        "current_close": pd.to_numeric(candles["close"], errors="coerce"),
        "next_open": pd.to_numeric(candles["open"], errors="coerce").shift(-1),
        "next_close": pd.to_numeric(candles["close"], errors="coerce").shift(-1),
    })
    metadata["forward_return"] = metadata["next_close"] / metadata["current_close"] - 1.0
    metadata["next_candle_return"] = metadata["next_close"] / metadata["next_open"] - 1.0
    dataset = features.join(labels).join(metadata).dropna()
    if len(dataset) < 500:
        raise ValueError(
            f"{symbol} {target}: need at least 500 usable labelled candles; got {len(dataset)}"
        )

    initial_train = max(300, int(len(dataset) * 0.5))
    if initial_train >= len(dataset) - 50:
        raise ValueError(f"{symbol} {target}: not enough rows for walk-forward testing")
    fold_width = max(1, (len(dataset) - initial_train) // folds)
    latest_features = features.dropna().tail(1)
    if latest_features.empty:
        raise ValueError(f"{symbol}: insufficient rows to calculate current features")

    model_reports = {}
    oof_by_model = {}
    for name in model_names:
        oof_parts = []
        fold_reports = []
        for fold in range(folds):
            start = initial_train + fold * fold_width
            end = len(dataset) if fold == folds - 1 else min(len(dataset), start + fold_width)
            if start >= len(dataset) or end <= start:
                continue
            train = dataset.iloc[: start - 1]  # purge the label touching the test window
            test = dataset.iloc[start:end]
            if train["target"].nunique() < 2 or test["target"].nunique() < 2:
                continue

            fitted = _fit_calibrated_model(name, train)
            probabilities = fitted.predict_proba(test[FEATURE_COLUMNS])[:, 1]
            fold_metrics = _metrics(test["target"].astype(int), probabilities)
            fold_reports.append({"fold": fold + 1, **fold_metrics})
            part = test[[
                "timestamp", "target", "forward_return", "next_candle_return",
                "current_close", "next_open", "next_close",
            ]].copy()
            part["probability"] = probabilities
            oof_parts.append(part)

        if not oof_parts:
            raise ValueError(f"{symbol} {target} {name}: no valid walk-forward folds")
        oof = pd.concat(oof_parts).sort_values("timestamp").reset_index(drop=True)
        oof_by_model[name] = oof

        final_model = _fit_calibrated_model(name, dataset)
        latest_probability = float(
            final_model.predict_proba(latest_features[FEATURE_COLUMNS])[:, 1][0]
        )
        if model_dir is not None:
            path = model_path(model_dir, symbol, target, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({
                "model": final_model,
                "feature_columns": FEATURE_COLUMNS,
                "model_name": name,
                "symbol": symbol,
                "target": target,
            }, path)

        model_reports[name] = {
            "walk_forward_metrics": _metrics(oof["target"], oof["probability"]),
            "folds": fold_reports,
            "latest_prediction": {
                "candle_timestamp": pd.Timestamp(candles["timestamp"].iloc[-1]).isoformat(),
                "estimated_up_probability": latest_probability,
                "estimated_down_probability": 1.0 - latest_probability,
                "signal": signal_from_probability(latest_probability),
            },
        }

    ensemble = oof_by_model[model_names[0]][[
        "timestamp", "target", "forward_return", "next_candle_return",
        "current_close", "next_open", "next_close",
    ]].copy()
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
                "walk_forward_metrics": _metrics(ensemble["target"], ensemble["probability"]),
                "latest_up_probability": latest_probability,
                "latest_down_probability": 1.0 - latest_probability,
                "latest_signal": signal_from_probability(latest_probability),
            },
        },
        "oof": ensemble,
    }


def _consensus_backtest(color_oof, forward_oof, fee_bps, slippage_bps, initial_capital):
    merged = color_oof[["timestamp", "probability"]].rename(
        columns={"probability": "p_candle_color"}
    ).merge(
        forward_oof[["timestamp", "probability", "forward_return"]].rename(
            columns={"probability": "p_forward_5m"}
        ),
        on="timestamp",
        how="inner",
    )
    up = (merged["p_candle_color"] >= 0.55) & (merged["p_forward_5m"] >= 0.55)
    down = (merged["p_candle_color"] <= 0.45) & (merged["p_forward_5m"] <= 0.45)
    side = np.where(up, 1, np.where(down, -1, 0))
    active = side != 0
    gross = side * merged["forward_return"].to_numpy()
    round_trip_cost = 2.0 * (fee_bps + slippage_bps) / 10_000.0
    net = np.where(active, gross - round_trip_cost, 0.0)
    equity = initial_capital * np.cumprod(1.0 + net)
    drawdown = equity / np.maximum.accumulate(equity) - 1.0
    trade_returns = net[active]
    gains = float(trade_returns[trade_returns > 0].sum())
    losses = float(-trade_returns[trade_returns < 0].sum())
    return {
        "trades": int(active.sum()),
        "win_rate": float(np.mean(trade_returns > 0)) if len(trade_returns) else 0.0,
        "total_net_return": float(equity[-1] / initial_capital - 1.0) if len(equity) else 0.0,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "profit_factor": gains / losses if losses > 0 else (float("inf") if gains > 0 else 0.0),
        "buy_and_hold_return": float(np.prod(1.0 + merged["forward_return"].to_numpy()) - 1.0),
        "round_trip_cost_bps": float(round_trip_cost * 10_000.0),
        "initial_capital": float(initial_capital),
        "note": "Out-of-fold consensus simulation; assumes close-price entry/exit and fixed round-trip costs.",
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
    """Run walk-forward research for one symbol and one target."""
    if model_name not in ("both", *MODEL_NAMES):
        raise ValueError("model_name must be both, logistic, or boosting")
    if target not in TARGETS:
        raise ValueError(f"target must be one of: {', '.join(TARGETS)}")
    if folds < 2:
        raise ValueError("folds must be at least 2")
    names = list(MODEL_NAMES) if model_name == "both" else [model_name]
    result = _evaluate_target(candles, target, symbol, names, folds, min_move_bps, model_dir)
    return {"symbol": symbol, "target": target, **result["report"]}


def run_multi_symbol_research(
    candles_by_symbol: dict[str, pd.DataFrame],
    model_name: str = "both",
    folds: int = 4,
    min_move_bps: float = 0.0,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    initial_capital: float = 10_000.0,
    model_dir: str | Path = "models",
) -> dict:
    """Research both labels and ensemble models separately for every symbol."""
    if model_name not in ("both", *MODEL_NAMES):
        raise ValueError("model_name must be both, logistic, or boosting")
    if len(candles_by_symbol) < 1:
        raise ValueError("At least one symbol is required")
    names = list(MODEL_NAMES) if model_name == "both" else [model_name]
    symbol_results = {}

    for symbol, candles in candles_by_symbol.items():
        target_results = {}
        target_oof = {}
        for target in TARGETS:
            evaluated = _evaluate_target(
                candles, target, symbol, names, folds, min_move_bps, model_dir
            )
            target_results[target] = evaluated["report"]
            target_oof[target] = evaluated["oof"]
        paper = _consensus_backtest(
            target_oof["next_candle_color"],
            target_oof["forward_5m_return"],
            fee_bps,
            slippage_bps,
            initial_capital / len(candles_by_symbol),
        )
        symbol_results[symbol] = {
            "targets": target_results,
            "consensus_paper_backtest": paper,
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
            "fee_bps_per_side": fee_bps,
            "slippage_bps_per_side": slippage_bps,
            "initial_capital_total": initial_capital,
        },
        "warning": (
            "Research and paper-trading simulation only. Calibrated probabilities are not guarantees. "
            "The historical simulation uses OHLCV close-price fills and fixed costs; real execution can differ. "
            "No live orders are placed."
        ),
    }


def predict_latest_from_artifacts(
    candles: pd.DataFrame,
    symbol: str,
    model_dir: str | Path,
    model_names: list[str] | None = None,
) -> dict:
    """Predict both targets using already-trained models; no refit occurs."""
    names = model_names or list(MODEL_NAMES)
    latest = make_features(candles).dropna().tail(1)
    if latest.empty:
        raise ValueError(f"{symbol}: not enough candles for prediction")
    predictions = {}
    for target in TARGETS:
        probabilities = []
        for name in names:
            artifact = joblib.load(model_path(model_dir, symbol, target, name))
            probability = float(
                artifact["model"].predict_proba(latest[artifact["feature_columns"]])[:, 1][0]
            )
            probabilities.append(probability)
        average = float(np.mean(probabilities))
        predictions[target] = {
            "up_probability": average,
            "down_probability": 1.0 - average,
            "signal": signal_from_probability(average),
        }
    color = predictions["next_candle_color"]["signal"]
    forward = predictions["forward_5m_return"]["signal"]
    consensus = color if color == forward and color in ("UP", "DOWN") else "NO_TRADE"
    predictions["consensus"] = consensus
    predictions["candle_timestamp"] = pd.Timestamp(candles["timestamp"].iloc[-1]).isoformat()
    return predictions
