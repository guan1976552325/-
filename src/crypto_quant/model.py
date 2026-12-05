"""Calibrated models and walk-forward validation for short-horizon direction."""
import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
)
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


def signal_from_probability(probability: float) -> str:
    if probability >= 0.55:
        return "UP"
    if probability <= 0.45:
        return "DOWN"
    return "NO_CLEAR_EDGE"


def model_path(model_dir: str | Path, symbol: str, target: str, model_name: str) -> Path:
    symbol_key = symbol.replace("/", "").replace(":", "").replace("-", "")
    return Path(model_dir) / f"{symbol_key}__{target}__{model_name}.joblib"


def _paper_manifest(model_dir, symbol):
    return Path(model_dir) / f"{symbol.replace('/', '')}__paper.json"


def load_paper_manifest(model_dir, symbol):
    path = _paper_manifest(model_dir, symbol)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_artifact(path, payload):
    with atomic_output_path(path) as temp:
        if path.suffix == ".json":
            temp.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        else:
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
    validation_id: str | None = None,
):
    if folds < 2:
        raise ValueError("folds must be at least 2")
    features = make_features(candles)
    latest_features = _latest_features(features, symbol)
    labels = make_labels(candles, target=target, min_move_bps=min_move_bps)
    metadata = pd.DataFrame({
        "timestamp": pd.to_datetime(candles["timestamp"], utc=True),
        "next_open": pd.to_numeric(candles["open"], errors="coerce").shift(-1),
        "next_close": pd.to_numeric(candles["close"], errors="coerce").shift(-1),
    })
    # The test clock is independent of future moves and missing features. Only
    # fitting and scoring direction labels may omit neutral observations.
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
            part = test[["timestamp", "target", "next_open", "next_close"]].copy()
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

        final_model = _fit_calibrated_model(name, dataset.dropna(subset=[*FEATURE_COLUMNS, "target"]))
        latest_probability = float(
            final_model.predict_proba(latest_features[FEATURE_COLUMNS])[:, 1][0]
        )
        if model_dir is not None:
            path = model_path(model_dir, symbol, target, name)
            _save_artifact(path, {
                "model": final_model,
                "feature_columns": FEATURE_COLUMNS,
                "model_name": name,
                "symbol": symbol,
                "target": target,
                "validation_id": validation_id,
            })

        model_reports[name] = {
            "walk_forward_metrics": _metrics(oof["target"], oof["probability"], oof["training_prior"]),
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
                "latest_up_probability": latest_probability,
                "latest_down_probability": 1.0 - latest_probability,
                "latest_signal": signal_from_probability(latest_probability),
            },
        },
        "oof": ensemble,
    }


def _consensus_backtest(color_oof, forward_oof, fee_bps, slippage_bps, initial_capital):
    if not color_oof["timestamp"].equals(forward_oof["timestamp"]) or forward_oof.empty:
        raise ValueError("Both targets must cover the same non-empty test clock")
    if not (0 <= fee_bps < 10000 and 0 <= slippage_bps < 10000 and 0 < initial_capital < np.inf):
        raise ValueError("Invalid fee, slippage or initial capital")
    active = ((color_oof["probability"] >= .55) & (forward_oof["probability"] >= .55)).to_numpy()
    prior = np.r_[False, active[:-1]]
    entries = np.flatnonzero(active & ~prior)
    exits = np.flatnonzero(~active & prior)
    opens = forward_oof["next_open"].to_numpy()
    closes = forward_oof["next_close"].to_numpy()
    buy = (1 + slippage_bps / 10000) * (1 + fee_bps / 10000)
    sell = (1 - slippage_bps / 10000) * (1 - fee_bps / 10000)

    # A position carried from the previous bar also earns the gap to this open.
    gap = opens / np.r_[opens[0], closes[:-1]]
    gross = np.where(prior, gap, 1.0) * np.where(active, closes / opens, 1.0)
    net = gross.copy()
    net[entries] /= buy
    net[exits] *= sell
    if active[-1]:
        net[-1] *= sell
        exits = np.r_[exits, len(active)]  # liquidate at the final test close
    equity = initial_capital * np.cumprod(np.r_[1.0, net])
    drawdown = equity / np.maximum.accumulate(equity) - 1.0
    exit_prices = np.r_[opens, closes[-1]][exits]
    trade_returns = exit_prices * sell / (opens[entries] * buy) - 1
    pnl = equity[entries] * trade_returns
    gains = float(pnl[pnl > 0].sum())
    losses = float(-pnl[pnl < 0].sum())
    return {
        "trades": len(entries),
        "evaluated_bars": len(active),
        "bars_long": int(active.sum()),
        "gross_return": float(np.prod(gross) - 1),
        "win_rate": float(np.mean(trade_returns > 0)) if len(trade_returns) else 0.0,
        "total_net_return": float(equity[-1] / initial_capital - 1.0),
        "max_drawdown": float(drawdown.min()),
        "profit_factor": gains / losses if losses > 0 else None,
        "buy_and_hold_return": float(closes[-1] * sell / (opens[0] * buy) - 1),
        "round_trip_cost_bps": 2.0 * (fee_bps + slippage_bps),
        "initial_capital": float(initial_capital),
        "note": "Ungated spot long/cash simulation at next opens, liquidated at final close. Drawdown uses bar closes.",
    }


def _paper_gate(targets, backtest):
    reasons = []
    for target, report in targets.items():
        m = report["ensemble"]["walk_forward_metrics"]
        if not m["test_samples"] or m["accuracy"] <= m["majority_class_baseline_accuracy"]:
            reasons.append(f"{target}:accuracy")
        if not m["test_samples"] or m["brier_score"] >= m["baseline_brier_score"]:
            reasons.append(f"{target}:brier")
    if not backtest["trades"] or backtest["total_net_return"] <= 0:
        reasons.append("spot_net_return")
    return {"eligible": not reasons, "failed_checks": reasons}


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
    names = list(MODEL_NAMES) if model_name == "both" else [model_name]
    result = _evaluate_target(closed_5m_history(candles), target, symbol, names, folds, min_move_bps, model_dir)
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

    cutoff = pd.Timestamp.now(tz="UTC")
    for symbol, candles in candles_by_symbol.items():
        candles = closed_5m_history(candles, cutoff)
        validation_id = uuid4().hex
        target_results = {}
        target_oof = {}
        for target in TARGETS:
            evaluated = _evaluate_target(
                candles, target, symbol, names, folds, min_move_bps, model_dir, validation_id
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
        gate = _paper_gate(target_results, paper)
        first_open = candles["timestamp"].iloc[0].isoformat()
        trained_through = (candles["timestamp"].iloc[-1] + FIVE_MINUTES).isoformat()
        if model_dir is not None:
            _save_artifact(_paper_manifest(model_dir, symbol), {
                "validation_id": validation_id, "models": names,
                "first_open": first_open, "trained_through": trained_through,
                "min_move_bps": min_move_bps, **gate,
            })
        color = target_oof["next_candle_color"]["target"]
        forward = target_oof["forward_5m_return"]["target"]
        comparable = color.notna() & forward.notna()
        symbol_results[symbol] = {
            "history": {
                "bars": len(candles), "first_open": first_open,
                "last_open": candles["timestamp"].iloc[-1].isoformat(), "last_close": trained_through,
            },
            "targets": target_results,
            "consensus_paper_backtest": paper,
            "target_agreement": {
                "comparable_bars": int(comparable.sum()),
                "fraction": float(color[comparable].eq(forward[comparable]).mean()) if comparable.any() else None,
            },
            "paper_validation": gate,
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
            "The historical simulation assumes next-open fills and fixed costs. Delayed paper forecasts cannot claim those fills. "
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
    manifest = load_paper_manifest(model_dir, symbol)
    names = model_names or manifest.get("models") or [
        n for n in MODEL_NAMES if all(model_path(model_dir, symbol, t, n).exists() for t in TARGETS)
    ]
    if not names:
        raise ValueError(f"{symbol}: train models before running paper predictions")
    if len(set(names)) != len(names) or not set(names).issubset(MODEL_NAMES):
        raise ValueError("Expected distinct supported model names")
    candles = closed_5m_history(candles)
    candle_open = candles["timestamp"].iloc[-1]
    feature_close = candle_open + FIVE_MINUTES
    if manifest and feature_close < pd.Timestamp(manifest["trained_through"]):
        raise ValueError(f"{symbol}: model was trained after this prediction cutoff")
    if manifest:
        first_open = pd.Timestamp(manifest["first_open"])
        if candles["timestamp"].iloc[0] > first_open:
            raise ValueError(f"{symbol}: recursive features need history from {first_open}")
        candles = candles.loc[candles["timestamp"] >= first_open]
    latest = _latest_features(make_features(candles), symbol)
    validated = bool(manifest) and set(names) == set(manifest["models"])
    predictions = {}
    for target in TARGETS:
        probabilities = []
        for name in names:
            artifact = joblib.load(model_path(model_dir, symbol, target, name))
            if manifest and artifact.get("validation_id") != manifest["validation_id"]:
                raise ValueError(f"{symbol}: model files do not match validation; rerun research")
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
    eligible = validated and manifest["eligible"]
    predictions["validation_status"] = "UNVERIFIED"
    if validated:
        predictions["validation_status"] = "PASS" if eligible else "FAIL"
    predictions["validation_id"] = manifest.get("validation_id")
    predictions["min_move_bps"] = manifest.get("min_move_bps")
    predictions["paper_action"] = "LONG" if eligible and consensus == "UP" else "NO_TRADE"
    predictions["candle_timestamp"] = candle_open.isoformat()
    predictions["target_open_time"] = feature_close.isoformat()
    predictions["target_close_time"] = (feature_close + FIVE_MINUTES).isoformat()
    return predictions
