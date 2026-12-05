"""Time-ordered model evaluation and latest-candle direction estimate."""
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

from .features import FEATURE_COLUMNS, make_features, make_labels


def _new_model(name: str):
    if name == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.5, class_weight="balanced", max_iter=2000, random_state=42
            ),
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


def _metrics(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)
    result = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "majority_class_baseline_accuracy": float(
            max(np.mean(np.asarray(y_true) == 0), np.mean(np.asarray(y_true) == 1))
        ),
        "test_samples": int(len(y_true)),
        "test_up_rate": float(np.mean(y_true)),
    }
    result["roc_auc"] = (
        float(roc_auc_score(y_true, probabilities))
        if len(np.unique(y_true)) == 2
        else None
    )
    return result


def run_direction_research(
    candles: pd.DataFrame,
    model_name: str = "both",
    test_size: float = 0.2,
    min_move_bps: float = 0.0,
    model_dir: str | Path | None = None,
) -> dict:
    """Evaluate a chronological holdout, then refit and estimate the next candle."""
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.1 and 0.5")

    features = make_features(candles)
    labels = make_labels(candles, min_move_bps=min_move_bps)
    dataset = features.join(labels).dropna()
    if len(dataset) < 300:
        raise ValueError(
            f"Need at least 300 usable labelled candles; got {len(dataset)}. "
            "Download more history."
        )

    split = int(len(dataset) * (1.0 - test_size))
    # One-row purge: the last training label would otherwise use the first
    # test candle's close, which is not known at the training cutoff.
    train = dataset.iloc[: split - 1]
    test = dataset.iloc[split:]
    if train["target"].nunique() < 2 or test["target"].nunique() < 2:
        raise ValueError("Train and test periods must each contain both directions")

    names = ["logistic", "boosting"] if model_name == "both" else [model_name]
    latest_features = features.dropna().tail(1)
    if latest_features.empty:
        raise ValueError("Not enough recent candles to calculate the latest features")

    results = {}
    for name in names:
        model = _new_model(name)
        model.fit(train[FEATURE_COLUMNS], train["target"].astype(int))
        test_probabilities = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
        metrics = _metrics(test["target"].astype(int), test_probabilities)

        final_model = _new_model(name)
        final_model.fit(dataset[FEATURE_COLUMNS], dataset["target"].astype(int))
        latest_probability = float(final_model.predict_proba(latest_features[FEATURE_COLUMNS])[:, 1][0])
        if latest_probability >= 0.55:
            signal = "UP"
        elif latest_probability <= 0.45:
            signal = "DOWN"
        else:
            signal = "NO_CLEAR_EDGE"

        if model_dir is not None:
            path = Path(model_dir)
            path.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {"model": final_model, "feature_columns": FEATURE_COLUMNS, "model_name": name},
                path / f"{name}_5m.joblib",
            )

        results[name] = {
            "holdout_metrics": metrics,
            "latest_prediction": {
                "candle_timestamp": pd.Timestamp(candles["timestamp"].iloc[-1]).isoformat(),
                "target_horizon": "next 5-minute candle",
                "estimated_up_probability": latest_probability,
                "estimated_down_probability": 1.0 - latest_probability,
                "signal": signal,
                "decision_band": "UP >= 0.55; DOWN <= 0.45; otherwise NO_CLEAR_EDGE",
            },
        }

    return {
        "market": "spot",
        "target": "next completed 5-minute candle close higher or lower than current close",
        "min_move_bps": float(min_move_bps),
        "usable_labelled_candles": int(len(dataset)),
        "train_samples": int(len(train)),
        "test_samples": int(len(test)),
        "models": results,
        "warning": (
            "Research estimate only. Probabilities may be uncalibrated; "
            "classification accuracy does not imply net profitability. "
            "No live orders are placed."
        ),
    }
