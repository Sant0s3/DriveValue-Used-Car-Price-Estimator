"""Verify persisted DriveValue artifacts against a freshly refitted estimator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from train import (
    as_log_target,
    build_estimator,
    build_feature_table,
    deduplicate_listings,
    load_config,
    split_dataset,
)


def fetch_artifacts(cfg: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    run_dir = Path("runs") / cfg["run_name"]
    metrics_path = run_dir / "metrics.json"
    model_path = run_dir / "model.joblib"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    model = joblib.load(model_path)
    return metrics, model


def print_metadata(metrics: dict[str, Any]) -> None:
    saved_version = metrics.get("versions", {}).get("scikit-learn", "unknown")
    print(f"Saved scikit-learn version: {saved_version}")
    print(f"Current scikit-learn version: {sklearn.__version__}")
    print("Saved final model settings:", metrics["final_model"])


def prepare_training_split(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    raw_df = pd.read_csv(cfg["data_path"])
    cleaned, _ = deduplicate_listings(raw_df)
    features = build_feature_table(
        cleaned,
        ref_year=cfg["reference_year"],
        km_cap=cfg["max_km_driven"],
    )
    X_train, _, y_train, _ = split_dataset(features, cfg)
    return X_train, y_train


def fit_reference_model(
    cfg: dict[str, Any],
    metrics: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Any:
    spec = metrics["final_model"]
    estimator = build_estimator(
        seed=int(metrics["seed"]),
        degree=int(spec["degree"]),
        alpha=float(spec["alpha"]),
        min_freq=int(cfg["min_category_count"]),
    )
    if spec.get("log_target"):
        estimator = as_log_target(estimator)
    estimator.fit(X_train, y_train)
    return estimator


def assert_prediction_parity(saved_model: Any, fresh_model: Any, X_train: pd.DataFrame) -> None:
    saved_preds = saved_model.predict(X_train)
    fresh_preds = fresh_model.predict(X_train)
    max_diff = float(np.max(np.abs(saved_preds - fresh_preds)))

    print(f"Largest absolute difference on {len(X_train)} training rows: {max_diff}")
    print("Identical predictions:", bool(np.array_equal(saved_preds, fresh_preds)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reload and verify a saved DriveValue model.")
    parser.add_argument("--config", default="config.json", help="Path to JSON configuration file.")
    return parser.parse_args()


def main(config_path: str | Path = "config.json") -> None:
    cfg = load_config(config_path)
    metrics, saved_model = fetch_artifacts(cfg)
    print_metadata(metrics)

    X_train, y_train = prepare_training_split(cfg)
    fresh_model = fit_reference_model(cfg, metrics, X_train, y_train)
    assert_prediction_parity(saved_model, fresh_model, X_train)


if __name__ == "__main__":
    args = parse_args()
    main(args.config)