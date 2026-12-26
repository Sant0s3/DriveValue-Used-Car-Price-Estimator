
"""Reload the saved DriveValue model and check it against a freshly trained one."""

import json
from pathlib import Path

import joblib
import numpy as np
import sklearn

from train import (
    make_model_pipeline,
    read_settings,
    read_listings,
    wrap_log_price,
    build_feature_table,
    drop_repeated_listings,
    make_train_test,
)


def load_saved_run(settings):
    artifacts_path = Path("runs") / settings["run_name"]

    with open(artifacts_path / "metrics.json", encoding="utf-8") as f:
        run_info = json.load(f)

    stored_model = joblib.load(artifacts_path / "model.joblib")

    return run_info, stored_model


def report_run_details(run_info):
    print("Saved scikit-learn version:",
          run_info["versions"]["scikit-learn"])

    print("Current scikit-learn version:",
          sklearn.__version__)

    print("Saved final model settings:",
          run_info["final_model"])


def rebuild_training_data(settings):
    listings = read_listings(settings)

    listings, _ = drop_repeated_listings(listings)

    feature_table = build_feature_table(
        listings,
        settings["reference_year"],
        settings["max_km_driven"],
    )

    train_features, _, train_target, _ = make_train_test(
        feature_table,
        settings,
    )

    return train_features, train_target


def retrain_model(settings, run_info, train_features, train_target):
    model_params = run_info["final_model"]

    new_model = make_model_pipeline(
        run_info["seed"],
        degree=model_params["degree"],
        alpha=model_params["alpha"],
        min_count=settings["min_category_count"],
    )

    if model_params["log_target"]:
        new_model = wrap_log_price(new_model)

    new_model.fit(train_features, train_target)

    return new_model


def compare_predictions(stored_model, new_model, train_features):
    stored_output = stored_model.predict(train_features)
    new_output = new_model.predict(train_features)

    max_gap = np.abs(stored_output - new_output).max()

    print(
        f"Largest absolute difference on "
        f"{len(train_features)} training rows: {max_gap}"
    )

    print(
        "Identical predictions:",
        np.array_equal(stored_output, new_output),
    )


def run_verification():
    settings = read_settings()

    run_info, stored_model = load_saved_run(settings)

    report_run_details(run_info)

    train_features, train_target = rebuild_training_data(settings)

    new_model = retrain_model(
        settings,
        run_info,
        train_features,
        train_target,
    )

    compare_predictions(
        stored_model,
        new_model,
        train_features,
    )


if __name__ == "__main__":
    run_verification()
