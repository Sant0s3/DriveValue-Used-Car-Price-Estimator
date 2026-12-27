"""DriveValue training pipeline: leakage-safe regression, CV selection, and OOF diagnostics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_predict,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PolynomialFeatures, StandardScaler

# ---------------------------------------------------------------------------
# Schema & domain rules
# ---------------------------------------------------------------------------
TARGET_COL = "selling_price"
NUM_COLS = ["car_age", "km_driven", "mileage", "engine_cc", "max_power_bhp", "seats"]
CAT_COLS = ["brand", "fuel", "seller_type", "transmission"]
ORD_COLS = ["owner"]

OWNER_RANK = [
    "Test Drive Car",
    "First Owner",
    "Second Owner",
    "Third Owner",
    "Fourth & Above Owner",
]

EXCLUDED_COLS = {
    "name": "2,058 unique trim strings; brand token is extracted instead",
    "torque": "inconsistent units (Nm, kgm, rpm) prevent reliable numeric parsing",
}

SEGMENTS = ["price_band", "age_group", "brand_group"]

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


# ---------------------------------------------------------------------------
# I/O & pre-split preparation
# ---------------------------------------------------------------------------
def load_config(config_path: str | Path = "config.json") -> dict[str, Any]:
    return json.loads(Path(config_path).read_text(encoding="utf-8"))


def parse_leading_float(series: pd.Series) -> pd.Series:
    tokens = series.astype("string").str.strip().str.split().str[0]
    return pd.to_numeric(tokens, errors="coerce")


def deduplicate_listings(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    dedup_exact = df.drop_duplicates()
    non_name_cols = [col for col in df.columns if col != "name"]
    dup_renamed_mask = dedup_exact.duplicated(subset=non_name_cols)
    cleaned = dedup_exact.loc[~dup_renamed_mask].copy()
    return cleaned, int(dup_renamed_mask.sum())


def apply_sanity_masks(frame: pd.DataFrame, ref_year: int, km_cap: float) -> pd.DataFrame:
    out = frame.copy()
    zero_mileage = out["mileage"] == 0
    zero_power = out["max_power_bhp"] == 0
    implausible_low_km = (out["km_driven"] < 1000) & (out["car_age"] >= 2)
    implausible_high_km = out["km_driven"] > km_cap

    out.loc[zero_mileage, "mileage"] = np.nan
    out.loc[zero_power, "max_power_bhp"] = np.nan
    out.loc[implausible_low_km, "km_driven"] = np.nan
    out.loc[implausible_high_km, "km_driven"] = np.nan
    return out


def build_feature_table(raw_df: pd.DataFrame, ref_year: int, km_cap: float) -> pd.DataFrame:
    # Deterministic feature engineering only; no statistics are fit here.
    brands = raw_df["name"].astype("string").str.strip().str.split().str[0]
    base = pd.DataFrame(
        {
            "car_age": ref_year - raw_df["year"],
            "km_driven": raw_df["km_driven"].astype(float),
            "mileage": parse_leading_float(raw_df["mileage"]),
            "engine_cc": parse_leading_float(raw_df["engine"]),
            "max_power_bhp": parse_leading_float(raw_df["max_power"]),
            "seats": raw_df["seats"],
            "brand": brands,
            "fuel": raw_df["fuel"],
            "seller_type": raw_df["seller_type"],
            "transmission": raw_df["transmission"],
            "owner": raw_df["owner"],
            TARGET_COL: raw_df[TARGET_COL].astype(float),
        }
    )
    return apply_sanity_masks(base, ref_year=ref_year, km_cap=km_cap)


def split_dataset(table: pd.DataFrame, cfg: dict[str, Any]):
    X = table.drop(columns=TARGET_COL)
    y = table[TARGET_COL]
    return train_test_split(X, y, test_size=cfg["test_size"], random_state=cfg["seed"])


# ---------------------------------------------------------------------------
# Pipeline construction
# ---------------------------------------------------------------------------
def build_preprocessor(poly_degree: int, min_freq: int) -> ColumnTransformer:
    num_branch = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)),
            ("scale", StandardScaler()),
        ]
    )
    cat_branch = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq)),
        ]
    )
    ord_branch = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[OWNER_RANK],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_branch, NUM_COLS),
            ("cat", cat_branch, CAT_COLS),
            ("ord", ord_branch, ORD_COLS),
        ],
        sparse_threshold=0.0,
    )


def build_estimator(
    seed: int,
    degree: int = 1,
    alpha: float = 1.0,
    min_freq: int = 20,
    regressor: Any | None = None,
    select_k: int | str | None = None,
) -> Pipeline:
    steps: list[tuple[str, Any]] = [("prep", build_preprocessor(degree, min_freq))]
    if select_k is not None:
        steps.append(("select", SelectKBest(score_func=f_regression, k=select_k)))
    chosen_reg = regressor if regressor is not None else Ridge(alpha=alpha, random_state=seed)
    steps.append(("model", chosen_reg))
    return Pipeline(steps)


def as_log_target(estimator: Any) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(regressor=estimator, func=np.log, inverse_func=np.exp)


# ---------------------------------------------------------------------------
# Metrics & segmentation
# ---------------------------------------------------------------------------
def evaluate_cv(model: Any, X: pd.DataFrame, y: pd.Series, cv: KFold) -> dict[str, np.ndarray]:
    res = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error"],
        return_train_score=True,
    )
    return {
        "mae": -res["test_neg_mean_absolute_error"],
        "rmse": -res["test_neg_root_mean_squared_error"],
        "train_mae": -res["train_neg_mean_absolute_error"],
    }


def summarize_scores(arrays: dict[str, np.ndarray]) -> dict[str, list[float]]:
    return {k: [float(v.mean()), float(v.std())] for k, v in arrays.items()}


def compute_oof_errors(model: Any, X: pd.DataFrame, y: pd.Series, cv: KFold) -> pd.DataFrame:
    preds = cross_val_predict(model, X, y, cv=cv)
    frame = X.copy()
    frame["actual"] = y
    frame["predicted"] = preds
    frame["residual"] = frame["actual"] - frame["predicted"]
    frame["abs_error"] = frame["residual"].abs()
    frame["pct_error"] = 100.0 * frame["abs_error"] / frame["actual"]
    return frame


def attach_segments(oof: pd.DataFrame, min_brand_rows: int) -> pd.DataFrame:
    out = oof.copy()
    out["price_band"] = pd.cut(
        out["actual"],
        bins=[0, 200_000, 400_000, 700_000, 1_500_000, np.inf],
        right=False,
        labels=["under 200k", "200k-400k", "400k-700k", "700k-1.5M", "1.5M and up"],
    )
    out["age_group"] = pd.cut(
        out["car_age"],
        bins=[-1, 3, 7, 11, np.inf],
        labels=["0-3 years", "4-7 years", "8-11 years", "12+ years"],
    )
    counts = out["brand"].value_counts()
    common_mask = out["brand"].map(counts) >= min_brand_rows
    out["brand_group"] = out["brand"].where(common_mask, "Other brands")
    return out


def segment_summary(oof: pd.DataFrame, col: str) -> pd.DataFrame:
    tbl = oof.groupby(col, observed=True).agg(
        n=("residual", "size"),
        MAE=("abs_error", "mean"),
        pct_error=("pct_error", "mean"),
        bias=("residual", "mean"),
    )
    tbl[["MAE", "bias"]] = tbl[["MAE", "bias"]].round().astype(int)
    tbl["pct_error"] = tbl["pct_error"].round(1)
    return tbl


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def write_plot(fig: plt.Figure, out_path: Path) -> None:
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_path)


def render_residual_chart(oof: pd.DataFrame, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(oof["predicted"] / 1000.0, oof["residual"] / 1000.0, s=6, alpha=0.3, color="#2a6fb0")
    ax.axhline(0, color="#444444", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Predicted price (thousand INR)")
    ax.set_ylabel("Residual = actual - predicted (thousand INR)")
    write_plot(fig, out_path)


def render_learning_curve(curve_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(curve_df["train_size"], curve_df["train_MAE"] / 1000.0, marker="o", label="training error")
    ax.plot(
        curve_df["train_size"],
        curve_df["val_MAE"] / 1000.0,
        marker="o",
        label="validation error (5-fold CV)",
    )
    ax.set_title("Learning curve of the final model (training data only)")
    ax.set_xlabel("Number of training rows")
    ax.set_ylabel("MAE (thousand INR)")
    ax.legend()
    write_plot(fig, out_path)


# ---------------------------------------------------------------------------
# Experiment stages
# ---------------------------------------------------------------------------
def log_data_audit(raw_df: pd.DataFrame, ref_year: int, km_cap: float) -> None:
    print("Rows:", len(raw_df), "| columns:", raw_df.shape[1])
    audit_df = pd.DataFrame({"dtype": raw_df.dtypes.astype(str), "missing": raw_df.isna().sum()})
    print(audit_df.to_string())
    print("Duplicate rows (all 13 columns equal):", raw_df.duplicated().sum())

    power_vals = parse_leading_float(raw_df["max_power"])
    mileage_vals = parse_leading_float(raw_df["mileage"])
    print("Impossible values set to missing:")
    print("  mileage = 0:", (mileage_vals == 0).sum())
    print("  max_power = 0 or no number:", ((power_vals == 0) | (power_vals.isna() & raw_df["max_power"].notna())).sum())
    print(
        "  km_driven under 1,000 on a car 2+ years old:",
        ((raw_df["km_driven"] < 1000) & (ref_year - raw_df["year"] >= 2)).sum(),
    )
    high_km = sorted(raw_df.loc[raw_df["km_driven"] > km_cap, "km_driven"].unique().tolist())
    print(f"  km_driven above {km_cap:,}:", (raw_df["km_driven"] > km_cap).sum(), high_km)
    print("  year after the reference year:", (raw_df["year"] > ref_year).sum())
    print("  selling_price <= 0:", (raw_df[TARGET_COL] <= 0).sum())
    units = raw_df["mileage"].astype("string").str.split().str[1].value_counts().to_dict()
    print("Mileage units:", units)
    print("Removed columns:")
    for col, reason in EXCLUDED_COLS.items():
        print(f"  {col}: {reason}")


def stage_audit_and_features(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("=== 1. Data audit ===")
    raw_df = pd.read_csv(cfg["data_path"])
    log_data_audit(raw_df, cfg["reference_year"], cfg["max_km_driven"])
    cleaned, renamed_dups = deduplicate_listings(raw_df)
    print("Same listing repeated with only the name text changed:", renamed_dups)
    print("Rows after removing duplicates:", len(cleaned))

    features = build_feature_table(cleaned, cfg["reference_year"], cfg["max_km_driven"])
    print("Features:", NUM_COLS + CAT_COLS + ORD_COLS)
    missing = features.isna().sum()
    print("Missing values after the fixed rules:", missing[missing > 0].to_dict())
    return cleaned, features


def stage_split(table: pd.DataFrame, cfg: dict[str, Any]):
    print("\n=== 2. Split ===")
    X_train, X_test, y_train, y_test = split_dataset(table, cfg)
    train_check = X_train.assign(price=y_train)
    test_check = X_test.assign(price=y_test)
    overlap = len(test_check.merge(train_check, how="inner"))
    print("Train rows:", len(X_train), "| test rows:", len(X_test))
    print(
        "Duplicates inside train:",
        train_check.duplicated().sum(),
        "| inside test:",
        test_check.duplicated().sum(),
        "| test rows also in train:",
        overlap,
    )
    return X_train, X_test, y_train, y_test


def stage_preprocessing_check(table: pd.DataFrame, X_train: pd.DataFrame, y_train: pd.Series, cfg: dict[str, Any]) -> None:
    print("\n=== 3. Leakage-safe preprocessing ===")
    pipe = build_estimator(cfg["seed"], min_freq=cfg["min_category_count"])
    pipe.fit(X_train, y_train)
    prep = pipe.named_steps["prep"]
    print("Transformed train shape:", prep.transform(X_train).shape)
    ohe = prep.named_transformers_["cat"].named_steps["onehot"]
    print("Brand columns:", list(ohe.categories_[0]))
    print("Infrequent brands (one shared column):", list(ohe.infrequent_categories_[0]))
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    print(f"Scaler mean_ [car_age]: {scaler.mean_[0]:.6f}")
    print(f"X_train mean [car_age]: {X_train['car_age'].mean():.6f}")
    print(f"Full data mean [car_age]: {table['car_age'].mean():.6f}")


def stage_compare_models(X_train: pd.DataFrame, y_train: pd.Series, cv: KFold, cfg: dict[str, Any]) -> dict[str, Any]:
    print("\n=== 4. Candidate models (5-fold CV on the training set, INR) ===")
    seed = cfg["seed"]
    alpha = cfg["candidate_alpha"]
    degree = cfg["candidate_degree"]
    min_freq = cfg["min_category_count"]

    models = {
        "Baseline (median)": DummyRegressor(strategy="median"),
        "Linear regression": build_estimator(seed, min_freq=min_freq, regressor=LinearRegression()),
        f"Ridge (alpha {alpha})": build_estimator(seed, alpha=alpha, min_freq=min_freq),
        f"Ridge + poly degree {degree} (alpha {alpha})": build_estimator(seed, degree, alpha, min_freq),
    }
    summary: dict[str, Any] = {}
    for label, est in models.items():
        scores = evaluate_cv(est, X_train, y_train, cv)
        summary[label] = summarize_scores(scores)
        print(
            f"{label:36s} MAE {scores['mae'].mean():9,.0f} +/- {scores['mae'].std():7,.0f} | "
            f"RMSE {scores['rmse'].mean():9,.0f} +/- {scores['rmse'].std():7,.0f} | "
            f"train MAE {scores['train_mae'].mean():9,.0f}"
        )
    winner = min(summary, key=lambda k: summary[k]["mae"][0])
    print("Best candidate by CV MAE:", winner)
    return summary


def stage_tune_ridge(X_train: pd.DataFrame, y_train: pd.Series, cv: KFold, cfg: dict[str, Any]):
    print("\n=== 5. Tuning ===")
    grid = cfg["param_grid"]
    combos = math.prod(len(v) for v in grid.values())
    total_fits = combos * cfg["n_splits"]
    print(f"Grid: {grid}")
    print(f"Fits: {total_fits} + 1 refit")

    base_pipe = build_estimator(
        cfg["seed"],
        degree=cfg["candidate_degree"],
        alpha=cfg["candidate_alpha"],
        min_freq=cfg["min_category_count"],
    )
    search = GridSearchCV(
        base_pipe,
        param_grid=grid,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        return_train_score=True,
    )
    search.fit(X_train, y_train)

    ranked = pd.DataFrame(search.cv_results_)
    ranked["MAE"] = (-ranked["mean_test_score"]).round()
    ranked["MAE_std"] = ranked["std_test_score"].round()
    ranked["train_MAE"] = (-ranked["mean_train_score"]).round()
    cols = ["param_model__alpha", "param_prep__num__poly__degree", "MAE", "MAE_std", "train_MAE"]
    print(ranked.sort_values("MAE")[cols].head(5).to_string(index=False))

    best_params = search.best_params_
    best_std = float(search.cv_results_["std_test_score"][search.best_index_])
    best_mae = float(-search.best_score_)
    print("Best params:", best_params, f"| CV MAE {best_mae:,.0f} +/- {best_std:,.0f}")
    for key, vals in grid.items():
        edge = best_params[key] in (min(vals), max(vals))
        print(f"  {key} = {best_params[key]} {'is on the EDGE of' if edge else 'is inside'} {vals}")

    # One-standard-error rule: prefer the simplest model within one CV spread of the best.
    threshold = best_mae + best_std
    eligible = ranked[ranked["MAE"] <= threshold].sort_values(
        ["param_prep__num__poly__degree", "param_model__alpha"], ascending=[True, False]
    )
    degree = int(eligible["param_prep__num__poly__degree"].iloc[0])
    alpha = float(eligible["param_model__alpha"].iloc[0])
    print(f"One-standard-error rule: settings with CV MAE <= {threshold:,.0f} -> lowest degree, then largest alpha")
    print(
        f"Chosen: degree {degree}, alpha {alpha} | CV MAE {eligible['MAE'].iloc[0]:,.0f} "
        f"+/- {eligible['MAE_std'].iloc[0]:,.0f}"
    )
    for key, val in [("model__alpha", alpha), ("prep__num__poly__degree", degree)]:
        edge = val in (min(grid[key]), max(grid[key]))
        print(f"  chosen {key} = {val} {'is on the EDGE of' if edge else 'is inside'} {grid[key]}")

    meta = {
        "best_params": best_params,
        "best_cv_mae": best_mae,
        "fits": total_fits,
        "chosen": {"alpha": alpha, "degree": degree},
    }
    return degree, alpha, meta


def stage_feature_selection(
    fitted_model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
    degree: int,
    alpha: float,
    cfg: dict[str, Any],
) -> dict[str, list[float]]:
    print("\n=== 6. Feature selection (SelectKBest, f_regression) ===")
    k_grid = cfg["select_k"]
    n_feats = fitted_model.named_steps["prep"].transform(X_train).shape[1]
    print("Features after preprocessing:", n_feats, "| fits:", len(k_grid) * cfg["n_splits"])
    pipe = build_estimator(cfg["seed"], degree, alpha, cfg["min_category_count"], select_k="all")
    search = GridSearchCV(pipe, {"select__k": k_grid}, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    search.fit(X_train, y_train)

    summary = {
        str(k): [float(-mean), float(std)]
        for k, mean, std in zip(k_grid, search.cv_results_["mean_test_score"], search.cv_results_["std_test_score"])
    }
    for k, (mean, std) in summary.items():
        print(f"  k = {k:>3}: MAE {mean:9,.0f} +/- {std:7,.0f}")
    print("Best k:", search.best_params_["select__k"])
    return summary


def stage_tuned_diagnostics(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
    run_dir: Path,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    print("\n=== 7. Error analysis of the tuned model (out-of-fold, training rows) ===")
    oof = attach_segments(compute_oof_errors(model, X_train, y_train, cv), cfg["min_segment_n"])
    render_residual_chart(
        oof,
        run_dir / "residuals_tuned.png",
        "Tuned Ridge: out-of-fold residuals vs predicted price (training rows)",
    )
    np_mae = float(np.mean(np.abs(oof["residual"])))
    sk_mae = float(mean_absolute_error(y_train, oof["predicted"]))
    print(f"OOF MAE (NumPy): {np_mae:,.2f} | (scikit-learn): {sk_mae:,.2f}")
    print("Negative predictions:", int((oof["predicted"] < 0).sum()))
    for col in ["price_band", "age_group"]:
        print(segment_summary(oof, col))
    return oof


def stage_log_hypothesis(
    tuned_model: Pipeline,
    tuned_oof: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
    degree: int,
    alpha: float,
    cfg: dict[str, Any],
):
    print("\n=== 8. Hypothesis: model the log of the price ===")
    log_model = as_log_target(build_estimator(cfg["seed"], degree, alpha, cfg["min_category_count"]))
    before = evaluate_cv(tuned_model, X_train, y_train, cv)
    after = evaluate_cv(log_model, X_train, y_train, cv)

    for label, scores in [("Tuned model     ", before), ("log(price) model", after)]:
        print(
            f"{label} MAE {scores['mae'].mean():9,.0f} +/- {scores['mae'].std():7,.0f} | "
            f"RMSE {scores['rmse'].mean():9,.0f} +/- {scores['rmse'].std():7,.0f} | "
            f"folds {np.round(scores['mae']).astype(int)}"
        )

    gain = float(before["mae"].mean() - after["mae"].mean())
    accepted = bool(gain > max(before["mae"].std(), after["mae"].std()))
    print(
        f"Gain: {gain:,.0f} INR | {'ACCEPTED' if accepted else 'REJECTED'} "
        "(the gain must be larger than the fold spread)"
    )

    log_oof = attach_segments(compute_oof_errors(log_model, X_train, y_train, cv), cfg["min_segment_n"])
    for col in SEGMENTS:
        merged = segment_summary(tuned_oof, col)[["n", "MAE", "pct_error"]].join(
            segment_summary(log_oof, col)[["MAE", "pct_error"]].add_suffix("_log")
        )
        print(merged)

    selected_model = log_model if accepted else tuned_model
    selected_oof = log_oof if accepted else tuned_oof
    hypothesis_meta = {
        "before": summarize_scores(before),
        "after": summarize_scores(after),
        "accepted": accepted,
    }
    return selected_model, selected_oof, hypothesis_meta


def stage_final_diagnostics(oof: pd.DataFrame, y_train: pd.Series, raw_df: pd.DataFrame, run_dir: Path) -> dict[str, float]:
    print("\n=== 9. Error analysis of the final model (out-of-fold, training rows) ===")
    render_residual_chart(
        oof,
        run_dir / "residuals_final.png",
        "Final model: out-of-fold residuals vs predicted price (training rows)",
    )
    np_mae = float(np.mean(np.abs(oof["residual"])))
    sk_mae = float(mean_absolute_error(y_train, oof["predicted"]))
    print(f"OOF MAE (NumPy): {np_mae:,.2f} | (scikit-learn): {sk_mae:,.2f} | match: {np.isclose(np_mae, sk_mae)}")
    rmse = float(np.sqrt(np.mean(oof["residual"] ** 2)))
    mape = float(oof["pct_error"].mean())
    print(f"OOF RMSE: {rmse:,.0f} | MAPE: {mape:.1f}%")
    print("Negative predictions:", int((oof["predicted"] < 0).sum()))
    for col in SEGMENTS:
        print(segment_summary(oof, col))

    print("10 largest absolute errors:")
    worst = oof.sort_values("abs_error", ascending=False).head(10).join(raw_df["name"])
    show_cols = [
        "name",
        "car_age",
        "km_driven",
        "fuel",
        "transmission",
        "owner",
        "max_power_bhp",
        "actual",
        "predicted",
        "residual",
        "abs_error",
        "pct_error",
    ]
    print(worst[show_cols].round(1).to_string())

    oof_path = run_dir / "oof_errors.csv"
    oof.to_csv(oof_path, index_label="row", float_format="%.1f")
    print("Saved", oof_path, "| rows:", len(oof))
    return {"MAE": np_mae, "MAPE": mape}


def stage_learning_curve(model: Any, X_train: pd.DataFrame, y_train: pd.Series, cv: KFold, run_dir: Path, cfg: dict[str, Any]) -> None:
    print("\n=== 10. Learning curve (final model family) ===")
    sizes, train_sc, val_sc = learning_curve(
        model,
        X_train,
        y_train,
        cv=cv,
        n_jobs=-1,
        train_sizes=cfg["learning_curve_sizes"],
        scoring="neg_mean_absolute_error",
    )
    curve = pd.DataFrame(
        {
            "train_size": sizes,
            "train_MAE": -train_sc.mean(axis=1),
            "val_MAE": -val_sc.mean(axis=1),
            "val_std": val_sc.std(axis=1),
        }
    ).round(0).astype(int)
    print(curve.to_string(index=False))
    render_learning_curve(curve, run_dir / "learning_curve.png")


def stage_heldout_test(
    final_model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, float]]:
    print("\n=== 11. Final test (used once) ===")
    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    final_model.fit(X_train, y_train)

    report: dict[str, dict[str, float]] = {}
    preds = np.array([])
    for label, est in [("Baseline (median)", baseline), ("Final model", final_model)]:
        preds = est.predict(X_test)
        resid = y_test - preds
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        assert np.isclose(mae, float(np.mean(np.abs(resid))))
        assert np.isclose(rmse, float(np.sqrt(np.mean(resid ** 2))))
        report[label] = {
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": float(np.mean(np.abs(resid) / y_test) * 100.0),
            "R2": float(r2_score(y_test, preds)),
        }

    print(pd.DataFrame(report).T.round({"MAE": 0, "RMSE": 0, "MAPE": 1, "R2": 4}).to_string())
    print("Negative predictions on the test set (final model):", int((preds < 0).sum()))
    pct_drop = 100.0 * (1.0 - report["Final model"]["MAE"] / report["Baseline (median)"]["MAE"])
    print(f"Test MAE is {pct_drop:.1f}% lower than the baseline")
    return report


def stage_persist_and_verify(final_model: Any, metrics: dict[str, Any], X_train: pd.DataFrame, run_dir: Path) -> None:
    print("\n=== 12. Saved run ===")
    model_path = run_dir / "model.joblib"
    metrics_path = run_dir / "metrics.json"
    joblib.dump(final_model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    loaded = joblib.load(model_path)
    print("Saved model and metrics to", run_dir.as_posix())
    print("Reloaded model gives identical predictions:", bool(np.array_equal(loaded.predict(X_train), final_model.predict(X_train))))

    probe = pd.DataFrame(
        [
            {
                "car_age": 6,
                "km_driven": 70000.0,
                "mileage": 18.5,
                "engine_cc": np.nan,
                "max_power_bhp": 85.0,
                "seats": 5.0,
                "brand": "Tesla",
                "fuel": "Petrol",
                "seller_type": "Individual",
                "transmission": "Manual",
                "owner": "First Owner",
            }
        ]
    )
    print(f"Hand-made record (engine_cc missing, brand Tesla never seen): {final_model.predict(probe)[0]:,.0f} INR")


def execute_pipeline(config_path: str | Path = "config.json") -> None:
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)
    _ = rng  # explicit seed initialization for reproducibility auditing

    run_dir = Path("runs") / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_df, table = stage_audit_and_features(cfg)
    X_train, X_test, y_train, y_test = stage_split(table, cfg)
    stage_preprocessing_check(table, X_train, y_train, cfg)

    cv = KFold(n_splits=cfg["n_splits"], shuffle=True, random_state=seed)
    candidate_summary = stage_compare_models(X_train, y_train, cv, cfg)
    degree, alpha, tuning_meta = stage_tune_ridge(X_train, y_train, cv, cfg)

    tuned_model = build_estimator(seed, degree, alpha, cfg["min_category_count"])
    tuned_model.fit(X_train, y_train)
    selection_summary = stage_feature_selection(tuned_model, X_train, y_train, cv, degree, alpha, cfg)

    tuned_oof = stage_tuned_diagnostics(tuned_model, X_train, y_train, cv, run_dir, cfg)
    final_model, final_oof, hypothesis_meta = stage_log_hypothesis(
        tuned_model, tuned_oof, X_train, y_train, cv, degree, alpha, cfg
    )
    oof_summary = stage_final_diagnostics(final_oof, y_train, raw_df, run_dir)
    stage_learning_curve(final_model, X_train, y_train, cv, run_dir, cfg)
    test_summary = stage_heldout_test(final_model, X_train, y_train, X_test, y_test)

    metrics = {
        "run_name": cfg["run_name"],
        "seed": seed,
        "config": cfg,
        "versions": {
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "cv_candidates": candidate_summary,
        "tuning": tuning_meta,
        "feature_selection": selection_summary,
        "hypothesis_log_price": hypothesis_meta,
        "final_model": {"log_target": hypothesis_meta["accepted"], "alpha": alpha, "degree": degree},
        "oof_final": oof_summary,
        "test": test_summary,
    }
    stage_persist_and_verify(final_model, metrics, X_train, run_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the DriveValue price estimator pipeline.")
    parser.add_argument("--config", default="config.json", help="Path to JSON configuration file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    execute_pipeline(args.config)