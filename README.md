# DriveValue — Used-Car Listing Price Estimator

**Author:** Abdelrahman Mohamed  
**Track:** Course 3 · Independent Project 5 (Core Machine Learning)

DriveValue is a reproducible, leakage-safe regression workflow built for dealership buyers to benchmark used-car asking prices before submitting an offer. It pairs deterministic pre-split data auditing with a scikit-learn `ColumnTransformer` + `Pipeline`, cross-validated model selection, segment-level out-of-fold error analysis, and a standalone reload-verification script.

> **Segment-level error report:** Full out-of-fold error diagnostics, segment breakdowns, and buyer guardrails are documented in [`error_analysis_report.md`](error_analysis_report.md).

---

## Key Outcomes (Held-Out Test Set, n = 1,382)

| Evaluation Metric | Median Baseline | Final DriveValue Pipeline | Relative Change |
| --- | ---: | ---: | ---: |
| **MAE** | 264,579 INR | **84,127 INR** | **-68.2%** |
| **RMSE** | 482,359 INR | **157,345 INR** | -67.4% |
| **MAPE** | 79.0% | **18.6%** | -60.4 pp |
| **R²** | -0.0516 | **0.8881** | +0.9397 |

* **Headline CV MAE (5-fold, n = 5,525):** **89,974 ± 5,556 INR**
* **Headline Test MAE (n = 1,382):** **84,127 INR** (zero negative predictions)
* **Governing benchmark:** Cross-validated MAE is treated as the primary performance estimate because test-set output was observed once during early audit debugging (detailed under [Audit & Split Evolution](#audit--split-evolution)).

---

## Contents

1. [Dataset & Licensing](#dataset--licensing)
2. [Problem Framing & Feature Justification](#problem-framing--feature-justification)
3. [Data Audit & Deterministic Cleaning](#data-audit--deterministic-cleaning)
4. [Leakage-Safe Pipeline & Verification Checks](#leakage-safe-pipeline--verification-checks)
5. [Cross-Validated Model Progression](#cross-validated-model-progression)
6. [Hyperparameter Search & One-SE Rule](#hyperparameter-search--one-se-rule)
7. [Feature Selection & Log-Target Hypothesis](#feature-selection--log-target-hypothesis)
8. [Final Held-Out Evaluation](#final-held-out-evaluation)
9. [Quickstart & Reproducibility](#quickstart--reproducibility)
10. [Repository Layout](#repository-layout)
11. [AI Assistance Disclosure](#ai-assistance-disclosure)

---

## Dataset & Licensing

* **Dataset:** `Car details v3.csv` from the [CarDekho Vehicle Dataset on Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) (Nehal Birla).
* **Raw dimensions:** 8,128 rows × 13 columns covering Indian used-car listings.
* **Licensing:** Distributed under ODbL (database) and DbCL (contents), permitting redistribution with attribution; the raw CSV is kept unmodified inside `data/`.
* **Privacy:** Contains listing-level vehicle attributes only—no seller or buyer PII.

---

## Problem Framing & Feature Justification

| Framing Element | Project Specification |
| --- | --- |
| **Prediction target** | `selling_price` (listed price in INR) |
| **Unit of analysis** | One individual used-car listing |
| **Primary business metric** | Mean Absolute Error (MAE in INR), communicating typical miss in currency terms |
| **Reference baseline** | `DummyRegressor(strategy="median")` fit on training rows only |

### Pre-Offer Features

All 11 model inputs are observable by a dealership buyer prior to quoting an offer:

| Engineered / Raw Feature | Derivation | Pre-Offer Availability |
| --- | --- | --- |
| `car_age` | `2020 - year` (anchored to dataset max year `2020`) | Registration year is stated on vehicle documents |
| `km_driven` | `km_driven` (`float`) | Read directly from odometer |
| `mileage` | Leading numeric value parsed from `mileage` | Published manufacturer/listing fuel economy (`kmpl` or `km/kg`) |
| `engine_cc` | Leading numeric value parsed from `engine` | Engine displacement in cubic centimeters |
| `max_power_bhp` | Leading numeric value parsed from `max_power` | Rated peak output in bhp |
| `seats` | `seats` | Physical seating count |
| `brand` | First token of `name` | Manufacturer make |
| `fuel` | `fuel` | Fuel type (`Petrol`, `Diesel`, `CNG`, `LPG`) |
| `seller_type` | `seller_type` | Seller channel (`Individual`, `Dealer`, `Trustmark Dealer`) |
| `transmission` | `transmission` | Gearbox type (`Manual`, `Automatic`) |
| `owner` | `owner` | Ownership tier from registration history |

### Excluded Columns

| Raw Column | Reason for Exclusion |
| --- | --- |
| `name` | High cardinality (2,058 distinct trim strings); condensed to `brand` |
| `torque` | Heterogeneous text formats (`Nm`, `kgm`, and RPM ranges) without a single reliable unit |

No columns are generated post-sale or derived from `selling_price`.

---

## Data Audit & Deterministic Cleaning

Before splitting, `train.py` runs fixed, stateless data-quality checks (no distribution parameters are learned here):

| Audit Finding | Count | Resolution |
| --- | ---: | --- |
| Raw rows | 8,128 | Starting table (13 columns) |
| Exact row duplicates | 1,202 | Dropped prior to train/test split |
| Near-duplicates (identical across all columns except `name`) | 19 | Dropped prior to train/test split |
| Missing `mileage` / `engine` / `seats` | 221 each | Imputed inside CV folds |
| Missing `max_power` | 215 | Imputed inside CV folds |
| `mileage == 0` | 17 | Masked as `NaN` for fold imputation |
| `max_power == 0` or unparseable text | 7 | Masked as `NaN` for fold imputation |
| `km_driven < 1,000` on vehicles aged `>= 2` years | 1 | Masked as `NaN` for fold imputation |
| `km_driven > 1,000,000` (`1,500,000` and `2,360,457`) | 2 | Masked as `NaN` for fold imputation |
| `year > 2020` or `selling_price <= 0` | 0 | No anomalies found |

* **Post-deduplication dataset:** **6,907 unique listings** (zero rows dropped for missing/anomalous feature values).
* **Fuel-economy unit mix:** 7,819 raw rows report `kmpl`, while 88 CNG/LPG rows report `km/kg`; `fuel` is retained so the model can condition on fuel type.

---

## Leakage-Safe Pipeline & Verification Checks

### Train / Test Partition

* Single deterministic split on deduplicated rows: `train_test_split(..., test_size=0.2, random_state=42)`
* **Training set:** 5,525 rows (0 internal duplicates)
* **Held-out test set:** 1,382 rows (0 internal duplicates; 0 overlapping rows with training)

### ColumnTransformer Architecture

All imputers, polynomial expanders, scalers, and encoders sit inside one scikit-learn `Pipeline`:

| Branch | Features | Transformations |
| --- | --- | --- |
| `num` | `car_age`, `km_driven`, `mileage`, `engine_cc`, `max_power_bhp`, `seats` | `SimpleImputer(strategy="median")` → `PolynomialFeatures(degree=...)` → `StandardScaler()` |
| `cat` | `brand`, `fuel`, `seller_type`, `transmission` | `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)` |
| `ord` | `owner` | `SimpleImputer(strategy="most_frequent")` → `OrdinalEncoder(categories=[...], handle_unknown="use_encoded_value", unknown_value=-1)` |

* **Ordinal rank:** `Test Drive Car < First Owner < Second Owner < Third Owner < Fourth & Above Owner`.
* **Rare/unseen brands:** Brands appearing fewer than 20 times in a training fold (13 marques, including Volvo, Jaguar, and Land Rover) map to a shared infrequent bucket, which also absorbs unseen makes at inference time.

### Automated Leakage & Robustness Checks

1. **Scaler isolation:** Fitted `car_age` scaler mean equals **6.587511**, matching `X_train['car_age'].mean()` (**6.587511**) rather than the full 6,907-row mean (**6.583321**).
2. **Unseen-category & missing-value probe:** Scoring a synthetic listing with `engine_cc=NaN` and unseen brand `"Tesla"` succeeds cleanly with a **370,000 INR** estimate.

---

## Cross-Validated Model Progression

All candidates were evaluated on the exact same `KFold(n_splits=5, shuffle=True, random_state=42)` splits (negative scikit-learn scores negated before reporting):

| Candidate Model | CV MAE (INR) | CV RMSE (INR) |
| --- | ---: | ---: |
| Median baseline (`DummyRegressor`) | 281,463 ± 13,053 | 541,157 ± 68,148 |
| Plain `LinearRegression` | 147,914 ± 5,511 | 288,949 ± 42,828 |
| `Ridge(alpha=1.0)` | 148,291 ± 5,369 | 288,609 ± 43,191 |
| `Ridge(alpha=1.0)` + degree-2 polynomial features | 113,851 ± 4,388 | 214,466 ± 26,842 |
| Tuned `Ridge(alpha=10)` + degree-3 polynomial features | 99,310 ± 4,089 | 190,406 ± 24,529 |
| **Final: Tuned `Ridge` (`degree=3, alpha=10`) on `log(price)`** | **89,974 ± 5,556** | **199,345 ± 64,510** |

---

## Hyperparameter Search & One-SE Rule

`GridSearchCV` evaluated `prep__num__poly__degree` ∈ `{1, 2, 3, 4}` × `model__alpha` ∈ `{0.1, 1, 10, 100, 1000}` across 5 folds (**100 fits + 1 refit**):

| Polynomial Degree | Ridge `alpha` | CV MAE (INR) |
| ---: | ---: | ---: |
| 4 | 10 | 98,610 ± 4,343 |
| 3 | 10 | 99,310 ± 4,089 |
| 3 | 1 | 100,105 ± 4,626 |
| 4 | 1 | 100,554 ± 10,020 |

Because `degree=4` sits on the upper grid boundary and improves CV MAE by only 700 INR (well inside the 4,343 INR fold standard deviation), the pipeline applies the **one-standard-error rule** (threshold ≤ 102,953 INR), selecting the lower-complexity interior point **`degree=3`, `alpha=10`**.

---

## Feature Selection & Log-Target Hypothesis

### Univariate Feature Selection (`SelectKBest(f_regression)`)

Tested inside the pipeline across 111 preprocessed columns (25 fits):

| Retained Features (`k`) | 10 | 25 | 50 | 75 | All (111) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **CV MAE (INR)** | 193,084 | 155,823 | 127,656 | 105,325 | **99,310** |

Univariate filtering degraded accuracy at every `k` because polynomial interaction terms lose predictive signal when separated; all 111 features were kept.

### Log-Target Hypothesis (`TransformedTargetRegressor`)

* **Hypothesis:** Wrapping the tuned Ridge pipeline in `log` / `exp` target transformation will shrink heteroscedastic errors on mainstream listings and eliminate the 32 negative out-of-fold price predictions.
* **Result:** 5-fold CV MAE dropped from 99,310 INR to **89,974 INR** (**-9,336 INR**, exceeding fold spread) with **0 negative predictions**. **Accepted.**

---

## Final Held-Out Evaluation

| Model | Test MAE (INR) | Test RMSE (INR) | Test MAPE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| Median baseline | 264,579 | 482,359 | 79.0% | -0.0516 |
| **Final DriveValue model** | **84,127** | **157,345** | **18.6%** | **0.8881** |

### Audit & Split Evolution

During development, the test evaluation block was printed four times. On the initial pass, an extreme odometer record (`2,360,457 km`) caused polynomial extrapolation blow-up, prompting the `km_driven > 1,000,000 -> NaN` audit rule (which also catches `1,500,000 km`). Subsequent refinements—adding the one-SE selection rule and removing 19 near-duplicate listings—were motivated by CV diagnostics rather than test metrics, though deduplication shifted the split so both extreme-odometer records now reside in training. Accordingly, **5-fold CV MAE (89,974 ± 5,556 INR)** is reported as the primary unbiased benchmark.

---

## Quickstart & Reproducibility

### 1. Environment Setup

```bash
# Create and activate virtual environment
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install -r requirements.txt