::: {align="center"}
# DriveValue

### Used-Car Price Estimator

**A leakage-safe, reproducible machine-learning pipeline for estimating
used-car listing prices.**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Task](https://img.shields.io/badge/Task-Regression-6C5CE7)](#modeling-approach)
[![Status](https://img.shields.io/badge/Project-Completed-2E8B57)](#final-test-results)

**Course 3 · Independent Project 5**

**Author: Abdelrahman Mohamed**
:::

------------------------------------------------------------------------

## Project Overview

DriveValue estimates the listed price of a used car using information
available to a buyer before making an offer. The project compares the
model against a simple median baseline and evaluates performance using
cross-validation, a held-out test set, and segment-level error analysis.

The primary success metric is **Mean Absolute Error (MAE) in Indian
rupees (INR)**: it expresses the typical prediction error in the same
currency as the price. RMSE and percentage error are reported alongside
it.

> **Manager's report:** The full segment-level error analysis is
> available in [`error_analysis_report.md`](error_analysis_report.md).

## Results at a Glance

  Final test metric     Median baseline   DriveValue model
  ------------------- ----------------- ------------------
  **MAE**                   264,579 INR     **84,127 INR**
  **RMSE**                  482,359 INR    **157,345 INR**
  **MAPE**                        79.0%          **18.6%**
  **R²**                        -0.0516         **0.8881**

::: {align="center"}
### 68.2% lower test MAE than the median baseline

**Cross-validated MAE: 89,974 ± 5,556 INR**\
**Test MAE: 84,127 INR**
:::

The test set contains 1,382 listings. The final model's test MAE is
68.2% lower than the baseline's. Cross-validation is treated as the main
performance estimate because the test set was inspected during
development; see [Test-set development
note](#test-set-development-note).

------------------------------------------------------------------------

## Table of Contents

-   [Project Overview](#project-overview)
-   [Results at a Glance](#results-at-a-glance)
-   [Dataset](#dataset)
-   [Problem Framing and Features](#problem-framing-and-features)
-   [Data Audit and Cleaning](#data-audit-and-cleaning)
-   [Modeling Approach](#modeling-approach)
-   [Model Comparison](#model-comparison)
-   [Hyperparameter Tuning](#hyperparameter-tuning)
-   [Feature Selection Experiment](#feature-selection-experiment)
-   [Log-Price Hypothesis](#log-price-hypothesis)
-   [Final Test Results](#final-test-results)
-   [Reproducibility](#reproducibility)
-   [Project Structure](#project-structure)
-   [AI Use](#ai-use)

## Dataset

-   **Source:** [Vehicle dataset by Nehal Birla on
    Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho),
    using `Car details v3.csv`.
-   **Domain:** Used-car listings from CarDekho, India.
-   **Original size:** 8,128 rows and 13 columns.
-   **Licence:** The Kaggle dataset lists the database licence as Open
    Database License (ODbL) and the contents licence as Database
    Contents License (DbCL). Both allow sharing with attribution; the
    raw file is included unchanged in `data/`.
-   **Privacy:** The file contains no personal data about sellers or
    buyers.

AMIT did not provide a used-car dataset in the project activity, so this
public dataset was selected. It meets the project brief's requirements:
at least 3,000 rows, a numeric price target, and at least three numeric
and three categorical features.

## Problem Framing and Features

  --------------------------------------------------------------------------
  Item                                Definition
  ----------------------------------- --------------------------------------
  **Target**                          `selling_price` --- listed price in
                                      Indian rupees (INR)

  **Unit of analysis**                One used-car listing (one car)

  **Primary metric**                  MAE in INR

  **Baseline**                        `DummyRegressor(strategy="median")`,
                                      predicting the training-set median
                                      price for every listing
  --------------------------------------------------------------------------

### Model features

Every selected feature is available before a buyer makes an offer.

  -----------------------------------------------------------------------
  Feature                 Source / transformation Why it is available
  ----------------------- ----------------------- -----------------------
  `car_age`               `2020 - year`           Registration year is on
                                                  the car's papers; 2020
                                                  is the latest year in
                                                  the file

  `km_driven`             `km_driven`             Read from the odometer
                                                  during inspection

  `mileage`               Numeric value parsed    Fuel efficiency from
                          from `mileage`          the specification
                                                  sheet; kmpl or km/kg
                                                  for CNG/LPG

  `engine_cc`             Numeric value parsed    Engine size from the
                          from `engine`           specification sheet

  `max_power_bhp`         Numeric value parsed    Engine power from the
                          from `max_power`        specification sheet

  `seats`                 `seats`                 Visible on the car and
                                                  in its specification

  `brand`                 First word of `name`    Make is known when the
                                                  car is listed

  `fuel`                  `fuel`                  Part of the car's
                                                  specification

  `seller_type`           `seller_type`           Individual or dealer is
                                                  known when the car is
                                                  offered

  `transmission`          `transmission`          Part of the car's
                                                  specification

  `owner`                 `owner`                 Previous-owner
                                                  information comes from
                                                  registration papers
  -----------------------------------------------------------------------

### Excluded source columns

  -----------------------------------------------------------------------
  Column                              Reason
  ----------------------------------- -----------------------------------
  `name`                              Full model name has 2,058 distinct
                                      values; its first word is retained
                                      as `brand`

  `torque`                            Free text mixes Nm, kgm, and rpm
                                      ranges and cannot be reliably
                                      converted into one numeric value
  -----------------------------------------------------------------------

No source column is known only after the sale or calculated from the
target, so no column was removed for target leakage. `year`, `mileage`,
`engine`, and `max_power` are retained through fixed transformations
into numeric features.

## Data Audit and Cleaning

The audit is printed in section 1 of `train.py`.

  -------------------------------------------------------------------------
  Audit check                                Result Treatment
  ------------------------- ----------------------- -----------------------
  Original dataset           8,128 rows, 13 columns ---

  Missing `mileage`                             221 Imputed inside the
                                                    pipeline

  Missing `engine`                              221 Imputed inside the
                                                    pipeline

  Missing `max_power`                           215 Imputed inside the
                                                    pipeline

  Missing `torque`                              222 Column excluded

  Missing `seats`                               221 Imputed inside the
                                                    pipeline

  Exact duplicate rows                        1,202 Removed before
                                                    splitting

  Same listing with changed                      19 Removed before
  name text                                         splitting

  `mileage = 0`                                  17 Set to missing

  `max_power = 0` or no                           7 Set to missing
  number                                            

  `km_driven < 1,000` on a                        1 Set to missing
  car at least 2 years old                          

  `km_driven > 1,000,000`          2 (1,500,000 and Set to missing
                                         2,360,457) 

  `year > 2020`                                   0 No action

  `selling_price <= 0`                            0 No action
  -------------------------------------------------------------------------

After duplicate removal, **6,907 rows** remain. No row is deleted
because of an impossible measurement; the affected value is converted to
missing and imputed.

Mileage units are: - **7,819 rows:** kmpl. - **88 rows:** km/kg for CNG
and LPG cars.

The `fuel` feature identifies which mileage unit applies.

## Modeling Approach

### Train-test split

A single split is performed after duplicate removal:

-   `train_test_split(test_size=0.2, random_state=42)`
-   **Training:** 5,525 rows.
-   **Test:** 1,382 rows.

The split checks report: - 0 duplicate rows inside the training set. - 0
duplicate rows inside the test set. - 0 test rows also present in
training.

### Leakage-safe preprocessing pipeline

A single scikit-learn `Pipeline` combines preprocessing (`prep`) and the
estimator (`model`). Every learned preprocessing step is refitted inside
each cross-validation fold.

  -------------------------------------------------------------------------------------------------------------------------
  Branch                  Columns                 Pipeline steps
  ----------------------- ----------------------- -------------------------------------------------------------------------
  Numeric (`num`)         `car_age`, `km_driven`, `SimpleImputer(strategy="median")` → `PolynomialFeatures(degree=...)` →
                          `mileage`, `engine_cc`, `StandardScaler`
                          `max_power_bhp`,        
                          `seats`                 

  Categorical (`cat`)     `brand`, `fuel`,        `SimpleImputer(strategy="most_frequent")` →
                          `seller_type`,          `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)`
                          `transmission`          

  Ordinal (`ord`)         `owner`                 `SimpleImputer(strategy="most_frequent")` → `OrdinalEncoder`
  -------------------------------------------------------------------------------------------------------------------------

The owner order is:

`Test Drive Car < First < Second < Third < Fourth & Above`

Unknown ordinal values are encoded as `-1`.

Brands with fewer than 20 training listings are grouped into an
infrequent category. This applies to 13 brands, including Jaguar, Volvo,
and Land Rover. A brand not seen during training is routed to the
infrequent category rather than causing an error.

### Leakage and robustness checks

-   **Scaler check:** fitted `car_age` scaler mean = **6.587511**,
    matching the training-set mean (**6.587511**). The mean across all
    6,907 rows is **6.583321**. This confirms that the scaler learned
    from training rows only.
-   **Unseen-category check:** a manually created car record with
    missing `engine_cc` and unseen brand `Tesla` receives a prediction
    of **370,000 INR** without an error.

## Model Comparison

All models are compared on the training set using the same five-fold
cross-validation strategy and the same metrics.

  -----------------------------------------------------------------------
  Model                              CV MAE (INR)           CV RMSE (INR)
  ----------------------- ----------------------- -----------------------
  Median baseline                281,463 ± 13,053        541,157 ± 68,148

  Linear Regression               147,914 ± 5,511        288,949 ± 42,828

  Ridge (`alpha=1.0`)             148,291 ± 5,369        288,609 ± 43,191

  Ridge + Polynomial              113,851 ± 4,388        214,466 ± 26,842
  Features (degree 2,                             
  `alpha=1.0`)                                    

  Tuned Ridge +                    99,310 ± 4,089        190,406 ± 24,529
  Polynomial Features                             
  (degree 3, `alpha=10`)                          

  **Final: tuned model         **89,974 ± 5,556**    **199,345 ± 64,510**
  trained on                                      
  `log(price)`**                                  
  -----------------------------------------------------------------------

One `KFold(n_splits=5, shuffle=True, random_state=42)` object is reused
for model comparison, hyperparameter search, feature selection,
out-of-fold predictions, and the learning curve. Scikit-learn returns
negative error scores; their signs are flipped before reporting.

## Hyperparameter Tuning

`GridSearchCV` searches the full pipeline over:

-   `model__alpha`: `0.1`, `1`, `10`, `100`, `1000`.
-   `prep__num__poly__degree`: `1`, `2`, `3`, `4`.

This gives **20 parameter combinations × 5 folds = 100 fits**, plus one
refit. The script counts and prints the expected fits before starting
the search.

### Top-ranked settings

    Polynomial degree   Ridge alpha       CV MAE (INR)
  ------------------- ------------- ------------------
                    4            10     98,610 ± 4,343
                    3            10     99,310 ± 4,089
                    3             1    100,105 ± 4,626
                    4             1   100,554 ± 10,020

The raw best setting (degree 4, `alpha=10`) is at the edge of the tested
degree range. Its 700 INR gain over degree 3 is much smaller than the
fold spread of 4,343 INR, so it is not strong evidence of a better
model.

The script therefore applies the **one-standard-error rule**. Among
settings within one spread of the best (CV MAE ≤ 102,953), it selects
the lowest polynomial degree and then the largest alpha.

**Selected setting: polynomial degree 3, Ridge alpha 10.** This setting
is inside both search ranges.

## Feature Selection Experiment

`SelectKBest(f_regression)` is tested inside the pipeline after
preprocessing, across the same folds. The preprocessed feature space
contains 111 features; the experiment requires 25 fits.

  Number of selected features (`k`)          10        25        50        75    All (111)
  ----------------------------------- --------- --------- --------- --------- ------------
  CV MAE (INR)                          193,084   155,823   127,656   105,325   **99,310**

Feature selection worsened performance at every tested value of `k`.
Keeping all features performed best. Polynomial terms work together, and
a one-feature-at-a-time score can discard useful combinations.
Therefore, no feature-selection step is included in the final model.

## Log-Price Hypothesis

**Hypothesis stated before testing:** residuals from the tuned model
increase with car price, and the model produces 32 negative price
predictions. Modeling the logarithm of price may reduce MAE and
eliminate negative predictions.

**Result:** CV MAE improves from 99,310 to **89,974 INR**, a reduction
of **9,336 INR**, larger than the fold spread. The final approach
produces **zero negative predictions**.

**Conclusion: Accepted.** Segment-level error details are documented in
[`error_analysis_report.md`](error_analysis_report.md).

## Final Test Results

The final test evaluation uses the 1,382 held-out listings.

  --------------------------------------------------------------------------
  Model               MAE (INR)     RMSE (INR)           MAPE             R²
  -------------- -------------- -------------- -------------- --------------
  Median                264,579        482,359          79.0%        -0.0516
  baseline                                                    

  **Final            **84,127**    **157,345**      **18.6%**     **0.8881**
  DriveValue                                                  
  model**                                                     
  --------------------------------------------------------------------------

The final model's typical error is **84,127 INR**, which is **68.2%
lower** than the baseline's 264,579 INR. Its test MAE is 5,847 INR below
the cross-validated MAE of 89,974 INR, approximately one fold standard
deviation. The final model produces zero negative predictions on the
test set.

### Test-set development note

The test score was printed four times while the pipeline was being
developed. The first full run produced one implausibly high test
prediction for a listing with 2,360,457 km on the odometer. The audit
had missed this impossible value, so the rule
`km_driven > 1,000,000 → missing` was added; it also covers the
1,500,000 km listing. This was the one change prompted by inspecting the
test set. The value is impossible for a car, so the rule belongs in the
data audit, but the development history is disclosed here.

Two later changes were not driven by the test score: - The
one-standard-error rule was introduced after the degree-4 search result
was found at the edge of the tested range. - The same-listing duplicate
rule was introduced after the duplicate check found test rows matching
training rows.

Removing the 19 same-listing duplicates changed the split. Both listings
with impossible odometer values are now in the training set.

Because the test set was inspected during development, its final score
is **not a fully untouched estimate**. Cross-validated MAE is therefore
reported as the main performance estimate.

## Reproducibility

### Requirements

The project uses the package versions recorded in `requirements.txt`.

### Run locally

``` bash
# Windows (PowerShell)
py -m venv .venv
.venv\Scripts\Activate.ps1

# Windows (Command Prompt)
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# From the project directory, with the virtual environment active
pip install -r requirements.txt
python train.py
python check_model.py
```

### What the scripts do

**1. Train the model**

``` bash
python train.py
```

Reads `config.json` and the raw dataset, then prints sections 1--12:
audit, split, scaler check, model comparison, tuning, feature selection,
error analysis, hypothesis test, learning curve, final test, and
saved-run information.

The run creates:

-   `runs/run_01/model.joblib`
-   `runs/run_01/metrics.json`
-   `runs/run_01/oof_errors.csv` --- actual, predicted, residual, and
    absolute error for every training row using out-of-fold predictions
-   `runs/run_01/residuals_tuned.png`
-   `runs/run_01/residuals_final.png`
-   `runs/run_01/learning_curve.png`

The recorded run took **12 seconds on a 2-core machine**. Its printed
output is saved in `runs/run_01/train_output.txt`; the README and
manager's report figures can be traced to this output.

**2. Verify the saved model**

``` bash
python check_model.py
```

Reloads `model.joblib`, prints the saved and current scikit-learn
versions, trains a fresh model using the saved settings, and compares
predictions.

Expected verification output:

``` text
Identical predictions: True
```

The largest absolute difference across the 5,525 training rows is
**0.0**.

**3. Repeat the experiment**

Running `train.py` twice produces identical printed output, an identical
`metrics.json`, and an identical `model.joblib`.

### Configuration

All experiment settings are stored in `config.json`, including:

-   Random seed and reference year.
-   Odometer limit and test size.
-   Cross-validation folds and run name.
-   Rare-category threshold.
-   Candidate model settings and search grid.
-   Feature-selection sizes and learning-curve sizes.

Changing `run_name` writes results to a new folder under `runs/`. Seed
**42** is used for NumPy, the train-test split, KFold, and Ridge.

## Project Structure

``` text
drivevalue/
├── train.py                    # Complete experiment, configured through config.json
├── check_model.py              # Reloads the saved model and verifies predictions
├── config.json                 # Experiment settings
├── requirements.txt            # Dependencies and versions used
├── error_analysis_report.md    # Manager-facing segment-level error analysis
├── README.md                   # Project documentation
├── data/
│   └── Car details v3.csv       # Original raw dataset, unchanged
└── runs/
    └── run_01/
        ├── model.joblib
        ├── metrics.json
        ├── oof_errors.csv
        ├── residuals_tuned.png
        ├── residuals_final.png
        ├── learning_curve.png
        └── train_output.txt
```

## AI Use

An AI assistant helped write and review the code and documentation. Its
output was checked by executing the scripts:

-   Every number in this README and the manager's report is copied from
    `train.py` output.
-   Two runs produce identical metrics.
-   The NumPy recomputation matches scikit-learn.
-   `check_model.py` reports `Identical predictions: True`.

------------------------------------------------------------------------

::: {align="center"}
**DriveValue · Used-Car Price Estimator**\
*Course 3 --- Independent Project 5*\
**Abdelrahman Mohamed**
:::
