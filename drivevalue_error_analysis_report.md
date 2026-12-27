# DriveValue: Error Analysis Report

**Management question:** How much better is a data-driven price estimator than a simple rule, what is its typical rupee error, and which listings should buyers distrust?

**Executive summary:** On 1,382 held-out listings, the final estimator has a mean absolute error (MAE) of **84,127 INR**, compared with **264,579 INR** for a constant median-price rule (**68.2% lower**). Accuracy is strongest for mainstream listings (roughly 200,000–1,500,000 INR). Reliability drops sharply above ~1.5 million INR and for luxury/rare marques (where quotes usually run low), and percentage errors are highest on low-value or 12+ year-old vehicles.

All metrics in Sections 3–7 are computed **out-of-fold** across 5,525 training listings (`runs/run_01/oof_errors.csv`), with console/summary figures traced to `runs/run_01/train_output.txt` (except where explicitly noted as read from a plot).

---

## 1. Evaluation Metrics

| Metric | Plain-language definition |
|---|---|
| **MAE** | Average absolute error in INR (direction ignored); primary headline metric. |
| **RMSE** | Square root of mean squared error; penalizes extreme misses heavily. |
| **MAPE** | Mean absolute error as a share of actual listing price. |
| **Bias** | Mean of `actual - predicted`; positive = underpricing (quote too low), negative = overpricing (quote too high). |
| **R²** | Share of price variance explained (1 = exact; ≤ 0 = no better than/worse than a constant mean). |

---

## 2. Cross-Validated Model Comparison

Evaluated on identical 5-fold splits of the 5,525 training rows (mean ± SD). Model selection used CV—not the test set.

| Candidate | CV MAE (INR) | CV RMSE (INR) |
|---|---|---|
| Baseline (median price) | 281,463 ± 13,053 | 541,157 ± 68,148 |
| Linear regression | 147,914 ± 5,511 | 288,949 ± 42,828 |
| Ridge | 148,291 ± 5,369 | 288,609 ± 43,191 |
| Ridge + degree-2 terms | 113,851 ± 4,388 | 214,466 ± 26,842 |
| Tuned Ridge + degree-3 terms (`alpha=10`) | 99,310 ± 4,089 | 190,406 ± 24,529 |
| **Final: Tuned Ridge on `log(price)`** | **89,974 ± 5,556** | **199,345 ± 64,510** |

Feature selection (`SelectKBest` / top 10–75 features) degraded every tested variant (105,325 INR at 75 features up to 193,084 INR at 10), so all engineered features were retained.

---

## 3. Learning Curve Diagnosis

![Learning curve](runs/run_01/learning_curve.png)

| Training rows | Train MAE (INR) | Validation MAE (INR) |
|---:|---:|---:|
| 442 | 97,601 | 121,839 |
| 1,105 | 88,242 | 96,728 |
| 2,210 | 89,061 | 93,500 |
| 3,315 | 88,303 | 91,516 |
| 4,420 | 86,377 | 89,974 |

**Takeaway:** The train–validation gap at full capacity is narrow (~3,600 INR), ruling out severe overfitting. Because training MAE plateaus around 86k–89k INR from 1,105 rows onward, the main bottleneck is **underfitting from missing signals** (model/trim granularity, condition) rather than sample volume or insufficient regularization.

---

## 4. Residuals vs. Predicted Price

![Residuals of the tuned model](runs/run_01/residuals_tuned.png)

* **Pre-hypothesis tuned model:** Heteroscedastic funnel widening with price, **32 negative predictions**, and an extreme high-end outlier (~13.5M predicted, ~3.5M above actual; read from plot).

![Residuals of the final model](runs/run_01/residuals_final.png)

* **Final log-target model:** Zero negative predictions, persistent right-tail spread, and predominantly positive residuals on ultra-luxury cars—anchored by a Volvo XC90 (actual 10,000,000 INR vs. predicted 961,781 INR).

---

## 5. Segment Error Breakdown (Out-of-Fold, n = 5,525)

### Price Bands (Actual Price)

| Band (INR) | n | MAE (INR) | MAPE | Bias (INR) |
|---|---:|---:|---:|---:|
| < 200k | 950 | 34,183 | 30.4% | -20,179 |
| 200k–400k | 1,700 | 53,247 | 18.7% | -11,445 |
| 400k–700k | 1,751 | 79,904 | 15.2% | 8,275 |
| 700k–1.5M | 921 | 133,921 | 14.7% | 61,155 |
| ≥ 1.5M | 203 | 546,107 | 20.7% | 252,039 |

### Vehicle Age

| Age | n | MAE (INR) | MAPE | Bias (INR) |
|---|---:|---:|---:|---:|
| 0–3 yrs | 1,453 | 134,196 | 15.6% | 21,266 |
| 4–7 yrs | 2,005 | 92,590 | 16.3% | 16,286 |
| 8–11 yrs | 1,427 | 61,773 | 20.9% | 8,763 |
| 12+ yrs | 640 | 44,261 | 31.0% | 11,392 |

### Brand (n < 30 Grouped as "Other brands")

| Brand | n | MAE (INR) | MAPE | Bias (INR) |
|---|---:|---:|---:|---:|
| Other brands | 93 | 547,668 | 24.6% | 229,605 |
| Mercedes-Benz | 34 | 456,798 | 19.6% | 167,328 |
| BMW | 39 | 439,137 | 19.8% | 196,523 |
| Toyota | 289 | 170,463 | 19.6% | 24,415 |
| Skoda | 65 | 129,029 | 23.3% | 29,429 |
| Volkswagen | 135 | 120,176 | 22.6% | -6,663 |
| Mahindra | 579 | 103,969 | 20.0% | 4,135 |
| Honda | 279 | 99,222 | 19.3% | -840 |
| Ford | 289 | 89,971 | 19.5% | 16,425 |
| Tata | 508 | 73,616 | 26.0% | 20,372 |
| Renault | 171 | 66,581 | 15.5% | 3,998 |
| Nissan | 59 | 65,533 | 16.1% | 6,621 |
| Hyundai | 997 | 65,483 | 16.6% | 7,181 |
| Chevrolet | 181 | 61,801 | 22.8% | 6,790 |
| Fiat | 34 | 57,533 | 21.4% | -4,752 |
| Maruti | 1,726 | 53,469 | 17.0% | 8,319 |
| Datsun | 47 | 50,950 | 17.4% | -7,292 |

**Key patterns:** High-value (≥ 1.5M INR) and luxury/rare brands suffer severe underpricing (bias +167k to +252k INR), though sample counts for BMW (39) and Mercedes-Benz (34) are small. Budget (< 200k) and aged (12+ yrs) cars have modest rupee errors but ~30% MAPE with slight overpricing on cheap units. Core volume brands (Maruti and Hyundai, 2,723 rows) sit near ~17% MAPE.

---

## 6. Top 10 Out-of-Fold Errors

| Listing | Age | km | Fuel | Trans. | Owner | Power (bhp) | Actual (INR) | Pred. (INR) | Residual (INR) | Err % |
|---|---:|---:|---|---|---|---|---:|---:|---:|---:|
| Volvo XC90 T8 Excellence BSIV | 3 | 30,000 | Petrol | Auto | First | 400.0 | 10,000,000 | 961,781 | +9,038,219 | 90.4 |
| Audi A6 35 TFSI Matrix | 1 | 23,600 | Petrol | Auto | Test drive | 187.7 | 6,523,000 | 3,381,668 | +3,141,332 | 48.2 |
| Audi A6 35 TFSI Matrix | 1 | 11,500 | Petrol | Auto | Test drive | 187.7 | 5,923,000 | 3,106,789 | +2,816,211 | 47.5 |
| Audi A6 35 TFSI Matrix | 1 | 7,800 | Petrol | Auto | Test drive | 187.7 | 6,223,000 | 3,608,975 | +2,614,025 | 42.0 |
| Land Rover Discovery Sport TD4 SE | 1 | 21,000 | Diesel | Auto | First | 148.3 | 4,500,000 | 2,155,935 | +2,344,065 | 52.1 |
| Toyota Land Cruiser Prado VX L | 6 | 60,000 | Diesel | Auto | First | 170.3 | 3,500,000 | 1,598,052 | +1,901,948 | 54.3 |
| Volkswagen Multivan TDI | 9 | 50,000 | Diesel | Manual | Second | missing | 2,150,000 | 295,369 | +1,854,631 | 86.3 |
| Jaguar XF Diesel | 5 | 13,500 | Diesel | Auto | First | 270.9 | 2,500,000 | 4,046,158 | -1,546,158 | 61.8 |
| Mercedes-Benz S-Class S 350 CDI | 3 | 47,000 | Diesel | Auto | First | 282.0 | 5,850,000 | 7,321,864 | -1,471,864 | 25.2 |
| Mercedes-Benz E-Class Exclusive E 200 BSIV | 1 | 17,000 | Petrol | Auto | First | 194.4 | 5,200,000 | 3,752,935 | +1,447,065 | 27.8 |

*Note: Listing names are displayed for inspection only; features collapse model/trim to brand.*

**Common drivers:** All ten are ≥ 2.15M INR luxury/flagship listings (8 underpriced, 2 overpriced). Brand-level pooling hides flagship trims (e.g., Prado, Multivan), rare marques collapse into `Other brands`, demo/test-drive ownership is scarce, and missing specs (Multivan power) force imputation.

---

## 7. Hypothesis Test: Log-Target Modeling

* **Pre-registered hypothesis:** Wrapping the degree-3 Ridge pipeline (`alpha=10`) in `TransformedTargetRegressor(func=log, inverse_func=exp)` will reduce 5-fold CV MAE and eliminate negative predictions.
* **Outcome:** **Accepted** as the primary model for mainstream buying.

| Variant | CV MAE (INR) | CV RMSE (INR) | Negative preds |
|---|---:|---:|---:|
| Tuned Ridge (raw target) | 99,310 ± 4,089 | 190,406 ± 24,529 | 32 |
| Tuned Ridge on `log(price)` | 89,974 ± 5,556 | 199,345 ± 64,510 | 0 |

Per-fold MAE improved across all 5 folds (87,281 / 98,382 / 81,947 / 93,288 / 88,972 vs. 95,829 / 102,582 / 93,775 / 104,793 / 99,571; net gain **-9,336 INR**).

| Segment (MAE: before → after) | n | MAE (INR) | MAPE |
|---|---:|---:|---:|
| < 200k | 950 | 52,585 → 34,183 | 48.6% → 30.4% |
| 200k–400k | 1,700 | 63,807 → 53,247 | 22.7% → 18.7% |
| 400k–700k | 1,751 | 84,809 → 79,904 | 16.1% → 15.2% |
| 700k–1.5M | 921 | 143,920 → 133,921 | 15.8% → 14.7% |
| ≥ 1.5M | 203 | 537,981 → 546,107 | 20.5% → 20.7% |
| 12+ yrs | 640 | 66,486 → 44,261 | 53.0% → 31.0% |
| Mercedes-Benz | 34 | 381,530 → 456,798 | 17.4% → 19.6% |
| BMW | 39 | 539,097 → 439,137 | 22.3% → 19.8% |

Trade-off: sharper accuracy on budget/older cars, but slightly higher RMSE due to lingering ultra-luxury misses.

---

## 8. Held-Out Test Evaluation (n = 1,382)

| Model | MAE (INR) | RMSE (INR) | MAPE | R² |
|---|---:|---:|---:|---:|
| Baseline (median) | 264,579 | 482,359 | 79.0% | -0.0516 |
| **Final model** | **84,127** | 157,345 | 18.6% | 0.8881 |

Test evaluation ran once on the final pipeline (68.2% MAE reduction vs. baseline; consistent with CV 89,974 ± 5,556 INR). Per the README audit note, an earlier test print occurred while closing an audit gap, so CV remains the governing selection metric.

---

## 9. Sanity Checks & Impossible Inputs

* **Negative predictions:** 32 out-of-fold under raw Ridge → **0** out-of-fold and **0** on the 1,382 test rows under `log(price)` + `exp`.
* **Extreme inputs:** An anomalous listing (`2,360,457 km`) triggered polynomial blow-up during prototyping. Values `> 1,000,000 km`—alongside zero mileage, zero power, and `< 1,000 km` on aged vehicles—are now coerced to missing prior to imputation.

---

## 10. Limitations

* Static asking-price snapshot (no transaction prices, time-series split, or macro drift tracking).
* Missing condition, accident history, service logs, and media.
* Brand-only encoding omits trim/model variance.
* Thin support for luxury/rare segments (203 rows ≥ 1.5M; 34 Mercedes-Benz; 39 BMW; 93 `Other brands`).
* Unit mixing (`kmpl` vs. `km/kg` across 88 CNG/LPG listings) relies on fuel indicators.
* Age anchored to `2020`, not current calendar year.
* Single regularized polynomial-linear family; extrapolation risk remains.

---

## 11. Buyer Guardrails

Do **not** rely on the estimate as a standalone offer when:

* Expected value is **> ~1.5M INR** or the marque is luxury/rare (Audi, BMW, Mercedes-Benz, Volvo, Jaguar, Land Rover, etc.).
* The car is **12+ years old** or **< 200k INR** (~30% MAPE).
* **Brand is unseen** or core specs (power, engine) are missing.
* Inputs are **out-of-distribution** (extreme odometer readings, demo/test-drive units).

For mainstream listings (~200k–1.5M INR, ~15–19% typical error), treat the prediction as a screening anchor paired with physical inspection.