# DriveValue: Error Analysis Report

**Question from management:** how much better is a data-driven price estimate than a simple rule, how large is its typical error in rupees, and which cars does it get wrong?

**Short answer:** on 1,382 listings the model never saw, the estimate is off by **84,127 INR** on average, against 264,579 INR for the simple rule "quote the median price" (68.2% lower). It works best for ordinary cars from the main brands. It is not reliable for expensive cars from premium brands (above about 1.5 million INR), where it usually quotes too low, and it is weaker in percentage terms for very cheap and very old cars.

All numbers below come from `runs/run_01/train_output.txt`, the printed output of `train.py`, or are simple sums and differences of those numbers; the two values marked "read from the plot" are read from the figure.

## 1. The metrics used

| Metric | Meaning in plain words |
|---|---|
| MAE (mean absolute error) | The average size of the error in rupees, ignoring its direction. "On average the estimate is off by X INR." This is the main metric. |
| RMSE (root mean squared error) | The square root of the average squared error. It grows quickly when a few cars are badly wrong, so it shows whether there are big misses. |
| Percentage error (MAPE) | The average error as a share of the car's real price. An error of 50,000 INR is 25% on a 200,000 INR car but 5% on a 1,000,000 INR car. |
| Bias | The average of actual minus estimated price. A positive bias means the model quotes **too low** for that group; a negative bias means it quotes **too high**. |
| R-squared | How much of the price differences the model explains, from 0 (no better than one fixed price) to 1 (perfect). It goes below 0 when a rule is worse than quoting the average price, as the median rule does on the test set. |

All errors in sections 3 to 7 are **out-of-fold**: each training car was priced by a model trained on the other four fifths of the data, so the errors look like the errors on new listings. The full error table (actual, estimated, residual and absolute error for each of the 5,525 training cars) is saved in `runs/run_01/oof_errors.csv`.

## 2. Results table

| Model | CV MAE (INR) | CV RMSE (INR) |
|---|---|---|
| Baseline: median price for every car | 281,463 ± 13,053 | 541,157 ± 68,148 |
| Linear regression | 147,914 ± 5,511 | 288,949 ± 42,828 |
| Ridge (regularised linear model) | 148,291 ± 5,369 | 288,609 ± 43,191 |
| Ridge with squared and interaction terms (degree 2) | 113,851 ± 4,388 | 214,466 ± 26,842 |
| Tuned Ridge with degree 3 terms (alpha 10) | 99,310 ± 4,089 | 190,406 ± 24,529 |
| **Final model: tuned Ridge on the log of the price** | **89,974 ± 5,556** | 199,345 ± 64,510 |

Values are the mean ± standard deviation over the same 5 cross-validation folds of the 5,525 training cars. The final model was chosen on these numbers, not on the test set. Feature selection (keeping only the 10 to 75 most related features) made every version worse, from 105,325 INR at 75 features to 193,084 INR at 10, so the final model keeps all features.

## 3. Learning curve

![Learning curve](runs/run_01/learning_curve.png)

| Training cars | Training MAE | Validation MAE |
|---|---|---|
| 442 | 97,601 | 121,839 |
| 1,105 | 88,242 | 96,728 |
| 2,210 | 89,061 | 93,500 |
| 3,315 | 88,303 | 91,516 |
| 4,420 | 86,377 | 89,974 |

**Diagnosis.** With the full training data the validation error (89,974) is only about 3,600 INR above the training error (86,377), so the model is not overfitting, and the validation error is still falling slowly, so more listings would help a little. The training error itself stays between about 86,000 and 89,000 INR from 1,105 rows on, which points to underfitting: the model lacks information rather than data. The next action is to add information, such as the model or variant within each brand and the car's condition, rather than more regularisation.

## 4. Residuals vs predicted price

![Residuals of the tuned model](runs/run_01/residuals_tuned.png)

**Tuned model before the hypothesis.** The cloud of errors widens to the right like a funnel: the more expensive the car, the larger the errors in rupees. A few points sit left of zero on the price axis: 32 cars get a negative estimated price. On the far right one car is priced at about 13.5 million INR, about 3.5 million too high (read from the plot).

![Residuals of the final model](runs/run_01/residuals_final.png)

**Final model.** There are no negative prices any more, and the cloud still widens to the right: errors in rupees grow with the price. The largest errors sit above the zero line, which means those cars are priced too low. One point is far above all others and stretches the scale of the plot: a Volvo XC90 listed at 10,000,000 INR that the model priced at 961,781 INR.

## 5. Errors by segment (final model, out-of-fold, training cars)

### By price band (built from the real price, for analysis only)

| Price band (INR) | n | MAE (INR) | Percentage error | Bias (INR) |
|---|---|---|---|---|
| under 200k | 950 | 34,183 | 30.4% | -20,179 |
| 200k-400k | 1,700 | 53,247 | 18.7% | -11,445 |
| 400k-700k | 1,751 | 79,904 | 15.2% | 8,275 |
| 700k-1.5M | 921 | 133,921 | 14.7% | 61,155 |
| 1.5M and up | 203 | 546,107 | 20.7% | 252,039 |

### By age

| Age | n | MAE (INR) | Percentage error | Bias (INR) |
|---|---|---|---|---|
| 0-3 years | 1,453 | 134,196 | 15.6% | 21,266 |
| 4-7 years | 2,005 | 92,590 | 16.3% | 16,286 |
| 8-11 years | 1,427 | 61,773 | 20.9% | 8,763 |
| 12+ years | 640 | 44,261 | 31.0% | 11,392 |

### By brand (brands with fewer than 30 training cars are grouped as "Other brands")

| Brand | n | MAE (INR) | Percentage error | Bias (INR) |
|---|---|---|---|---|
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

**What the tables say.**

- **Expensive cars:** the weakest group in rupees is cars above 1.5 million INR, with an MAE of 546,107 INR and a bias of +252,039 INR, so these cars are clearly priced too low. They are few (203 of 5,525), so the model has little to learn from.
- **Premium brands:** the same problem shows by brand. Mercedes-Benz, BMW and the group of rare brands (which holds Audi, Jaguar, Volvo, Land Rover and others) are all priced too low by 167,000 to 230,000 INR on average. The Mercedes-Benz and BMW groups have only 34 and 39 cars, so their exact numbers are uncertain.
- **Cheap and old cars:** in percentage terms the weakest groups are cars under 200,000 INR (30.4%) and cars 12 or more years old (31.0%). Cheap cars are priced slightly too high (bias -20,179 INR). Both groups are large enough to trust (950 and 640 cars).
- **Main brands:** for Maruti and Hyundai, which make up almost half of the training cars (2,723 of 5,525), the typical error is about 17%.

## 6. The 10 largest errors (final model, out-of-fold)

| Car (name in the listing) | Age | km | Fuel | Gearbox | Owner | Power (bhp) | Actual (INR) | Estimate (INR) | Residual (INR) | Error % |
|---|---|---|---|---|---|---|---|---|---|---|
| Volvo XC90 T8 Excellence BSIV | 3 | 30,000 | Petrol | Automatic | First | 400.0 | 10,000,000 | 961,781 | +9,038,219 | 90.4 |
| Audi A6 35 TFSI Matrix | 1 | 23,600 | Petrol | Automatic | Test drive car | 187.7 | 6,523,000 | 3,381,668 | +3,141,332 | 48.2 |
| Audi A6 35 TFSI Matrix | 1 | 11,500 | Petrol | Automatic | Test drive car | 187.7 | 5,923,000 | 3,106,789 | +2,816,211 | 47.5 |
| Audi A6 35 TFSI Matrix | 1 | 7,800 | Petrol | Automatic | Test drive car | 187.7 | 6,223,000 | 3,608,975 | +2,614,025 | 42.0 |
| Land Rover Discovery Sport TD4 SE | 1 | 21,000 | Diesel | Automatic | First | 148.3 | 4,500,000 | 2,155,935 | +2,344,065 | 52.1 |
| Toyota Land Cruiser Prado VX L | 6 | 60,000 | Diesel | Automatic | First | 170.3 | 3,500,000 | 1,598,052 | +1,901,948 | 54.3 |
| Volkswagen Multivan TDI | 9 | 50,000 | Diesel | Manual | Second | missing | 2,150,000 | 295,369 | +1,854,631 | 86.3 |
| Jaguar XF Diesel | 5 | 13,500 | Diesel | Automatic | First | 270.9 | 2,500,000 | 4,046,158 | -1,546,158 | 61.8 |
| Mercedes-Benz S-Class S 350 CDI | 3 | 47,000 | Diesel | Automatic | First | 282.0 | 5,850,000 | 7,321,864 | -1,471,864 | 25.2 |
| Mercedes-Benz E-Class Exclusive E 200 BSIV | 1 | 17,000 | Petrol | Automatic | First | 194.4 | 5,200,000 | 3,752,935 | +1,447,065 | 27.8 |

The residual is the actual price minus the estimate: a positive value means the car was priced too low. The car names are shown only to read the errors; the model itself sees only the brand.

**What they have in common.**

- **Luxury models:** all ten are luxury or large premium models listed at 2,150,000 INR or more (Volvo XC90, Audi A6, Land Rover Discovery Sport, Toyota Land Cruiser Prado, Volkswagen Multivan, Jaguar XF, Mercedes-Benz S-Class and E-Class). Eight of the ten are priced too low; only the Jaguar XF and the Mercedes-Benz S-Class are priced too high.
- **The model sees the brand, not the model:** the `name` column is reduced to the brand, so the model knows "Toyota" and "Volkswagen" but not that these cars are a Land Cruiser Prado and a Multivan, which cost far more than almost every other Toyota and Volkswagen in the data.
- **Rare cases:** the 10,000,000 INR Volvo is the most expensive car in the data, with 400 bhp, and Volvo has so few listings that it shares the "infrequent brands" column. The three Audi A6 cars are one-year-old test-drive (demonstration) cars, a type of owner that is very rare in the data.
- **Missing information:** the Volkswagen Multivan's power is missing, so the model fills in a typical value and gets almost nothing from its specification.

## 7. Hypothesis: model the log of the price

**Stated before the test.** The tuned model's errors grow with the price (the funnel in section 4) and it gives 32 negative prices. If the model learns the logarithm of the price, it works with relative differences ("this car is 20% dearer") instead of fixed rupee amounts, so the errors on cheap cars should shrink and negative prices become impossible. Expected result: a lower MAE on the same folds.

**Test.** The same tuned pipeline (degree 3, alpha 10) wrapped in `TransformedTargetRegressor(func=log, inverse_func=exp)`, scored on the same 5 folds. Predictions are turned back into rupees before scoring.

| | CV MAE (INR) | CV RMSE (INR) | Negative prices |
|---|---|---|---|
| Tuned model | 99,310 ± 4,089 | 190,406 ± 24,529 | 32 |
| Tuned model on log(price) | 89,974 ± 5,556 | 199,345 ± 64,510 | 0 |

The MAE falls by 9,336 INR, more than the fold-to-fold spread, and the MAE is lower in every fold (87,281 / 98,382 / 81,947 / 93,288 / 88,972 vs 95,829 / 102,582 / 93,775 / 104,793 / 99,571). **The hypothesis is accepted** and the log model becomes the final model.

**By segment (MAE in INR, before -> after):**

| Segment | n | Before | After | Percentage error before -> after |
|---|---|---|---|---|
| under 200k | 950 | 52,585 | 34,183 | 48.6% -> 30.4% |
| 200k-400k | 1,700 | 63,807 | 53,247 | 22.7% -> 18.7% |
| 400k-700k | 1,751 | 84,809 | 79,904 | 16.1% -> 15.2% |
| 700k-1.5M | 921 | 143,920 | 133,921 | 15.8% -> 14.7% |
| 1.5M and up | 203 | 537,981 | 546,107 | 20.5% -> 20.7% |
| 12+ years | 640 | 66,486 | 44,261 | 53.0% -> 31.0% |
| Mercedes-Benz | 34 | 381,530 | 456,798 | 17.4% -> 19.6% |
| BMW | 39 | 539,097 | 439,137 | 22.3% -> 19.8% |

The log model helps most where the hypothesis expected: cheap and old cars. It does not help the cars above 1.5 million INR (546,107 vs 537,981) and it is worse for Mercedes-Benz. This is why its RMSE is slightly higher: it makes fewer ordinary errors but a few large misses remain on the most expensive cars. For a buyer who mostly buys ordinary cars, the lower MAE is the better trade.

## 8. Final test (the 1,382 cars kept aside)

| Model | MAE (INR) | RMSE (INR) | Percentage error | R-squared |
|---|---|---|---|---|
| Baseline (median price) | 264,579 | 482,359 | 79.0% | -0.0516 |
| **Final model** | **84,127** | 157,345 | 18.6% | 0.8881 |

The test set was scored once with the final pipeline. The typical error on new listings is 84,127 INR, 68.2% lower than the simple rule, and close to the cross-validated 89,974 ± 5,556 INR. The README's test-set log explains that the test score was also printed while an audit gap was being fixed, so the cross-validated MAE remains the main estimate.

## 9. Absurd predictions

- **Negative prices:** the tuned model gave 32 negative out-of-fold prices. The final log model gives 0, because it predicts the logarithm and turns it back with the exponential, which is always positive.
- **Test set:** the final model gives 0 negative prices on the 1,382 test cars.
- **Impossible inputs:** a car with an impossible input (2,360,457 km) received an absurd price from the polynomial terms during development. km_driven above 1,000,000 is now treated as missing and filled in, together with the other impossible values listed in the README (zero mileage, zero power, under 1,000 km on an old car).

## 10. Limitations

- **Asking prices:** the data is a snapshot of listings, so the model learns asking prices, not final sale prices, and it does not follow market changes over time. No time-based validation was done.
- **Missing information:** condition, accident history, service records and photos are not in the data, so part of the price difference cannot be explained.
- **No model or trim:** the model sees the brand only. Inside a premium brand, prices range from mid-size cars to top models, which drives most of the largest errors.
- **Few expensive cars:** there are 203 cars above 1.5 million INR in training; BMW and Mercedes-Benz have 39 and 34 training cars, and the other premium brands are in the "Other brands" group of 93 cars, so the model has little to learn from for them.
- **Mixed mileage units:** mileage is in kmpl for petrol and diesel cars but in km/kg for CNG and LPG cars (88 listings), so the fuel type has to carry the difference.
- **Simulated time:** the car's age is measured from 2020, the latest year in the file, not from today.
- **Model family:** one linear model family with polynomial terms. Inputs far outside the ranges seen in training can still give unreliable prices.

## 11. When a buyer should not trust the estimate

- **Expensive cars:** the car is likely worth more than about 1.5 million INR, or comes from a premium or rare brand (Audi, BMW, Mercedes-Benz, Volvo, Jaguar, Land Rover and similar). The model usually quotes these too low, often by several hundred thousand INR.
- **Old cars:** the car is 12 or more years old, or priced under 200,000 INR. The rupee error is small, but it is about 30% of the price.
- **Gaps in the data:** the brand was never seen in the data, or key specifications such as power or engine size are missing; the model then fills in a typical value.
- **Unusual inputs:** the kilometres or the specifications are far outside normal values, or the car is a near-new demonstration (test-drive) car.

For ordinary cars from the main brands, roughly 200,000 to 1,500,000 INR, the estimate is typically off by about 15 to 19% and is a reasonable starting point for an offer, checked by the buyer's own inspection.
