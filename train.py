"""DriveValue: leakage-safe used-car price estimator with a segment-level error analysis."""

import json
from itertools import product
from pathlib import Path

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
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, cross_validate, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PolynomialFeatures, StandardScaler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PRICE_COLUMN = 'selling_price'
NUMERIC_FEATURES = ['car_age', 'km_driven', 'mileage', 'engine_cc', 'max_power_bhp', 'seats']
CATEGORY_FEATURES = ['brand', 'fuel', 'seller_type', 'transmission']
RANKED_FEATURES = ['owner']
OWNER_LEVELS = ['Test Drive Car', 'First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner']
DROPPED_COLUMNS = {
    'name': 'full model name (2,058 different values); only its first word is kept as brand',
    'torque': 'free text that mixes Nm and kgm and rpm ranges, it cannot be turned into one number reliably',
}
SEGMENT_COLUMNS = ['price_band', 'age_group', 'brand_group']

pd.set_option('display.width', 160)
pd.set_option('display.max_columns', 20)


# ---------------------------------------------------------------------------
# Loading and preparing data
# ---------------------------------------------------------------------------
def read_settings(path='config.json'):
    with open(path, encoding='utf-8') as settings_file:
        return json.load(settings_file)


def read_listings(settings):
    return pd.read_csv(settings['data_path'])


def drop_repeated_listings(listings):
    """Exact duplicate rows, then the same car listed twice with only the variant name text changed."""
    listings = listings.drop_duplicates()
    renamed_copy = listings.duplicated(subset=[c for c in listings.columns if c != 'name'])
    return listings[~renamed_copy], int(renamed_copy.sum())


def leading_number(text_column):
    return pd.to_numeric(text_column.str.split().str[0], errors='coerce')


def build_feature_table(listings, reference_year, km_limit):
    """Fixed rules only (nothing learned from the data), so this is safe before the split."""
    table = pd.DataFrame({
        'car_age': reference_year - listings['year'],
        'km_driven': listings['km_driven'].astype(float),
        'mileage': leading_number(listings['mileage']),
        'engine_cc': leading_number(listings['engine']),
        'max_power_bhp': leading_number(listings['max_power']),
        'seats': listings['seats'],
        'brand': listings['name'].str.split().str[0],
        'fuel': listings['fuel'],
        'seller_type': listings['seller_type'],
        'transmission': listings['transmission'],
        'owner': listings['owner'],
        PRICE_COLUMN: listings[PRICE_COLUMN].astype(float),
    })
    # impossible values become missing and are imputed inside the Pipeline, no row is deleted for them
    table.loc[table['mileage'] == 0, 'mileage'] = np.nan
    table.loc[table['max_power_bhp'] == 0, 'max_power_bhp'] = np.nan
    table.loc[(table['km_driven'] < 1000) & (table['car_age'] >= 2), 'km_driven'] = np.nan
    table.loc[table['km_driven'] > km_limit, 'km_driven'] = np.nan
    return table


def make_train_test(table, settings):
    features = table.drop(columns=PRICE_COLUMN)
    prices = table[PRICE_COLUMN]
    return train_test_split(features, prices, test_size=settings['test_size'], random_state=settings['seed'])


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def make_model_pipeline(seed, degree=1, alpha=1.0, min_count=20, estimator=None, select_k=None):
    numeric_steps = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
        ('scale', StandardScaler()),
    ])
    # rare brands share one 'infrequent' column, and a brand never seen in training lands there too
    category_steps = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=min_count)),
    ])
    # owner has a natural order, an unknown value gets -1 instead of an error
    ranked_steps = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('ordinal', OrdinalEncoder(categories=[OWNER_LEVELS], handle_unknown='use_encoded_value', unknown_value=-1)),
    ])
    preprocessor = ColumnTransformer([('num', numeric_steps, NUMERIC_FEATURES),
                                      ('cat', category_steps, CATEGORY_FEATURES),
                                      ('ord', ranked_steps, RANKED_FEATURES)],
                                     sparse_threshold=0.0)
    steps = [('prep', preprocessor)]
    if select_k is not None:
        steps.append(('select', SelectKBest(f_regression, k=select_k)))
    steps.append(('model', estimator if estimator is not None else Ridge(alpha=alpha, random_state=seed)))
    return Pipeline(steps)


def wrap_log_price(model):
    return TransformedTargetRegressor(regressor=model, func=np.log, inverse_func=np.exp)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def score_folds(model, features, prices, folds):
    """MAE and RMSE per fold in INR, with scikit-learn's negative sign flipped."""
    raw_scores = cross_validate(model, features, prices, cv=folds,
                                scoring=['neg_mean_absolute_error', 'neg_root_mean_squared_error'],
                                return_train_score=True)
    return {'mae': -raw_scores['test_neg_mean_absolute_error'],
            'rmse': -raw_scores['test_neg_root_mean_squared_error'],
            'train_mae': -raw_scores['train_neg_mean_absolute_error']}


def mean_and_std(scores):
    return {metric: [float(values.mean()), float(values.std())] for metric, values in scores.items()}


def out_of_fold_table(model, features, prices, folds):
    """Every training row is predicted by a model that did not see it."""
    estimates = cross_val_predict(model, features, prices, cv=folds)
    table = features.copy()
    table['actual'] = prices
    table['predicted'] = estimates
    table['residual'] = table['actual'] - table['predicted']
    table['abs_error'] = table['residual'].abs()
    table['pct_error'] = 100 * table['abs_error'] / table['actual']
    return table


def label_segments(error_table, min_rows):
    """Segments for analysis only: the price band comes from the actual price and is never a feature."""
    error_table = error_table.copy()
    error_table['price_band'] = pd.cut(
        error_table['actual'], bins=[0, 200_000, 400_000, 700_000, 1_500_000, np.inf],
        right=False, labels=['under 200k', '200k-400k', '400k-700k', '700k-1.5M', '1.5M and up'])
    error_table['age_group'] = pd.cut(error_table['car_age'], bins=[-1, 3, 7, 11, np.inf],
                                      labels=['0-3 years', '4-7 years', '8-11 years', '12+ years'])
    brand_counts = error_table['brand'].value_counts()
    is_common = error_table['brand'].map(brand_counts) >= min_rows
    error_table['brand_group'] = error_table['brand'].where(is_common, 'Other brands')
    return error_table


def summarise_segment(error_table, column):
    summary_table = error_table.groupby(column, observed=True).agg(
        n=('residual', 'size'), MAE=('abs_error', 'mean'),
        pct_error=('pct_error', 'mean'), bias=('residual', 'mean'))
    summary_table[['MAE', 'bias']] = summary_table[['MAE', 'bias']].round().astype(int)
    summary_table['pct_error'] = summary_table['pct_error'].round(1)
    return summary_table


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def save_figure(figure, path):
    figure.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(figure)
    print('Saved', path)


def plot_residuals(error_table, path, title):
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.scatter(error_table['predicted'] / 1000, error_table['residual'] / 1000, s=6, alpha=0.3, color='#2a6fb0')
    axis.axhline(0, color='#444444', linewidth=1)
    axis.set_title(title)
    axis.set_xlabel('Predicted price (thousand INR)')
    axis.set_ylabel('Residual = actual - predicted (thousand INR)')
    save_figure(figure, path)


def plot_learning_curve(curve, path):
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(curve['train_size'], curve['train_MAE'] / 1000, marker='o', label='training error')
    axis.plot(curve['train_size'], curve['val_MAE'] / 1000, marker='o', label='validation error (5-fold CV)')
    axis.set_title('Learning curve of the final model (training data only)')
    axis.set_xlabel('Number of training rows')
    axis.set_ylabel('MAE (thousand INR)')
    axis.legend()
    save_figure(figure, path)


# ---------------------------------------------------------------------------
# Experiment steps (numbers match the printed sections)
# ---------------------------------------------------------------------------
def print_audit(listings, reference_year, km_limit):
    print('Rows:', len(listings), '| columns:', listings.shape[1])
    column_info = pd.DataFrame({'dtype': listings.dtypes.astype(str), 'missing': listings.isna().sum()})
    print(column_info.to_string())
    print('Duplicate rows (all 13 columns equal):', listings.duplicated().sum())
    power = leading_number(listings['max_power'])
    print('Impossible values set to missing:')
    print('  mileage = 0:', (leading_number(listings['mileage']) == 0).sum())
    print('  max_power = 0 or no number:', ((power == 0) | (power.isna() & listings['max_power'].notna())).sum())
    print('  km_driven under 1,000 on a car 2+ years old:',
          ((listings['km_driven'] < 1000) & (reference_year - listings['year'] >= 2)).sum())
    print(f'  km_driven above {km_limit:,}:', (listings['km_driven'] > km_limit).sum(),
          sorted(listings.loc[listings['km_driven'] > km_limit, 'km_driven'].unique().tolist()))
    print('  year after the reference year:', (listings['year'] > reference_year).sum())
    print('  selling_price <= 0:', (listings[PRICE_COLUMN] <= 0).sum())
    print('Mileage units:', listings['mileage'].str.split().str[1].value_counts().to_dict())
    print('Removed columns:')
    for column, reason in DROPPED_COLUMNS.items():
        print(f'  {column}: {reason}')


def prepare_data(settings):
    """Step 1: audit the raw file and remove duplicate listings before the split."""
    print('=== 1. Data audit ===')
    listings = read_listings(settings)
    print_audit(listings, settings['reference_year'], settings['max_km_driven'])
    listings, renamed_count = drop_repeated_listings(listings)
    print('Same listing repeated with only the name text changed:', renamed_count)
    print('Rows after removing duplicates:', len(listings))
    table = build_feature_table(listings, settings['reference_year'], settings['max_km_driven'])
    print('Features:', NUMERIC_FEATURES + CATEGORY_FEATURES + RANKED_FEATURES)
    missing = table.isna().sum()
    print('Missing values after the fixed rules:', missing[missing > 0].to_dict())
    return listings, table


def split_and_report(table, settings):
    """Step 2: one seeded split; the test set is locked away until step 11."""
    print('\n=== 2. Split ===')
    train_features, test_features, train_prices, test_prices = make_train_test(table, settings)
    train_rows = train_features.assign(price=train_prices)
    test_rows = test_features.assign(price=test_prices)
    print('Train rows:', len(train_features), '| test rows:', len(test_features))
    print('Duplicates inside train:', train_rows.duplicated().sum(), '| inside test:', test_rows.duplicated().sum(),
          '| test rows also in train:', len(test_rows.merge(train_rows, how='inner')))
    return train_features, test_features, train_prices, test_prices


def check_preprocessing(table, train_features, train_prices, settings):
    """Step 3: the Pipeline must learn car_age statistics from the training rows only."""
    print('\n=== 3. Leakage-safe preprocessing ===')
    pipeline = make_model_pipeline(settings['seed'], min_count=settings['min_category_count'])
    pipeline.fit(train_features, train_prices)
    preprocessor = pipeline.named_steps['prep']
    print('Transformed train shape:', preprocessor.transform(train_features).shape)
    encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    print('Brand columns:', list(encoder.categories_[0]))
    print('Infrequent brands (one shared column):', list(encoder.infrequent_categories_[0]))
    scaler = preprocessor.named_transformers_['num'].named_steps['scale']
    print(f"Scaler mean_ [car_age]: {scaler.mean_[0]:.6f}")
    print(f"X_train mean [car_age]: {train_features['car_age'].mean():.6f}")
    print(f"Full data mean [car_age]: {table['car_age'].mean():.6f}")


def compare_candidates(train_features, train_prices, folds, settings):
    """Step 4: baseline and candidates on the same folds and the same metric."""
    print('\n=== 4. Candidate models (5-fold CV on the training set, INR) ===')
    seed = settings['seed']
    alpha, degree = settings['candidate_alpha'], settings['candidate_degree']
    min_count = settings['min_category_count']
    candidates = {
        'Baseline (median)': DummyRegressor(strategy='median'),
        'Linear regression': make_model_pipeline(seed, min_count=min_count, estimator=LinearRegression()),
        f'Ridge (alpha {alpha})': make_model_pipeline(seed, alpha=alpha, min_count=min_count),
        f'Ridge + poly degree {degree} (alpha {alpha})': make_model_pipeline(seed, degree, alpha, min_count),
    }
    results = {}
    for label, model in candidates.items():
        scores = score_folds(model, train_features, train_prices, folds)
        results[label] = mean_and_std(scores)
        print(f"{label:36s} MAE {scores['mae'].mean():9,.0f} +/- {scores['mae'].std():7,.0f} | "
              f"RMSE {scores['rmse'].mean():9,.0f} +/- {scores['rmse'].std():7,.0f} | "
              f"train MAE {scores['train_mae'].mean():9,.0f}")
    best_label = min(results, key=lambda label: results[label]['mae'][0])
    print('Best candidate by CV MAE:', best_label)
    return results


def tune_ridge(train_features, train_prices, folds, settings):
    """Step 5: grid search, then the one-standard-error rule."""
    print('\n=== 5. Tuning ===')
    grid = settings['param_grid']
    fit_count = len(list(product(*grid.values()))) * settings['n_splits']
    print(f'Grid: {grid}')
    print(f'Fits: {fit_count} + 1 refit')
    start_pipeline = make_model_pipeline(settings['seed'], settings['candidate_degree'],
                                         settings['candidate_alpha'], settings['min_category_count'])
    search = GridSearchCV(start_pipeline, grid, cv=folds, scoring='neg_mean_absolute_error', n_jobs=-1,
                          return_train_score=True)
    search.fit(train_features, train_prices)

    ranking = pd.DataFrame(search.cv_results_)
    ranking['MAE'] = (-ranking['mean_test_score']).round()
    ranking['MAE_std'] = ranking['std_test_score'].round()
    ranking['train_MAE'] = (-ranking['mean_train_score']).round()
    print(ranking.sort_values('MAE')[['param_model__alpha', 'param_prep__num__poly__degree', 'MAE', 'MAE_std',
                                      'train_MAE']].head(5).to_string(index=False))

    best_params = search.best_params_
    best_std = search.cv_results_['std_test_score'][search.best_index_]
    print('Best params:', best_params, f'| CV MAE {-search.best_score_:,.0f} +/- {best_std:,.0f}')
    for name, values in grid.items():
        on_edge = best_params[name] in (min(values), max(values))
        print(f"  {name} = {best_params[name]} {'is on the EDGE of' if on_edge else 'is inside'} {values}")

    # a gain smaller than the fold spread is not evidence, so keep the simplest setting within one spread of the best
    mae_limit = -search.best_score_ + best_std
    close_enough = ranking[ranking['MAE'] <= mae_limit].sort_values(
        ['param_prep__num__poly__degree', 'param_model__alpha'], ascending=[True, False])
    degree = int(close_enough['param_prep__num__poly__degree'].iloc[0])
    alpha = float(close_enough['param_model__alpha'].iloc[0])
    print(f'One-standard-error rule: settings with CV MAE <= {mae_limit:,.0f} -> lowest degree, then the largest alpha')
    print(f'Chosen: degree {degree}, alpha {alpha} | CV MAE {close_enough["MAE"].iloc[0]:,.0f} '
          f'+/- {close_enough["MAE_std"].iloc[0]:,.0f}')
    for name, value in [('model__alpha', alpha), ('prep__num__poly__degree', degree)]:
        on_edge = value in (min(grid[name]), max(grid[name]))
        print(f"  chosen {name} = {value} {'is on the EDGE of' if on_edge else 'is inside'} {grid[name]}")

    summary = {'best_params': best_params, 'best_cv_mae': float(-search.best_score_), 'fits': fit_count,
               'chosen': {'alpha': alpha, 'degree': degree}}
    return degree, alpha, summary


def run_feature_selection(tuned_model, train_features, train_prices, folds, degree, alpha, settings):
    """Step 6: feature selection inside the Pipeline, compared with no selection on the same folds."""
    print('\n=== 6. Feature selection (SelectKBest, f_regression) ===')
    k_values = settings['select_k']
    feature_count = tuned_model.named_steps['prep'].transform(train_features).shape[1]
    print('Features after preprocessing:', feature_count, '| fits:', len(k_values) * settings['n_splits'])
    pipeline = make_model_pipeline(settings['seed'], degree, alpha, settings['min_category_count'], select_k='all')
    search = GridSearchCV(pipeline, {'select__k': k_values}, cv=folds, scoring='neg_mean_absolute_error', n_jobs=-1)
    search.fit(train_features, train_prices)
    selection = {str(k): [float(-mean), float(std)] for k, mean, std in zip(
        k_values, search.cv_results_['mean_test_score'], search.cv_results_['std_test_score'])}
    for k, (mean, std) in selection.items():
        print(f'  k = {k:>3}: MAE {mean:9,.0f} +/- {std:7,.0f}')
    print('Best k:', search.best_params_['select__k'])
    return selection


def analyse_tuned_model(tuned_model, train_features, train_prices, folds, run_folder, settings):
    """Step 7: out-of-fold errors of the tuned model."""
    print('\n=== 7. Error analysis of the tuned model (out-of-fold, training rows) ===')
    errors = label_segments(out_of_fold_table(tuned_model, train_features, train_prices, folds),
                            settings['min_segment_n'])
    plot_residuals(errors, run_folder / 'residuals_tuned.png',
                   'Tuned Ridge: out-of-fold residuals vs predicted price (training rows)')
    numpy_mae = np.mean(np.abs(errors['residual']))
    print(f'OOF MAE (NumPy): {numpy_mae:,.2f} | '
          f'(scikit-learn): {mean_absolute_error(train_prices, errors["predicted"]):,.2f}')
    print('Negative predictions:', (errors['predicted'] < 0).sum())
    for column in ['price_band', 'age_group']:
        print(summarise_segment(errors, column))
    return errors


def check_log_hypothesis(tuned_model, tuned_errors, train_features, train_prices, folds, degree, alpha, settings):
    """Step 8: price errors grow with the price, so modelling log(price) should lower the MAE
    and remove negative predictions."""
    print('\n=== 8. Hypothesis: model the log of the price ===')
    log_model = wrap_log_price(make_model_pipeline(settings['seed'], degree, alpha, settings['min_category_count']))
    before = score_folds(tuned_model, train_features, train_prices, folds)
    after = score_folds(log_model, train_features, train_prices, folds)
    for label, scores in [('Tuned model     ', before), ('log(price) model', after)]:
        print(f"{label} MAE {scores['mae'].mean():9,.0f} +/- {scores['mae'].std():7,.0f} | "
              f"RMSE {scores['rmse'].mean():9,.0f} +/- {scores['rmse'].std():7,.0f} | "
              f"folds {np.round(scores['mae']).astype(int)}")
    gain = before['mae'].mean() - after['mae'].mean()
    accepted = gain > max(before['mae'].std(), after['mae'].std())
    print(f"Gain: {gain:,.0f} INR | {'ACCEPTED' if accepted else 'REJECTED'} "
          f"(the gain must be larger than the fold spread)")

    log_errors = label_segments(out_of_fold_table(log_model, train_features, train_prices, folds),
                                settings['min_segment_n'])
    for column in SEGMENT_COLUMNS:
        side_by_side = summarise_segment(tuned_errors, column)[['n', 'MAE', 'pct_error']].join(
            summarise_segment(log_errors, column)[['MAE', 'pct_error']].add_suffix('_log'))
        print(side_by_side)

    final_model = log_model if accepted else tuned_model
    final_errors = log_errors if accepted else tuned_errors
    summary = {'before': mean_and_std(before), 'after': mean_and_std(after), 'accepted': bool(accepted)}
    return final_model, final_errors, summary


def analyse_final_model(errors, train_prices, listings, run_folder):
    """Step 9: error analysis of the final model."""
    print('\n=== 9. Error analysis of the final model (out-of-fold, training rows) ===')
    plot_residuals(errors, run_folder / 'residuals_final.png',
                   'Final model: out-of-fold residuals vs predicted price (training rows)')
    numpy_mae = np.mean(np.abs(errors['residual']))
    sklearn_mae = mean_absolute_error(train_prices, errors['predicted'])
    print(f'OOF MAE (NumPy): {numpy_mae:,.2f} | (scikit-learn): {sklearn_mae:,.2f} | '
          f'match: {np.isclose(numpy_mae, sklearn_mae)}')
    print(f"OOF RMSE: {np.sqrt(np.mean(errors['residual'] ** 2)):,.0f} | MAPE: {errors['pct_error'].mean():.1f}%")
    print('Negative predictions:', (errors['predicted'] < 0).sum())
    for column in SEGMENT_COLUMNS:
        print(summarise_segment(errors, column))
    print('10 largest absolute errors:')
    # the full name is joined only to read the errors, it is not a feature
    worst = errors.sort_values('abs_error', ascending=False).head(10).join(listings['name'])
    print(worst[['name', 'car_age', 'km_driven', 'fuel', 'transmission', 'owner', 'max_power_bhp', 'actual',
                 'predicted', 'residual', 'abs_error', 'pct_error']].round(1).to_string())
    errors.to_csv(run_folder / 'oof_errors.csv', index_label='row', float_format='%.1f')
    print('Saved', run_folder / 'oof_errors.csv', '| rows:', len(errors))
    return {'MAE': float(numpy_mae), 'MAPE': float(errors['pct_error'].mean())}


def draw_learning_curve(model, train_features, train_prices, folds, run_folder, settings):
    """Step 10: learning curve of the final model family, training data only."""
    print('\n=== 10. Learning curve (final model family) ===')
    sizes, train_scores, valid_scores = learning_curve(
        model, train_features, train_prices, cv=folds, n_jobs=-1,
        train_sizes=settings['learning_curve_sizes'], scoring='neg_mean_absolute_error')
    curve = pd.DataFrame({'train_size': sizes, 'train_MAE': -train_scores.mean(axis=1),
                          'val_MAE': -valid_scores.mean(axis=1),
                          'val_std': valid_scores.std(axis=1)}).round(0).astype(int)
    print(curve.to_string(index=False))
    plot_learning_curve(curve, run_folder / 'learning_curve.png')


def run_final_test(final_model, train_features, train_prices, test_features, test_prices):
    """Step 11: the test set is used once, for the chosen model and the baseline."""
    print('\n=== 11. Final test (used once) ===')
    baseline = DummyRegressor(strategy='median').fit(train_features, train_prices)
    final_model.fit(train_features, train_prices)
    report = {}
    for label, model in [('Baseline (median)', baseline), ('Final model', final_model)]:
        estimates = model.predict(test_features)
        residuals = test_prices - estimates
        mae = mean_absolute_error(test_prices, estimates)
        rmse = np.sqrt(mean_squared_error(test_prices, estimates))
        assert np.isclose(mae, np.mean(np.abs(residuals)))
        assert np.isclose(rmse, np.sqrt(np.mean(residuals ** 2)))
        report[label] = {'MAE': float(mae), 'RMSE': float(rmse),
                         'MAPE': float(np.mean(np.abs(residuals) / test_prices) * 100),
                         'R2': float(r2_score(test_prices, estimates))}
    print(pd.DataFrame(report).T.round({'MAE': 0, 'RMSE': 0, 'MAPE': 1, 'R2': 4}).to_string())
    # 'estimates' now holds the final model's predictions (last loop pass)
    print('Negative predictions on the test set (final model):', (estimates < 0).sum())
    improvement = 100 * (1 - report['Final model']['MAE'] / report['Baseline (median)']['MAE'])
    print(f"Test MAE is {improvement:.1f}% lower than the baseline")
    return report


def save_run(final_model, metrics, train_features, run_folder):
    """Step 12: save the run, reload it, and predict a hand-made record with a gap and an unseen brand."""
    print('\n=== 12. Saved run ===')
    joblib.dump(final_model, run_folder / 'model.joblib')
    with open(run_folder / 'metrics.json', 'w', encoding='utf-8') as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
    restored_model = joblib.load(run_folder / 'model.joblib')
    print('Saved model and metrics to', run_folder.as_posix())
    print('Reloaded model gives identical predictions:',
          np.array_equal(restored_model.predict(train_features), final_model.predict(train_features)))
    sample_car = pd.DataFrame([{'car_age': 6, 'km_driven': 70000.0, 'mileage': 18.5, 'engine_cc': np.nan,
                                'max_power_bhp': 85.0, 'seats': 5.0, 'brand': 'Tesla', 'fuel': 'Petrol',
                                'seller_type': 'Individual', 'transmission': 'Manual', 'owner': 'First Owner'}])
    print(f'Hand-made record (engine_cc missing, brand Tesla never seen): '
          f'{final_model.predict(sample_car)[0]:,.0f} INR')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_experiment():
    settings = read_settings()
    seed = settings['seed']
    np.random.seed(seed)
    run_folder = Path('runs') / settings['run_name']
    run_folder.mkdir(parents=True, exist_ok=True)

    listings, table = prepare_data(settings)
    train_features, test_features, train_prices, test_prices = split_and_report(table, settings)
    check_preprocessing(table, train_features, train_prices, settings)

    folds = KFold(n_splits=settings['n_splits'], shuffle=True, random_state=seed)
    candidate_results = compare_candidates(train_features, train_prices, folds, settings)
    degree, alpha, tuning_summary = tune_ridge(train_features, train_prices, folds, settings)
    tuned_model = make_model_pipeline(seed, degree, alpha, settings['min_category_count'])
    tuned_model.fit(train_features, train_prices)
    selection = run_feature_selection(tuned_model, train_features, train_prices, folds, degree, alpha, settings)

    tuned_errors = analyse_tuned_model(tuned_model, train_features, train_prices, folds, run_folder, settings)
    final_model, final_errors, hypothesis_summary = check_log_hypothesis(
        tuned_model, tuned_errors, train_features, train_prices, folds, degree, alpha, settings)
    oof_summary = analyse_final_model(final_errors, train_prices, listings, run_folder)
    draw_learning_curve(final_model, train_features, train_prices, folds, run_folder, settings)
    test_report = run_final_test(final_model, train_features, train_prices, test_features, test_prices)

    metrics = {
        'run_name': settings['run_name'],
        'seed': seed,
        'config': settings,
        'versions': {'scikit-learn': sklearn.__version__, 'numpy': np.__version__, 'pandas': pd.__version__},
        'cv_candidates': candidate_results,
        'tuning': tuning_summary,
        'feature_selection': selection,
        'hypothesis_log_price': hypothesis_summary,
        'final_model': {'log_target': hypothesis_summary['accepted'], 'alpha': alpha, 'degree': degree},
        'oof_final': oof_summary,
        'test': test_report,
    }
    save_run(final_model, metrics, train_features, run_folder)


if __name__ == '__main__':
    run_experiment()
