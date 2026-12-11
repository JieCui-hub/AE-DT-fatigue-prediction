"""Supplementary validation controls: nested source LOGO, target-only controls, weight-mapping transformations, label permutations, and source-target condition coverage (Supplementary Figs. 7, 10, 11)."""

from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, LeaveOneGroupOut, ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from condition_reweighting_transfer import (
    AE_COLUMNS,
    SOURCE_CONDITIONS,
    TARGET_CONDITIONS,
    learn_reweighting,
    literature_groups,
    load_transfer_data,
    target_prior,
)
from filter_state_fatigue_models import MODEL_ORDER, load_source, make_model, matrix

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = (
    REPOSITORY_ROOT / 'Data' / 'Supplementary_Data.xlsx'
    if (REPOSITORY_ROOT / 'Data' / 'Supplementary_Data.xlsx').exists()
    else REPOSITORY_ROOT / 'data' / 'Supplementary_Data.xlsx'
)

CURRENT_PANELS = ('S7a', 'S7b', 'S7c', 'S10a', 'S10b', 'S10c', 'S11a', 'S11b', 'S11_summary')


def source_groups(source: pd.DataFrame) -> np.ndarray:
    columns = ['Temperature (C)', 'Max Stress (MPa)', 'Stress Ratio', 'Orientation']
    return pd.factorize(pd.MultiIndex.from_frame(source[columns]), sort=True)[0]


def source_model_grid(name: str):
    if name == 'XGBoost':
        estimator = XGBRegressor(
            objective='reg:squarederror',
            n_estimators=120,
            learning_rate=0.035,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=2.0,
            random_state=20260830,
            n_jobs=1,
            verbosity=0,
        )
        grid = list(ParameterGrid({'max_depth': [2, 3], 'min_child_weight': [1.0, 2.0]}))
    elif name == 'ExtraTrees':
        estimator = ExtraTreesRegressor(n_estimators=240, max_features=0.9, random_state=20260830, n_jobs=1)
        grid = list(ParameterGrid({'max_depth': [4, 6], 'min_samples_leaf': [1, 2]}))
    elif name == 'RandomForest':
        estimator = RandomForestRegressor(n_estimators=240, max_features=0.9, random_state=20260830, n_jobs=1)
        grid = list(ParameterGrid({'max_depth': [4, 6], 'min_samples_leaf': [1, 2]}))
    else:
        estimator = GradientBoostingRegressor(
            n_estimators=120,
            learning_rate=0.035,
            subsample=0.9,
            loss='huber',
            random_state=20260830,
        )
        grid = list(ParameterGrid({'max_depth': [1, 2], 'min_samples_leaf': [1, 2]}))
    return estimator, grid


def nested_group_source(source: pd.DataFrame) -> pd.DataFrame:
    y = source['log10_Nf'].to_numpy(float)
    groups = source_groups(source)
    states = {
        'Conditions only': matrix(source, 'Condition-only').to_numpy(float),
        'Conditions + AE': matrix(source, '91.15% removed').to_numpy(float),
    }
    outer = list(LeaveOneGroupOut().split(np.arange(len(y)), y, groups))
    prediction_rows = []
    for state, x in states.items():
        for model_name in MODEL_ORDER:
            base_estimator, grid = source_model_grid(model_name)
            for outer_fold, (train, test) in enumerate(outer, start=1):
                train_groups = groups[train]
                inner = GroupKFold(n_splits=min(3, len(np.unique(train_groups))))
                candidates = []
                for params in grid:
                    fold_scores = []
                    for inner_train, inner_valid in inner.split(x[train], y[train], train_groups):
                        model = clone(base_estimator).set_params(**params)
                        model.fit(x[train][inner_train], y[train][inner_train])
                        pred = model.predict(x[train][inner_valid])
                        fold_scores.append(mean_absolute_error(y[train][inner_valid], pred))
                    candidates.append((float(np.mean(fold_scores)), params))
                _, best_params = min(candidates, key=lambda item: item[0])
                final_model = clone(base_estimator).set_params(**best_params)
                final_model.fit(x[train], y[train])
                pred = final_model.predict(x[test])
                for position, row_index in enumerate(test):
                    prediction_rows.append({
                        'State': state,
                        'Model': model_name,
                        'Outer fold': outer_fold,
                        'Sample index': int(source.iloc[row_index]['Sample index']),
                        'Observed log10_Nf': y[row_index],
                        'Predicted log10_Nf': float(pred[position]),
                    })
    predictions = pd.DataFrame(prediction_rows)
    summary_rows = []
    for (state, model_name), frame in predictions.groupby(['State', 'Model'], sort=False):
        summary_rows.append({
            'State': state,
            'Model': model_name,
            'Nested LOGO OOF R2': r2_score(frame['Observed log10_Nf'], frame['Predicted log10_Nf']),
            'Nested LOGO OOF RMSE_log10': math.sqrt(mean_squared_error(frame['Observed log10_Nf'], frame['Predicted log10_Nf'])),
            'Nested LOGO OOF MAE_log10': mean_absolute_error(frame['Observed log10_Nf'], frame['Predicted log10_Nf']),
        })
    return pd.DataFrame(summary_rows)


def source_split_uncertainty(source: pd.DataFrame) -> pd.DataFrame:
    y = source['log10_Nf'].to_numpy(float)
    groups = source_groups(source)
    base = matrix(source, 'Condition-only').to_numpy(float)
    ae = matrix(source, '91.15% removed').to_numpy(float)
    rows = []
    splitter = GroupShuffleSplit(n_splits=50, test_size=0.2, random_state=20260813)
    for split, (train, test) in enumerate(splitter.split(base, y, groups), start=1):
        for model_name in MODEL_ORDER:
            predictions = {}
            for state, x in (('Conditions only', base), ('Conditions + AE', ae)):
                model = make_model(model_name, 1000 + split)
                model.fit(x[train], y[train])
                predictions[state] = model.predict(x[test])
            base_mae = mean_absolute_error(y[test], predictions['Conditions only'])
            ae_mae = mean_absolute_error(y[test], predictions['Conditions + AE'])
            rows.append({
                'Split': split,
                'Model': model_name,
                'Test records': len(test),
                'Base MAE_log10': base_mae,
                'AE MAE_log10': ae_mae,
                'MAE reduction (Base - AE)': base_mae - ae_mae,
            })
    return pd.DataFrame(rows)


def augment_weight_intervals(weight_detail: pd.DataFrame, weight_summary: pd.DataFrame) -> pd.DataFrame:
    result = weight_summary.copy()
    rng = np.random.RandomState(20260830)
    for row_index, condition in enumerate(result['Condition']):
        for state, prefix in (('Base', 'Base'), ('Base + AE', 'Enhanced')):
            raw_values = weight_detail.loc[weight_detail['State'].eq(state), condition].to_numpy(float)
            values = raw_values[np.isfinite(raw_values)]
            indices = rng.randint(0, len(values), size=(10000, len(values)))
            interval = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
            result.loc[row_index, f'{prefix} share CI95 low'] = interval[0]
            result.loc[row_index, f'{prefix} share CI95 high'] = interval[1]
            result.loc[row_index, f'{prefix} valid splits'] = len(values)
    return result


def tuned_target_prediction(features: pd.DataFrame, target: np.ndarray, groups: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    grid = list(ParameterGrid({'svr__C': [3.0, 10.0, 30.0], 'svr__epsilon': [0.05, 0.10], 'svr__gamma': ['scale', 0.1, 0.3]}))
    inner = GroupKFold(n_splits=min(3, len(np.unique(groups[train]))))
    pipeline = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), SVR(kernel='rbf'))
    candidates = []
    for params in grid:
        scores = []
        for in_train, in_valid in inner.split(features.iloc[train], target[train], groups[train]):
            model = clone(pipeline).set_params(**params)
            model.fit(features.iloc[train].iloc[in_train], target[train][in_train])
            pred = model.predict(features.iloc[train].iloc[in_valid])
            scores.append(mean_absolute_error(target[train][in_valid], pred))
        candidates.append((float(np.mean(scores)), params))
    _, selected = min(candidates, key=lambda item: item[0])
    model = clone(pipeline).set_params(**selected)
    model.fit(features.iloc[train], target[train])
    return model.predict(features.iloc[test])


def target_baselines(literature: pd.DataFrame, base_weights: np.ndarray, ae_weights: np.ndarray) -> pd.DataFrame:
    y = literature['log10_Nf'].to_numpy(float)
    groups = literature_groups(literature)
    condition_features = literature[TARGET_CONDITIONS]
    split_sets = {
        'Repeated group': list(GroupShuffleSplit(n_splits=50, test_size=0.2, random_state=20260717).split(condition_features, y, groups)),
        'LOGO': list(LeaveOneGroupOut().split(condition_features, y, groups)),
    }
    prediction_rows = []
    for family, splits in split_sets.items():
        for split, (train, test) in enumerate(splits, start=1):
            model_predictions = {
                'Base-weighted conditions': target_prior(condition_features, y, train, test, base_weights),
                'AE-weighted conditions': target_prior(condition_features, y, train, test, ae_weights),
                'Target-only conditions': tuned_target_prediction(condition_features, y, groups, train, test),
            }
            for label, pred in model_predictions.items():
                for position, row_index in enumerate(test):
                    prediction_rows.append({
                        'Split family': family,
                        'Split': split,
                        'Model': label,
                        'Row index': int(row_index),
                        'Observed log10_Nf': y[row_index],
                        'Predicted log10_Nf': float(pred[position]),
                    })
    consensus = pd.DataFrame(prediction_rows).groupby(['Split family', 'Model', 'Row index'], as_index=False).agg(
        Observed=('Observed log10_Nf', 'first'),
        Predicted=('Predicted log10_Nf', 'mean'),
    )
    rows = []
    for (family, label), frame in consensus.groupby(['Split family', 'Model'], sort=False):
        rows.append({
            'Split family': family,
            'Model': label,
            'Consensus R2': r2_score(frame['Observed'], frame['Predicted']),
            'Consensus RMSE_log10': math.sqrt(mean_squared_error(frame['Observed'], frame['Predicted'])),
            'Consensus MAE_log10': mean_absolute_error(frame['Observed'], frame['Predicted']),
            'Records': len(frame),
        })
    return pd.DataFrame(rows)


def normalize_weights(values: np.ndarray) -> np.ndarray:
    values = np.maximum(np.asarray(values, dtype=float), 1e-8)
    return values / values.sum()


def weight_mapping_sensitivity(literature: pd.DataFrame, base_weights: np.ndarray, ae_weights: np.ndarray) -> pd.DataFrame:
    y = literature['log10_Nf'].to_numpy(float)
    groups = literature_groups(literature)
    features = literature[TARGET_CONDITIONS]
    mappings = {
        'Base': normalize_weights(base_weights),
        'Direct linear': normalize_weights(ae_weights),
        'Square-root softened': normalize_weights(np.sqrt(ae_weights)),
        '50% shrinkage to Base': normalize_weights(0.5 * ae_weights + 0.5 * base_weights),
        'Minimum-share clipped': normalize_weights(np.maximum(ae_weights, 0.10)),
    }
    split_sets = {
        'Repeated group': list(GroupShuffleSplit(n_splits=50, test_size=0.2, random_state=20260717).split(features, y, groups)),
        'LOGO': list(LeaveOneGroupOut().split(features, y, groups)),
    }
    rows = []
    for family, splits in split_sets.items():
        for split, (train, test) in enumerate(splits, start=1):
            for label, weights in mappings.items():
                pred = target_prior(features, y, train, test, weights)
                for position, row_index in enumerate(test):
                    rows.append({
                        'Split family': family,
                        'Split': split,
                        'Mapping': label,
                        'Row index': int(row_index),
                        'Observed log10_Nf': y[row_index],
                        'Predicted log10_Nf': float(pred[position]),
                    })
    consensus = pd.DataFrame(rows).groupby(['Split family', 'Mapping', 'Row index'], as_index=False).agg(
        Observed=('Observed log10_Nf', 'first'),
        Predicted=('Predicted log10_Nf', 'mean'),
    )
    summary = []
    for (family, mapping), frame in consensus.groupby(['Split family', 'Mapping'], sort=False):
        summary.append({
            'Split family': family,
            'Mapping': mapping,
            'Consensus R2': r2_score(frame['Observed'], frame['Predicted']),
            'Consensus MAE_log10': mean_absolute_error(frame['Observed'], frame['Predicted']),
        })
    return pd.DataFrame(summary)


def placebo_weight_permutations(literature: pd.DataFrame, base_weights: np.ndarray, ae_weights: np.ndarray) -> pd.DataFrame:
    y = literature['log10_Nf'].to_numpy(float)
    groups = literature_groups(literature)
    features = literature[TARGET_CONDITIONS]
    splits = list(GroupShuffleSplit(n_splits=50, test_size=0.2, random_state=20260717).split(features, y, groups))

    def consensus_score(weights: np.ndarray) -> float:
        rows = []
        for _, (train, test) in enumerate(splits, start=1):
            pred = target_prior(features, y, train, test, weights)
            for position, row_index in enumerate(test):
                rows.append((row_index, y[row_index], pred[position]))
        frame = pd.DataFrame(rows, columns=['row', 'observed', 'predicted'])
        consensus = frame.groupby('row', as_index=False).agg(observed=('observed', 'first'), predicted=('predicted', 'mean'))
        return r2_score(consensus['observed'], consensus['predicted'])

    base_score = consensus_score(base_weights)
    observed_score = consensus_score(ae_weights)
    rows = [{'Type': 'Observed AE mapping', 'Permutation': 'identity', 'Consensus R2': observed_score, 'Delta R2 vs Base': observed_score - base_score}]
    for permutation in itertools.permutations(range(4)):
        if tuple(permutation) == (0, 1, 2, 3):
            continue
        weights = normalize_weights(ae_weights[list(permutation)])
        score = consensus_score(weights)
        rows.append({
            'Type': 'Placebo label permutation',
            'Permutation': '-'.join(map(str, permutation)),
            'Consensus R2': score,
            'Delta R2 vs Base': score - base_score,
        })
    result = pd.DataFrame(rows)
    result['Base consensus R2'] = base_score
    placebo = result.loc[result['Type'].eq('Placebo label permutation'), 'Consensus R2']
    result['One-sided empirical p'] = (1 + int(np.sum(placebo >= observed_score))) / (1 + len(placebo))
    return result


def domain_coverage(source: pd.DataFrame, literature: pd.DataFrame):
    source_frame = pd.get_dummies(source[SOURCE_CONDITIONS + ['Orientation']], columns=['Orientation'], prefix='Orientation', dtype=float)
    rename = {
        'Temperature (C)': 'temperature_C',
        'Max Stress (MPa)': 'sigma_max_MPa',
        'Stress Ratio': 'stress_ratio_R',
        'Orientation_[001]': 'orientation_family_001',
        'Orientation_[011]': 'orientation_family_011',
        'Orientation_[111]': 'orientation_family_111',
    }
    source_frame = source_frame.rename(columns=rename)
    for column in TARGET_CONDITIONS:
        if column not in source_frame:
            source_frame[column] = 0.0
    source_frame = source_frame[TARGET_CONDITIONS].astype(float)
    target_frame = literature[TARGET_CONDITIONS].astype(float)
    combined = pd.concat([source_frame.assign(Domain='Source'), target_frame.assign(Domain='Target')], ignore_index=True)
    scaler = StandardScaler().fit(combined[TARGET_CONDITIONS])
    scaled = scaler.transform(combined[TARGET_CONDITIONS])
    pca = PCA(n_components=2, random_state=20260830).fit(scaled)
    scores = pca.transform(scaled)
    pca_frame = pd.DataFrame({
        'PC1': scores[:, 0],
        'PC2': scores[:, 1],
        'Domain': combined['Domain'],
        'Explained variance PC1': pca.explained_variance_ratio_[0],
        'Explained variance PC2': pca.explained_variance_ratio_[1],
    })
    source_scaled = scaled[:len(source_frame)]
    target_scaled = scaled[len(source_frame):]
    nearest = np.sqrt(((target_scaled[:, None, :] - source_scaled[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    covariance = LedoitWolf().fit(source_scaled)
    mahalanobis = np.sqrt(covariance.mahalanobis(target_scaled))
    continuous = ['temperature_C', 'sigma_max_MPa', 'stress_ratio_R']
    inside = np.ones(len(target_frame), dtype=bool)
    for column in continuous:
        inside &= target_frame[column].between(source_frame[column].min(), source_frame[column].max()).to_numpy()
    ori_cols = [c for c in TARGET_CONDITIONS if c.startswith('orientation_')]
    source_orientations = source_frame[ori_cols].columns[source_frame[ori_cols].sum(axis=0) > 0]
    inside &= target_frame[source_orientations].sum(axis=1).gt(0).to_numpy()
    distance_frame = pd.DataFrame({
        'Target row': np.arange(1, len(target_frame) + 1),
        'Nearest-source standardized distance': nearest,
        'Source-Mahalanobis distance': mahalanobis,
        'Within source marginal condition ranges': inside,
    })
    summary = pd.DataFrame([{
        'Source records': len(source_frame),
        'Target records': len(target_frame),
        'PC1 variance fraction': pca.explained_variance_ratio_[0],
        'PC2 variance fraction': pca.explained_variance_ratio_[1],
        'Target within source marginal condition ranges (n)': int(inside.sum()),
        'Target within source marginal condition ranges (%)': 100.0 * float(inside.mean()),
        'Median nearest-source standardized distance': float(np.median(nearest)),
        '95th percentile source-Mahalanobis distance': float(np.quantile(mahalanobis, 0.95)),
    }])
    return pca_frame, distance_frame, summary


def calculate_panel(panel: str, data_path: Path) -> pd.DataFrame:
    source = load_source(data_path)
    _, literature = load_transfer_data(data_path)
    if panel == 'S7a':
        return nested_group_source(source)
    if panel == 'S7b':
        return source_split_uncertainty(source)
    if panel == 'S7c':
        detail, summary, _, _ = learn_reweighting(source, AE_COLUMNS, 'Base + AE')
        return augment_weight_intervals(detail, summary)
    if panel in {'S10a', 'S10b', 'S10c'}:
        _, _, base_w, ae_w = learn_reweighting(source, AE_COLUMNS, 'Base + AE')
        if panel == 'S10a':
            return target_baselines(literature, base_w, ae_w)
        if panel == 'S10b':
            return weight_mapping_sensitivity(literature, base_w, ae_w)
        return placebo_weight_permutations(literature, base_w, ae_w)
    pca_frame, distance_frame, summary = domain_coverage(source, literature)
    if panel == 'S11a':
        return pca_frame
    if panel == 'S11b':
        return distance_frame
    return summary


def main():
    parser = argparse.ArgumentParser(description='Generate supplementary validation control tables (Supplementary Figs. 7, 10, 11).')
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA, help='Input workbook (default: Data/Supplementary_Data.xlsx).')
    parser.add_argument('--panel', choices=CURRENT_PANELS, required=True)
    parser.add_argument('--output', type=Path, help='Output .csv or .xlsx file.')
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f'Input workbook not found: {args.data}')
    if args.output is None:
        args.output = REPOSITORY_ROOT / 'results' / f'{Path(__file__).stem}_{args.panel}.csv'
    if args.output.suffix.lower() not in {'.csv', '.xlsx'}:
        parser.error('--output must end in .csv or .xlsx')
    result = calculate_panel(args.panel, args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == '.xlsx':
        result.to_excel(args.output, index=False)
    else:
        result.to_csv(args.output, index=False)
    print(f'{args.panel}: {len(result)} rows -> {args.output}')


if __name__ == '__main__':
    main()
