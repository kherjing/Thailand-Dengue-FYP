"""Validate current Thailand Phase 4 features against the saved Phase 5 LightGBM model.

Run from FYP_Code: python scripts/validate_ml_features.py
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from build_ml_features import FEATURES, ROOT, path

DEFAULT_METADATA = 'artifacts_fyp/five_ml_model_training/selected_model_metadata.json'
DEFAULT_MODEL = 'artifacts_fyp/five_ml_model_training/selected_model.joblib'
DEFAULT_INPUT = 'data/processed/thailand_ml_features.csv'


def is_true(series):
    return series.astype(str).str.strip().str.lower().isin(['true', '1'])


def model_features(model):
    names = getattr(model, 'feature_names_in_', None)
    if names is None and hasattr(model, 'named_steps'):
        prep = model.named_steps.get('prep')
        names = getattr(prep, 'feature_names_in_', None)
    return list(names) if names is not None else None


def inspect_features(df, metadata, model, expected_provinces=77):
    errors, warnings = [], []
    required = list(FEATURES) + ['province_id', 'province_en', 'week_start', 'week_end',
                                'target_next_week_date', 'model_ready', 'case_origin',
                                'reporting_days', 'dengue_cases']
    missing = sorted(set(required) - set(df.columns))
    if missing:
        return [f'Missing required CSV columns: {missing}'], warnings, None
    if df.empty:
        return ['Phase 4 feature CSV is empty'], warnings, None
    if metadata.get('selected_model') != 'LightGBM':
        errors.append('Expected selected_model=LightGBM; check training metadata')
    if metadata.get('mode') != 'dengue_weather':
        errors.append('Expected mode=dengue_weather')
    meta_features = metadata.get('feature_columns')
    if not isinstance(meta_features, list) or meta_features != FEATURES:
        errors.append('Metadata feature_columns differ from Phase 4 exact 54-feature order')
    if metadata.get('feature_count') != len(FEATURES):
        errors.append('Metadata feature_count does not match the Phase 4 feature count')
    actual_features = model_features(model)
    if actual_features is None:
        errors.append('Saved model has no identifiable input feature_names_in_; cannot confirm feature order')
    elif actual_features != FEATURES:
        errors.append('Trained pipeline input feature names/order do not match Phase 4')
    if not hasattr(model, 'predict'):
        errors.append('Saved model does not have predict()')
    elif not hasattr(model, 'named_steps') or 'prep' not in model.named_steps or 'regressor' not in model.named_steps:
        errors.append('Expected fitted Pipeline with prep and regressor steps')
    elif type(model.named_steps['regressor']).__name__ != 'LGBMRegressor':
        errors.append('Saved model regressor is not an LGBMRegressor')

    if df.duplicated(['province_id', 'week_start']).any():
        errors.append('Duplicate province-week rows in features CSV')
    if not df['case_origin'].isin(['observed', 'estimated']).all():
        errors.append('Invalid case_origin values')
    cases = pd.to_numeric(df['dengue_cases'], errors='coerce')
    if cases.isna().any() or (cases < 0).any():
        errors.append('Missing or negative historical dengue count inputs')
    ends = pd.to_datetime(df['week_end'], errors='coerce')
    starts = pd.to_datetime(df['week_start'], errors='coerce')
    targets = pd.to_datetime(df['target_next_week_date'], errors='coerce')
    if ends.isna().any() or starts.isna().any() or targets.isna().any():
        errors.append('Invalid week_start/week_end/target_next_week_date')
        return errors, warnings, None
    last_end = ends.max()
    last = df.loc[ends.eq(last_end)].copy()
    if len(last) != expected_provinces or last['province_id'].nunique() != expected_provinces:
        errors.append(f'Latest reporting week must contain {expected_provinces} unique provinces; got {len(last)} rows')
    ready = is_true(last['model_ready'])
    if not ready.all():
        errors.append(f'Only {int(ready.sum())}/{len(last)} latest records are model_ready')
    if not last['reporting_days'].eq(7).all():
        errors.append('Latest input reporting week is not a complete 7-day week')
    if last[FEATURES].isna().any().any():
        errors.append('Latest model inputs contain missing feature values')
    numeric_features = [c for c in FEATURES if c != 'province']
    for c in numeric_features:
        values = pd.to_numeric(last[c], errors='coerce')
        if not np.isfinite(values).all():
            errors.append(f'Latest model input {c} contains nonnumeric or nonfinite values')
    last_target = targets.loc[last.index]
    if not (last_target == last_end + pd.Timedelta(days=1)).all():
        errors.append('Target week must begin the day after the last input week ends')
    if last_target.nunique() != 1:
        errors.append('Latest province rows have inconsistent target_next_week_date')
    if last['province'].isna().any():
        errors.append('Missing historical model province labels')
    if hasattr(model, 'named_steps') and 'prep' in model.named_steps:
        try:
            encoder = model.named_steps['prep'].named_transformers_['province']
            trained_names = set(map(str, encoder.categories_[0]))
            unknown = sorted(set(last['province'].astype(str)) - trained_names)
            if unknown:
                errors.append(f'Province names absent from trained encoder: {unknown}')
        except (AttributeError, KeyError, IndexError, TypeError) as exc:
            errors.append(f'Could not verify trained province encoder: {exc}')
    if last['case_origin'].eq('estimated').any():
        warnings.append('Latest inputs include imputed dengue cases; forecasts inherit this uncertainty')
    if str(metadata.get('training_weather_source', '')).lower().find('nasa') >= 0:
        warnings.append('Historical model trained with NASA weather; operational inputs use Open-Meteo ERA5/IFS. Check variable definitions, units and distribution shift.')
    return errors, warnings, last


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=DEFAULT_INPUT)
    parser.add_argument('--metadata', default=DEFAULT_METADATA)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--report', default='data/reports/ml_feature_validation.json')
    parser.add_argument('--expected-provinces', type=int, default=77)
    args = parser.parse_args()
    errors = []
    warnings = []
    last = None
    df = None
    metadata = None
    model = None
    for label, candidate in [('features', args.input), ('metadata', args.metadata), ('model', args.model)]:
        if not path(candidate).is_file():
            errors.append(f'{label} file not found: {path(candidate)}')
    if not errors:
        try:
            df = pd.read_csv(path(args.input), dtype={'province_id': str}, encoding='utf-8-sig', low_memory=False)
            metadata = json.loads(path(args.metadata).read_text(encoding='utf-8'))
            model = joblib.load(path(args.model))  # Load only your OWN trusted model file.
            errors, warnings, last = inspect_features(df, metadata, model, args.expected_provinces)
        except Exception as exc:
            errors.append(f'Unable to validate input/model: {type(exc).__name__}: {exc}')
    report = {
        'passed': not errors, 'errors': errors, 'warnings': warnings,
        'latest_week_end': str(last['week_end'].iloc[0]) if last is not None and len(last) else None,
        'forecast_week_start': str(last['target_next_week_date'].iloc[0]) if last is not None and len(last) else None,
        'ready_provinces': len(last) if last is not None and not errors else 0,
        'feature_columns': len(FEATURES), 'metadata_checked': metadata is not None,
        'saved_model_checked': model is not None,
    }
    dest = path(args.report)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
