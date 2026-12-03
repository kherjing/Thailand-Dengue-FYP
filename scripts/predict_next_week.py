"""Phase 5: produce next-week Thailand province forecasts with the selected LightGBM.

Requires Phase 4 output and the saved 2016–2025 fitted model/metadata.
    python scripts/predict_next_week.py
"""
import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from build_ml_features import FEATURES, path


def ddc_target_period(start_value):
    """Return DDC target period, never an arbitrary seven-day date range."""
    begin = pd.Timestamp(start_value).date()
    jan1 = date(begin.year, 1, 1)
    first_sat = jan1 + timedelta(days=(5-jan1.weekday()) % 7)
    if begin == jan1:
        return begin, first_sat
    if begin.weekday() != 6 or begin <= first_sat:
        raise ValueError(f'Unexpected DDC reporting start: {begin}')
    return begin, min(begin + timedelta(days=6), date(begin.year,12,31))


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
        errors.append('LightGBM input reporting_days must be normalized to seven')
    if ('actual_reporting_days' not in last or
        not pd.to_numeric(last['actual_reporting_days'], errors='coerce').between(1,7).all()):
        errors.append('Missing or invalid actual DDC reporting duration')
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
    parser.add_argument('--input', default='data/processed/thailand_ml_features.csv')
    parser.add_argument('--model', default='artifacts_fyp/five_ml_model_training/selected_model.joblib')
    parser.add_argument('--metadata', default='artifacts_fyp/five_ml_model_training/selected_model_metadata.json')
    parser.add_argument('--output', default='data/processed/thailand_next_week_forecast.csv')
    parser.add_argument('--expected-provinces', type=int, default=77)
    args = parser.parse_args()

    for label, filename in [('features', args.input), ('model', args.model), ('metadata', args.metadata)]:
        if not path(filename).is_file():
            raise FileNotFoundError(f'{label} file missing: {path(filename)}')
    df = pd.read_csv(path(args.input), encoding='utf-8-sig', dtype={'province_id': str}, low_memory=False)
    metadata = json.loads(path(args.metadata).read_text(encoding='utf-8'))
    if metadata.get('selected_model') != 'LightGBM' or metadata.get('mode') != 'dengue_weather':
        raise ValueError('Forecast requires newly CV-selected LightGBM + dengue_weather metadata.')
    model = joblib.load(path(args.model))  # Only use your own trusted joblib file.
    errors, warnings, latest = inspect_features(df, metadata, model, args.expected_provinces)
    feature_report = {'passed': not errors, 'errors': errors, 'warnings': warnings,
                      'latest_week_end': str(latest['week_end'].iloc[0]) if latest is not None and len(latest) else None,
                      'ready_provinces': len(latest) if latest is not None and not errors else 0,
                      'feature_columns': len(FEATURES), 'metadata_checked': True, 'saved_model_checked': True}
    feature_report_file=path('data/reports/ml_feature_validation.json')
    feature_report_file.parent.mkdir(parents=True,exist_ok=True)
    feature_report_file.write_text(json.dumps(feature_report,indent=2),encoding='utf-8')
    if errors:
        raise ValueError('Phase 5 blocked by feature/model compatibility errors:\n- ' + '\n- '.join(errors))
    for msg in warnings:
        print('WARNING:', msg)

    # No target-week cases or target-week meteorology are used here.
    X = latest.loc[:, FEATURES].copy()
    for col in FEATURES:
        if col != 'province':
            X[col] = pd.to_numeric(X[col], errors='raise')
    raw = np.asarray(model.predict(X), dtype=float).reshape(-1)
    if len(raw) != len(latest) or not np.isfinite(raw).all():
        raise ValueError('Model returned wrong number of predictions or nonfinite predictions')
    forecast_start = pd.to_datetime(latest['target_next_week_date'], errors='raise')
    if forecast_start.nunique() != 1:
        raise ValueError('Expected exactly one DDC target period')
    target_begin, target_finish = ddc_target_period(forecast_start.iloc[0])
    forecast_end = pd.Series(pd.Timestamp(target_finish), index=latest.index)
    target_days = (target_finish-target_begin).days + 1
    # Predict 7-day equivalent using the original fitted model, then convert
    # to the actual DDC target length. This is an exploratory extrapolation:
    # no independently validated short-period accuracy is claimed.
    adjusted_raw = np.maximum(raw, 0.0) * (target_days / 7.0)
    integer_cases = np.rint(adjusted_raw).astype('int64')
    result = pd.DataFrame({
        'province_id': latest['province_id'].values,
        'province_en': latest['province_en'].values,
        'health_region': latest['health_region'].values if 'health_region' in latest else pd.NA,
        'forecast_week_start': forecast_start.dt.strftime('%Y-%m-%d').values,
        'forecast_week_end': forecast_end.dt.strftime('%Y-%m-%d').values,
        'input_week_start': latest['week_start'].values,
        'input_week_end': latest['week_end'].values,
        'latest_dengue_cases': latest['cases_for_forecasting'].values,
        'latest_reporting_days': latest['actual_reporting_days'].values,
        'input_model_week_combined': latest['model_week_combined'].values,
        'input_model_source_periods': latest['model_source_periods'].values,
        'input_model_source_weeks': latest['model_source_weeks'].values,
        'forecast_reporting_days': target_days,
        'forecast_duration_adjustment': target_days / 7.0,
        'predicted_cases_7day_equivalent_raw': raw,
        'partial_week_method': ('target_duration_proration' if target_days < 7 else
                                'merged_calendar_boundary_model_input' if latest['model_week_combined'].all() else
                                'seven_day_model_input'),
        'short_week_method_validated': False,
        'latest_case_origin': latest['case_origin'].values,
        'predicted_cases_raw': adjusted_raw,
        'predicted_cases': integer_cases,
        'model': metadata['selected_model'],
        'feature_mode': metadata['mode'],
        'model_training_weather_source': metadata.get('training_weather_source', 'unknown'),
        'operational_weather_source': 'Open-Meteo (ERA5/IFS)',
    }).sort_values(['province_id']).reset_index(drop=True)
    # Integrated forecast validation (formerly validate_forecast.py).
    validation_errors=[]
    if len(result)!=args.expected_provinces or result['province_id'].nunique()!=args.expected_provinces:
        validation_errors.append('Expected 77 distinct province forecasts')
    if result['province_id'].duplicated().any():
        validation_errors.append('Duplicate province forecasts')
    if not result['model'].eq('LightGBM').all() or not result['feature_mode'].eq('dengue_weather').all():
        validation_errors.append('Incorrect forecast model or feature mode')
    if not np.array_equal(np.rint(np.maximum(result['predicted_cases_raw'],0)).astype('int64'),result['predicted_cases'].to_numpy()):
        validation_errors.append('Predicted counts differ from rounded model output')
    if not result['latest_case_origin'].isin(['observed','estimated']).all():
        validation_errors.append('Invalid case origin')
    if result['forecast_week_start'].nunique()!=1 or result['forecast_week_end'].nunique()!=1:
        validation_errors.append('Forecast contains multiple weeks')
    if not (pd.to_datetime(result['forecast_week_start']) == pd.to_datetime(result['input_week_end'])+pd.Timedelta(days=1)).all():
        validation_errors.append('Forecast does not begin after input week')
    duration = (pd.to_datetime(result['forecast_week_end']) -
                pd.to_datetime(result['forecast_week_start'])).dt.days + 1
    if not duration.eq(target_days).all() or not duration.between(1,7).all():
        validation_errors.append('Forecast duration disagrees with DDC calendar')
    if not np.allclose(result['predicted_cases_raw'].to_numpy(),
                       np.maximum(result['predicted_cases_7day_equivalent_raw'].to_numpy(), 0) *
                       result['forecast_duration_adjustment'].to_numpy()):
        validation_errors.append('Predicted short-week cases do not match duration adjustment')
    input_cases=latest.set_index('province_id')['cases_for_forecasting'].astype(float)
    output_cases=result.set_index('province_id')['latest_dengue_cases'].astype(float)
    if not input_cases.sort_index().equals(output_cases.sort_index()):
        validation_errors.append('Forecast input cases differ from feature input')
    forecast_report={'passed':not validation_errors,'errors':validation_errors,
                     'warnings':['Some input cases were statistically imputed'] if result['latest_case_origin'].eq('estimated').any() else [],
                     'forecast_rows':len(result),
                     'forecast_week_start':str(result['forecast_week_start'].iloc[0]),
                     'predicted_case_total':int(result['predicted_cases'].sum())}
    forecast_report_file=path('data/reports/thailand_forecast_validation.json')
    forecast_report_file.parent.mkdir(parents=True,exist_ok=True)
    forecast_report_file.write_text(json.dumps(forecast_report,indent=2),encoding='utf-8')
    if validation_errors:
        raise ValueError('Forecast validation failed: '+ '; '.join(validation_errors))
    destination = path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix('.tmp')
    result.to_csv(temp, index=False, encoding='utf-8-sig')
    temp.replace(destination)
    print('PHASE 5 FORECAST SAVED')
    print('Forecast:', result['forecast_week_start'].iloc[0], 'to', result['forecast_week_end'].iloc[0])
    print('Provinces:', len(result))
    print('DDC target reporting days:', target_days, '/ 7')
    if target_days < 7:
        print('WARNING: Short-week forecast is duration-adjusted from a 7-day model; '
              'NOT independently validated for partial periods.')
    print('Predicted dengue cases (total):', int(result['predicted_cases'].sum()))
    print('Saved:', destination)
    print('NOTE: Predictions are estimates, not DDC observations. LightGBM selected using chronological CV MAE; 2025 test metrics are retrospective.')


if __name__ == '__main__':
    main()
