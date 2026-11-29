"""Phase 5: produce next-week Thailand province forecasts with the selected LightGBM.

Requires Phase 4 output and the saved 2016–2025 fitted model/metadata.
    python scripts/predict_next_week.py
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from build_ml_features import FEATURES, path
from validate_ml_features import inspect_features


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
    clipped = np.maximum(raw, 0.0)
    integer_cases = np.rint(clipped).astype('int64')
    forecast_start = pd.to_datetime(latest['target_next_week_date'], errors='raise')
    forecast_end = forecast_start + pd.Timedelta(days=6)
    # Model was trained only for full 7-day target weeks. The DDC year-boundary
    # reporting week can have fewer days; never silently forecast 7 days then.
    if not (forecast_start.dt.year == forecast_end.dt.year).all():
        raise ValueError(
            'Next DDC reporting week crosses a calendar-year boundary and is shorter '
            'than seven days. This trained model targets full seven-day weeks only; '
            'do not publish a forecast for the partial period without a validated method.'
        )
    result = pd.DataFrame({
        'province_id': latest['province_id'].values,
        'province_en': latest['province_en'].values,
        'health_region': latest['health_region'].values if 'health_region' in latest else pd.NA,
        'forecast_week_start': forecast_start.dt.strftime('%Y-%m-%d').values,
        'forecast_week_end': forecast_end.dt.strftime('%Y-%m-%d').values,
        'input_week_start': latest['week_start'].values,
        'input_week_end': latest['week_end'].values,
        'latest_dengue_cases': latest['dengue_cases'].values,
        'latest_case_origin': latest['case_origin'].values,
        'predicted_cases_raw': raw,
        'predicted_cases': integer_cases,
        'model': metadata['selected_model'],
        'feature_mode': metadata['mode'],
        'model_training_weather_source': metadata.get('training_weather_source', 'unknown'),
        'operational_weather_source': 'Open-Meteo (ERA5/IFS)',
    }).sort_values(['province_id']).reset_index(drop=True)
    destination = path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix('.tmp')
    result.to_csv(temp, index=False, encoding='utf-8-sig')
    temp.replace(destination)
    print('PHASE 5 FORECAST SAVED')
    print('Forecast:', result['forecast_week_start'].iloc[0], 'to', result['forecast_week_end'].iloc[0])
    print('Provinces:', len(result))
    print('Predicted dengue cases (total):', int(result['predicted_cases'].sum()))
    print('Saved:', destination)
    print('NOTE: Predictions are estimates, not DDC observations. LightGBM selected using chronological CV MAE; 2025 test metrics are retrospective.')


if __name__ == '__main__':
    main()
