"""Validate the province-level LightGBM forecast output before dashboard use."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from build_ml_features import path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/processed/thailand_next_week_forecast.csv')
    parser.add_argument('--features', default='data/processed/thailand_ml_features.csv')
    parser.add_argument('--report', default='data/reports/thailand_forecast_validation.json')
    parser.add_argument('--expected-provinces', type=int, default=77)
    args = parser.parse_args()
    errors, warnings = [], []
    required = ['province_id','province_en','forecast_week_start','forecast_week_end',
                'input_week_start','input_week_end','latest_dengue_cases','latest_case_origin',
                'predicted_cases_raw','predicted_cases','model','feature_mode']
    try:
        df = pd.read_csv(path(args.input), dtype={'province_id': str}, encoding='utf-8-sig')
    except Exception as exc:
        raise SystemExit(f'Cannot read forecast CSV: {exc}')
    missing = sorted(set(required)-set(df.columns))
    if missing:
        errors.append(f'Missing forecast columns: {missing}')
    if 'province_id' not in df.columns or len(df) != args.expected_provinces or df['province_id'].nunique() != args.expected_provinces:
        errors.append(f'Expected {args.expected_provinces} unique province forecasts')
    if not missing:
        if df.duplicated('province_id').any():
            errors.append('Duplicate forecast provinces')
        if df['province_en'].isna().any():
            errors.append('Missing province names')
        if not df['model'].eq('LightGBM').all() or not df['feature_mode'].eq('dengue_weather').all():
            errors.append('Forecast not labeled LightGBM + Weather')
        raw = pd.to_numeric(df['predicted_cases_raw'], errors='coerce').to_numpy(dtype=float)
        rounded = pd.to_numeric(df['predicted_cases'], errors='coerce').to_numpy(dtype=float)
        if not np.isfinite(raw).all() or not np.isfinite(rounded).all():
            errors.append('Missing/nonfinite model predictions')
        elif (rounded < 0).any() or not np.array_equal(np.rint(np.maximum(raw,0)), rounded):
            errors.append('Predicted case counts must be nonnegative rounded raw model outputs')
        if not df['latest_case_origin'].isin(['observed', 'estimated']).all():
            errors.append('Unexpected latest_case_origin')
        if df['latest_case_origin'].eq('estimated').any():
            warnings.append('Some input dengue cases were imputed, not observed')
        begin = pd.to_datetime(df['forecast_week_start'], errors='coerce')
        end = pd.to_datetime(df['forecast_week_end'], errors='coerce')
        source_end = pd.to_datetime(df['input_week_end'], errors='coerce')
        if begin.isna().any() or end.isna().any() or source_end.isna().any():
            errors.append('Invalid forecast or input dates')
        else:
            if begin.nunique()!=1 or end.nunique()!=1 or source_end.nunique()!=1:
                errors.append('Dates differ across provinces')
            if not (begin == source_end + pd.Timedelta(days=1)).all():
                errors.append('Forecast does not start one day after input week')
            if not (end - begin == pd.Timedelta(days=6)).all():
                errors.append('Forecast is not a 7-day reporting period')
            if not (begin.dt.dayofweek == 6).all():
                warnings.append('Forecast begins on a non-Sunday; verify DDC partial-year week convention')
        feature_file = path(args.features)
        if not feature_file.is_file():
            errors.append(f'Missing Phase 4 feature file for comparison: {feature_file}')
        else:
            features = pd.read_csv(feature_file, dtype={'province_id':str}, encoding='utf-8-sig', low_memory=False)
            if 'week_end' not in features or 'province_id' not in features:
                errors.append('Phase 4 CSV lacks week_end or province_id')
            else:
                latest = features.loc[features['week_end'].eq(features['week_end'].max())]
                if set(df['province_id']) != set(latest['province_id']):
                    errors.append('Forecast province set differs from latest Phase 4 province set')
                if 'cases_for_forecasting' in latest:
                    a = latest.set_index('province_id')['cases_for_forecasting'].astype(float)
                    b = df.set_index('province_id')['latest_dengue_cases'].astype(float)
                    if a.index.is_unique and b.index.is_unique and not a.sort_index().equals(b.sort_index()):
                        errors.append('Forecast input dengue counts differ from latest Phase 4 data')
    report = {'passed':not errors, 'errors':errors, 'warnings':warnings,
              'forecast_rows':len(df),
              'forecast_week_start':str(df['forecast_week_start'].iloc[0]) if len(df) and 'forecast_week_start' in df else None,
              'predicted_case_total':int(df['predicted_cases'].sum()) if not missing and len(df) and pd.to_numeric(df['predicted_cases'], errors='coerce').notna().all() else None}
    dest=path(args.report)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    if errors:
        raise SystemExit(1)


if __name__=='__main__':
    main()
