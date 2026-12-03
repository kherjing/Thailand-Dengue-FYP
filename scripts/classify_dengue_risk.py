"""Turn Phase 5 province forecasts into study-defined dengue risk categories.

Method: predicted weekly incidence per 100,000 using province population; risk
cutoffs are that province's historical weekly incidence P50 and P75 from
2016–2024. These are research-defined labels, NOT official DDC/WHO cutoffs.

Run from FYP_Code:
    python scripts/classify_dengue_risk.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def province_key(value):
    return ''.join(ch for ch in str(value).casefold() if ch.isalnum())


def find_historical(explicit):
    if explicit:
        p = resolve_path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f'Historical file not found: {p}')
        return p
    candidates = [
        ROOT / 'data' / 'thailand_dengue_nasa_features_FULL.csv',
        ROOT / 'thailand_dengue_nasa_features_FULL.csv',
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError('Historical dataset not found. Pass --historical path/to/file.csv')


def make_risk(forecast, historical, calibration_end_year=2024, population=None):
    required_forecast = {'province_id', 'province_en', 'forecast_week_start',
                         'forecast_week_end', 'predicted_cases'}
    required_history = {'province', 'year', 'week_start', 'dengue_cases', 'population'}
    if required_forecast - set(forecast.columns):
        raise ValueError(f'Forecast missing columns: {sorted(required_forecast - set(forecast.columns))}')
    if required_history - set(historical.columns):
        raise ValueError(f'Historical file missing columns: {sorted(required_history - set(historical.columns))}')
    if forecast.empty or forecast['province_id'].duplicated().any():
        raise ValueError('Forecast is empty or contains duplicate provinces')
    if forecast['forecast_week_start'].nunique() != 1:
        raise ValueError('Forecast contains more than one forecast week')

    hist = historical.copy()
    hist['province_key'] = hist['province'].map(province_key)
    hist['year'] = pd.to_numeric(hist['year'], errors='raise').astype(int)
    hist['week_start'] = pd.to_datetime(hist['week_start'], errors='raise')
    for c in ('dengue_cases', 'population'):
        hist[c] = pd.to_numeric(hist[c], errors='raise')
    if hist[['dengue_cases','population']].isna().any().any() or (hist['dengue_cases'] < 0).any() or (hist['population'] <= 0).any():
        raise ValueError('Historical cases/population must be complete, with nonnegative cases and positive population')
    if hist.duplicated(['province_key', 'week_start']).any():
        raise ValueError('Duplicate province-week records in historical dataset')
    if (hist.groupby(['province_key','year'])['population'].nunique() > 1).any():
        raise ValueError('Population varies within a province-year; check historical data')

    calibration = hist.loc[hist['year'] <= calibration_end_year].copy()
    if calibration.empty:
        raise ValueError('No records before calibration end year')
    calibration['historical_weekly_incidence'] = calibration['dengue_cases'] / calibration['population'] * 100000
    thresholds = calibration.groupby('province_key', as_index=False).agg(
        low_cutoff_per_100k=('historical_weekly_incidence', lambda s: s.quantile(0.50)),
        high_cutoff_per_100k=('historical_weekly_incidence', lambda s: s.quantile(0.75)),
        historical_weeks=('historical_weekly_incidence', 'size'),
        calibration_first_year=('year', 'min'),
        calibration_last_year=('year', 'max'),
    )
    if (thresholds['historical_weeks'] < 52).any():
        raise ValueError('One or more provinces have fewer than 52 historical calibration weeks')

    # Historical population: latest available year not after forecast year.
    forecast_year = pd.to_datetime(forecast['forecast_week_start']).dt.year.iloc[0]
    valid_pop = hist.loc[hist['year'] <= forecast_year].copy()
    valid_pop = valid_pop.sort_values(['province_key','year','week_start'])
    latest_pop = valid_pop.drop_duplicates('province_key', keep='last')[['province_key','year','population']].rename(
        columns={'year':'population_year', 'population':'population_denominator'}
    )
    if population is not None:
        external = population.copy()
        # Optional official population CSV: province_en,year,population
        necessary = {'province_en','year','population'}
        if necessary - set(external.columns):
            raise ValueError(f'Population CSV needs columns {sorted(necessary)}')
        external['province_key'] = external['province_en'].map(province_key)
        external['year'] = pd.to_numeric(external['year'], errors='raise').astype(int)
        external['population'] = pd.to_numeric(external['population'], errors='raise')
        if external.duplicated(['province_key','year']).any():
            raise ValueError('Duplicate province/year in official population CSV')
        if external['population'].isna().any() or (external['population'] <= 0).any():
            raise ValueError('Official population data contains invalid population')
        valid_external = external.loc[external['year'] <= forecast_year].sort_values(['province_key','year'])
        ext_latest = valid_external.drop_duplicates('province_key', keep='last')[['province_key','year','population']].rename(
            columns={'year':'official_population_year','population':'official_population'}
        )
        latest_pop = latest_pop.merge(ext_latest, on='province_key', how='left', validate='one_to_one')
        # Newer official numbers take precedence; older ones do not override the historical file.
        use_official = latest_pop['official_population_year'].notna() & (
            latest_pop['official_population_year'] >= latest_pop['population_year'])
        latest_pop.loc[use_official, 'population_denominator'] = latest_pop.loc[use_official, 'official_population']
        latest_pop.loc[use_official, 'population_year'] = latest_pop.loc[use_official, 'official_population_year']
        latest_pop = latest_pop.drop(columns=['official_population_year','official_population'])

    result = forecast.copy()
    result['province_key'] = result['province_en'].map(province_key)
    if result['province_key'].duplicated().any():
        raise ValueError('Province English names are not unique after normalization')
    result = result.merge(thresholds, on='province_key', how='left', validate='one_to_one')
    result = result.merge(latest_pop, on='province_key', how='left', validate='one_to_one')
    missing = result.loc[result[['low_cutoff_per_100k','high_cutoff_per_100k','population_denominator']].isna().any(axis=1), 'province_en'].tolist()
    if missing:
        raise ValueError(f'Unable to map population/thresholds for these provinces: {missing}. Check spelling against historical province names.')
    if (result['population_denominator'] <= 0).any() or (result['low_cutoff_per_100k'] > result['high_cutoff_per_100k']).any():
        raise ValueError('Invalid population or percentile thresholds')
    counts = pd.to_numeric(result['predicted_cases'], errors='raise')
    if counts.isna().any() or (counts < 0).any() or ((counts % 1) != 0).any():
        raise ValueError('Predicted cases must be complete nonnegative whole numbers')
    result['predicted_weekly_incidence_per_100k'] = counts / result['population_denominator'] * 100000
    days = ((pd.to_datetime(result['forecast_week_end']) -
             pd.to_datetime(result['forecast_week_start'])).dt.days + 1)
    if not days.between(1,7).all():
        raise ValueError('Invalid DDC target period length')
    result['forecast_reporting_days'] = days.to_numpy()
    # Published incidence is the actual period incidence. P50/P75 were fitted
    # on 7-day historical periods, therefore compare a 7-day-equivalent rate
    # rather than classifying short weeks as artificially low risk.
    result['risk_comparison_incidence_per_100k'] = (
        result['predicted_weekly_incidence_per_100k'] * 7.0 / days)
    inc = result['risk_comparison_incidence_per_100k']
    result['risk_level'] = np.select(
        [
            inc <= result['low_cutoff_per_100k'], 
            inc <= result['high_cutoff_per_100k']
        ],
        ['Low', 'Moderate'], 
        default='High'
    )
    result['risk_method'] = 'Province-specific 7-day-equivalent incidence P50/P75'
    result['short_week_method_validated'] = False
    result['risk_cutoffs_official'] = False
    result['population_is_proxy'] = result['population_year'].astype(int) < forecast_year
    result['population_year'] = result['population_year'].astype(int)
    result['calibration_end_year'] = calibration_end_year
    result = result.drop(columns=['province_key'])
    return result.sort_values('province_id').reset_index(drop=True)


def validate(risk, forecast, expected_provinces=77):
    errors=[]; warnings=[]
    required={'province_id','province_en','forecast_week_start','forecast_week_end',
              'predicted_cases','population_denominator','population_year',
              'predicted_weekly_incidence_per_100k','low_cutoff_per_100k','high_cutoff_per_100k',
              'risk_level','historical_weeks','calibration_end_year','risk_method',
              'risk_cutoffs_official','population_is_proxy'}
    missing=required-set(risk.columns)
    if missing:
        return {'passed':False,'errors':[f'Missing columns: {sorted(missing)}'],'warnings':[]}
    if len(risk)!=expected_provinces or risk['province_id'].nunique()!=expected_provinces:
        errors.append(f'Expected exactly {expected_provinces} distinct provinces')
    if risk.duplicated('province_id').any():errors.append('Duplicate province identifiers')
    if set(risk['province_id'].astype(str))!=set(forecast['province_id'].astype(str)):
        errors.append('Province IDs do not match Phase 5 forecast')
    cmp=['predicted_cases','forecast_week_start','forecast_week_end']
    joined=risk.set_index('province_id')[cmp].join(forecast.set_index('province_id')[cmp],rsuffix='_phase5',how='left')
    for col in cmp:
        if not joined[col].astype(str).eq(joined[col+'_phase5'].astype(str)).all():
            errors.append('Mismatch with Phase 5: '+col)
    nums=['predicted_cases','population_denominator','predicted_weekly_incidence_per_100k','low_cutoff_per_100k','high_cutoff_per_100k']
    numeric=risk[nums].apply(pd.to_numeric,errors='coerce')
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        errors.append('Nonfinite counts/populations/incidence/thresholds')
    else:
        if (numeric['population_denominator']<=0).any() or (numeric['predicted_cases']<0).any():
            errors.append('Invalid population or cases')
        expected_inc=numeric['predicted_cases']/numeric['population_denominator']*100000
        if not np.allclose(expected_inc.to_numpy(),numeric['predicted_weekly_incidence_per_100k'].to_numpy(),rtol=1e-10,atol=1e-10):
            errors.append('Weekly incidence does not match predicted cases / population * 100000')
        if (numeric['low_cutoff_per_100k']>numeric['high_cutoff_per_100k']).any():
            errors.append('P50 exceeds P75')
        days=(pd.to_datetime(risk['forecast_week_end'])-pd.to_datetime(risk['forecast_week_start'])).dt.days+1
        if not days.between(1,7).all():
            errors.append('Forecast period outside 1..7 days')
        adjusted_inc=expected_inc * 7.0 / days
        if 'risk_comparison_incidence_per_100k' not in risk or not np.allclose(
                adjusted_inc.to_numpy(), pd.to_numeric(risk['risk_comparison_incidence_per_100k'],errors='coerce').to_numpy()):
            errors.append('Risk comparison incidence is not normalized to 7-day equivalent')
        labels=np.select([adjusted_inc<=numeric['low_cutoff_per_100k'],adjusted_inc<=numeric['high_cutoff_per_100k']],['Low','Moderate'],default='High')
        if not (risk['risk_level'].values==labels).all():
            errors.append('Risk labels do not match study-defined P50/P75 thresholds')
    if risk['forecast_week_start'].nunique()!=1 or risk['forecast_week_end'].nunique()!=1:
        errors.append('Multiple forecast periods')
    if not risk['risk_level'].isin(['Low','Moderate','High']).all():
        errors.append('Unknown risk level')
    if not risk['risk_cutoffs_official'].astype(str).str.lower().eq('false').all():
        errors.append('Thresholds must not be misrepresented as official cutoffs')
    if risk['population_is_proxy'].astype(str).str.lower().eq('true').any():
        warnings.append('Population from a prior year was used as a proxy for the forecast year')
    if pd.to_numeric(risk['historical_weeks'],errors='coerce').lt(52).any():
        errors.append('Fewer than 52 historical calibration weeks for some provinces')
    if risk['calibration_end_year'].nunique()!=1:
        errors.append('Inconsistent calibration year')
    warnings.append('Risk categories are study-defined P50/P75 incidence bands, not official Thailand DDC cutoffs')
    return {'passed':not errors, 'errors':errors,'warnings':warnings,
            'forecast_week_start':str(risk['forecast_week_start'].iloc[0]) if len(risk) else None,
            'forecast_rows':len(risk),
            'risk_counts':risk['risk_level'].value_counts().reindex(['Low','Moderate','High'],fill_value=0).to_dict()}



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--forecast', default='data/processed/thailand_next_week_forecast.csv')
    parser.add_argument('--historical', default=None, help='Historical observed weekly cases CSV (2016–2025)')
    parser.add_argument('--population', default=None, help='Optional official province_en,year,population CSV')
    parser.add_argument('--calibration-end-year', type=int, default=2024)
    parser.add_argument('--output', default='data/processed/thailand_next_week_risk.csv')
    parser.add_argument('--thresholds-output', default='data/processed/thailand_risk_thresholds.csv')
    args = parser.parse_args()
    forecast = pd.read_csv(resolve_path(args.forecast), dtype={'province_id':str}, low_memory=False)
    historical_file = find_historical(args.historical)
    hist = pd.read_csv(historical_file, low_memory=False)
    official = pd.read_csv(resolve_path(args.population)) if args.population else None
    result = make_risk(forecast, hist, args.calibration_end_year, official)
    # Integrated risk validation, before writing the final published output.
    validation=validate(result,forecast,expected_provinces=77)
    report_file=resolve_path('data/reports/thailand_risk_validation.json')
    report_file.parent.mkdir(parents=True,exist_ok=True)
    report_file.write_text(json.dumps(validation,indent=2),encoding='utf-8')
    if not validation['passed']:
        raise ValueError('Dengue risk validation failed: '+'; '.join(validation['errors']))
    out = resolve_path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(out, index=False, encoding='utf-8-sig')
    threshold_cols = ['province_id','province_en','historical_weeks','calibration_first_year','calibration_last_year',
                      'low_cutoff_per_100k','high_cutoff_per_100k']
    threshold_out = resolve_path(args.thresholds_output)
    threshold_out.parent.mkdir(parents=True,exist_ok=True)
    result[threshold_cols].to_csv(threshold_out, index=False, encoding='utf-8-sig')
    print('PHASE 6: WEEKLY DENGUE RISK CLASSIFICATION SAVED')
    print('Forecast week:', result['forecast_week_start'].iloc[0], 'to', result['forecast_week_end'].iloc[0])
    print('Provinces:',len(result))
    print('Risk levels:\n' + result['risk_level'].value_counts().reindex(['Low','Moderate','High'], fill_value=0).to_string())
    print('Population proxy provinces:',int(result['population_is_proxy'].sum()), '/',len(result))
    print('Historical source:',historical_file)
    print('Saved:',out)
    print('Thresholds:',threshold_out)
    print('NOTE: Low/Moderate/High use STUDY-DEFINED P50/P75 thresholds, NOT official DDC risk categories.')


if __name__ == '__main__':
    main()
