"""Validate study-defined province weekly dengue risk output."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(v):
    p=Path(v)
    return p if p.is_absolute() else ROOT / p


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
        labels=np.select([expected_inc<=numeric['low_cutoff_per_100k'],expected_inc<=numeric['high_cutoff_per_100k']],['Low','Moderate'],default='High')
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
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='data/processed/thailand_next_week_risk.csv')
    p.add_argument('--forecast',default='data/processed/thailand_next_week_forecast.csv')
    p.add_argument('--report',default='data/reports/thailand_risk_validation.json')
    p.add_argument('--expected-provinces',type=int,default=77)
    args=p.parse_args()
    risk=pd.read_csv(resolve_path(args.input),dtype={'province_id':str})
    forecast=pd.read_csv(resolve_path(args.forecast),dtype={'province_id':str})
    report=validate(risk,forecast,args.expected_provinces)
    out=resolve_path(args.report); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    print('Report:',out)
    if not report['passed']:
        raise SystemExit(1)

if __name__=='__main__':
    main()
