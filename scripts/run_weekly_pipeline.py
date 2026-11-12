"""One-week dengue forecast pipeline using staged writes and fail-closed publishing.

Usage from repository root:
 python scripts/run_weekly_pipeline.py --check-inputs
 python scripts/run_weekly_pipeline.py

Each script uses ROOT=parent(scripts), so we copy code and inputs into an
ignored isolated directory and run everything there. On any error, original
published CSV files are untouched. GitHub Actions commits all outputs together.
"""
from __future__ import annotations
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from datetime import date, timedelta, datetime

ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT/'.pipeline_staging'
MASTER=ROOT/'data/recent/thailand_ddc_weekly_master.csv'
NEEDED=[
 'data/recent/thailand_ddc_weekly_master.csv',
 'data/reference/thailand_provinces.csv',
 'data/thailand_dengue_nasa_features_FULL.csv',
 'models/imputation/selected_model.joblib',
 'artifacts_fyp/five_ml_model_training/selected_model.joblib',
 'artifacts_fyp/five_ml_model_training/selected_model_metadata.json',
]
COMMANDS=[
 'update_weather_for_ddc.py',
 'aggregate_weather_weekly.py',
 'merge_thailand_data.py',
 'validate_thailand_data.py',
 'estimate_missing_cases.py',
 'build_ml_features.py',
 'validate_ml_features.py',
 'predict_next_week.py',
 'validate_forecast.py',
 'classify_dengue_risk.py',
 'validate_dengue_risk.py',
]
OUTPUTS={
 'data/raw/thailand_weather_daily.csv',
 'data/interim/thailand_weather_weekly.csv',
 'data/processed/thailand_merged_raw.csv',
 'data/processed/thailand_cases_estimated.csv',
 'data/processed/thailand_ml_features.csv',
 'data/processed/thailand_next_week_forecast.csv',
 'data/processed/thailand_next_week_risk.csv',
 'data/processed/thailand_risk_thresholds.csv',
 'data/reports/validation_summary.json',
 'data/reports/health_region_week_coverage.csv',
 'data/reports/missing_province_weeks.csv',
 'data/reports/ml_feature_validation.json',
 'data/reports/thailand_forecast_validation.json',
 'data/reports/thailand_risk_validation.json',
}

def expected_ddc_period(year, week):
    """DDC reporting calendar: partial Week 1, then Sunday–Saturday weeks."""
    jan1 = date(year, 1, 1)
    first_saturday = jan1 + timedelta(days=(5 - jan1.weekday()) % 7)
    if week == 1:
        return jan1, first_saturday
    begin = first_saturday + timedelta(days=1 + (week - 2) * 7)
    if begin.year != year:
        raise ValueError(f'Invalid week number {year} W{week}')
    return begin, min(begin + timedelta(days=6), date(year, 12, 31))


def parse_ddc_date(value, expected):
    """Normalize DDC CSV dates against the official reporting year/week.

    DDC master rows can contain DD/MM/YYYY, MM/DD/YYYY, ISO, or
    previously date-swapped ISO strings. The independent year/week columns
    determine the period; inconsistent supplied dates are warned about.
    The original CSV is never modified in place by the forecast runner.
    """
    raw = str(value).strip()
    formats = ('%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y',
               '%d-%m-%Y', '%m-%d-%Y', '%Y/%m/%d')
    candidates = set()
    for fmt in formats:
        try:
            parsed = datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
        candidates.add(parsed)
        if fmt == '%Y-%m-%d':
            try:
                candidates.add(date(parsed.year, parsed.day, parsed.month))
            except ValueError:
                pass
    if not candidates:
        raise ValueError(f'Unparseable DDC date {raw!r}; expected {expected.isoformat()}')
    if not any(c.year == expected.year for c in candidates):
        raise ValueError(f'DDC date year disagrees with reporting year: {raw!r}')
    # Never trust ambiguous text over the DDC year/week schedule.
    # Non-matching values are logged for investigation but normalized.
    if expected not in candidates:
        _warn_ddc_date(raw, expected, sorted(d.isoformat() for d in candidates))
    return expected


_DDC_DATE_WARNINGS = set()


def _warn_ddc_date(raw, expected, interpretations):
    """Print at most one warning per distinct bad input/date combination."""
    token = (raw, expected.isoformat())
    if token in _DDC_DATE_WARNINGS:
        return
    _DDC_DATE_WARNINGS.add(token)
    print('WARNING DDC_DATE_NORMALIZED:', repr(raw), '->',
          expected.isoformat(), '(year/week authoritative;',
          'parsed candidates:', interpretations, ')', flush=True)


def canonical_ddc_period(row):
    year, week = int(row['year']), int(row['week'])
    if not 1 <= week <= 53:
        raise ValueError(f'Invalid DDC week number {year} W{week}')
    exp_start, exp_end = expected_ddc_period(year, week)
    return (parse_ddc_date(row['week_start'], exp_start),
            parse_ddc_date(row['week_end'], exp_end))


def normalized_master_rows():
    """Validate the master, then output ISO dates for all downstream scripts."""
    with MASTER.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        begin, end = canonical_ddc_period(row)
        row['week_start'] = begin.isoformat()
        row['week_end'] = end.isoformat()
    return rows


def validate_master():
    if not MASTER.exists(): raise FileNotFoundError(f'DDC master missing: {MASTER}')
    with MASTER.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    if not rows: raise ValueError('DDC master is empty')
    groups={}; seen=set(); weeks={}
    for row in rows:
        y=int(row['year']); w=int(row['week']); region=int(row['health_region'])
        begin,end=canonical_ddc_period(row)
        if y != begin.year or not 1<=region<=13 or not 1<=w<=53 or int(row['dengue_cases'])<0:
            raise ValueError(f'Invalid DDC row {row}')
        jan1=date(y,1,1); first_saturday=jan1+timedelta(days=(5-jan1.weekday())%7)
        if (begin, end) != expected_ddc_period(y, w):
            raise ValueError(f'Invalid DDC week {y} W{w}: {begin} to {end}')
        key=(y,w,region,row['province_th'].strip())
        if key in seen:raise ValueError(f'Duplicate DDC province-week: {key}')
        seen.add(key)
        groups.setdefault((y,w,region),0)
        groups[(y,w,region)]+=1
        dates=(begin,end)
        if (y,w) in weeks and weeks[y,w]!=dates:raise ValueError(f'Conflicting dates for {y} W{w}')
        weeks[y,w]=dates
    # Each weekly Top-5 extract must contain all health regions.
    for (y,w),(_,end) in weeks.items():
        if any(not 1<=groups.get((y,w,r),0)<=5 for r in range(1,14)):
            raise ValueError(f'Incomplete 13 health-region coverage for {y} W{w}')
    ordered=sorted(weeks.values(), key=lambda x:x[0])
    if len(ordered)<14:raise ValueError('At least 14 consecutive DDC weeks required for 12 lag history')
    if any(ordered[i][1]+timedelta(days=1)!=ordered[i+1][0] for i in range(len(ordered)-1)):
        raise ValueError('Gap between DDC reporting weeks; fix historical master first')
    print(f'DDC MASTER OK: {len(weeks)} consecutive weeks, {len(rows)} observed reports; latest ending {ordered[-1][1]}')
    return ordered[-1][1]

def copy_file(src, dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dest)

def prepare():
    if STAGE.exists():shutil.rmtree(STAGE)
    (STAGE/'scripts').mkdir(parents=True)
    for src in (ROOT/'scripts').glob('*.py'):
        copy_file(src,STAGE/'scripts'/src.name)
    for item in NEEDED:
        copy_file(ROOT/item,STAGE/item)
    # Downstream merge scripts expect sortable ISO dates; do not mutate source master.
    staged_master = STAGE/'data/raw/thailand_ddc_weekly_master.csv'
    staged_master.parent.mkdir(parents=True, exist_ok=True)
    rows = normalized_master_rows()
    with staged_master.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    # Reuse previous daily weather to reduce API calls and risk of rate limits.
    daily=ROOT/'data/raw/thailand_weather_daily.csv'
    if daily.is_file():copy_file(daily,STAGE/'data/raw/thailand_weather_daily.csv')

def execute(script, args=()):
    cmd=[sys.executable, '-u',str(STAGE/'scripts'/script),*args]
    print('\n###',script,flush=True)
    subprocess.run(cmd,cwd=STAGE,check=True)

def validate_cross_files(expected_end):
    import pandas as pd
    merged=pd.read_csv(STAGE/'data/processed/thailand_merged_raw.csv')
    est=pd.read_csv(STAGE/'data/processed/thailand_cases_estimated.csv')
    forecast=pd.read_csv(STAGE/'data/processed/thailand_next_week_forecast.csv')
    risk=pd.read_csv(STAGE/'data/processed/thailand_next_week_risk.csv')
    week=str(expected_end)
    if len(forecast)!=77 or len(risk)!=77 or len(set(forecast.province_id))!=77:
        raise ValueError('Forecast or risk does not contain 77 unique provinces')
    if merged['week_end'].max()!=week or est['week_end'].max()!=week:
        raise ValueError('Processed data not based on latest published DDC reporting week')
    start=(expected_end+timedelta(days=1)).isoformat()
    if forecast.forecast_week_start.nunique()!=1 or forecast.forecast_week_start.iloc[0]!=start:
        raise ValueError(f'Forecast date misaligned: expected {start}')
    if risk.forecast_week_start.nunique()!=1 or risk.forecast_week_start.iloc[0]!=start:
        raise ValueError('Risk forecast date not aligned')
    for fname in ('ml_feature_validation.json','thailand_forecast_validation.json','thailand_risk_validation.json'):
        report=json.loads((STAGE/'data/reports'/fname).read_text())
        if not report.get('passed'):raise ValueError(f'Validation did not pass: {fname}')
    print('END-TO-END VALIDATION PASSED:',start,'77 provinces')
    return start

def publish(start, end):
    # Publication happens only after all stages pass. In GitHub Actions, git
    # commits the updated files in a single transaction visible to readers.
    for item in sorted(OUTPUTS):
        src=STAGE/item
        if not src.is_file():raise FileNotFoundError(f'Expected output not generated: {item}')
    for item in sorted(OUTPUTS):
        copy_file(STAGE/item,ROOT/item)
    manifest={
        'forecast_week_start':start,
        'input_week_end':end.isoformat(),
        'province_count':77,
        'method':'LightGBM direct one-week-ahead',
        'published_outputs':sorted(OUTPUTS),
        'status':'validated',
    }
    p=ROOT/'data/processed/weekly_pipeline_manifest.json'
    p.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('PUBLISHED validated outputs and manifest',p)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check-inputs',action='store_true',help='Check artifact paths and DDC dates without network or inference')
    ap.add_argument('--reuse-weather',action='store_true',help='Use existing daily weather, do not call Open-Meteo')
    args=ap.parse_args()
    for rel in NEEDED:
        if not (ROOT/rel).is_file():raise FileNotFoundError(f'Missing required pipeline input: {rel}')
    metadata=json.loads((ROOT/'artifacts_fyp/five_ml_model_training/selected_model_metadata.json').read_text(encoding='utf-8'))
    if metadata.get('selected_model') != 'LightGBM' or metadata.get('mode') != 'dengue_weather':
        raise ValueError('Please upload freshly trained LightGBM dengue_weather metadata and model before running forecast.')
    latest=validate_master()
    if args.check_inputs:
        print('PREFLIGHT PASS: required inputs present and DDC master valid')
        return
    prepare()
    try:
        for script in COMMANDS:
            if args.reuse_weather and script=='update_weather_for_ddc.py':
                if not (STAGE/'data/raw/thailand_weather_daily.csv').exists():
                    raise FileNotFoundError('No cached weather found for --reuse-weather')
                continue
            execute(script,('estimate',) if script=='estimate_missing_cases.py' else ())
        start=validate_cross_files(latest)
        publish(start,latest)
    finally:
        if STAGE.exists():shutil.rmtree(STAGE)

if __name__=='__main__':
    main()
