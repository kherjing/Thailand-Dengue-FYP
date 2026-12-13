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
import os
from pathlib import Path
from datetime import date, timedelta, datetime

ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT/'.pipeline_staging'
MASTER=ROOT/'data/recent/thailand_ddc_weekly_master.csv'
REGIONAL=ROOT/'data/recent/thailand_ddc_regional_totals_master.csv'
SWITCH_YEAR, SWITCH_WEEK = 2026, 48
HISTORY_WEEKS = 14
LEGACY_ARCHIVE=ROOT/'data/processed/thailand_cases_estimated.csv'
NEEDED=[
 'data/recent/thailand_ddc_weekly_master.csv',
 'data/reference/thailand_provinces.csv',
 'data/thailand_dengue_nasa_features_FULL.csv',
 'artifacts_fyp/five_ml_model_training/selected_model.joblib',
 'artifacts_fyp/five_ml_model_training/selected_model_metadata.json',
]
COMMANDS=[
 'update_weather_for_ddc.py',
 'aggregate_weather_weekly.py',
 'merge_thailand_data.py',
 'estimate_missing_cases.py',
 'build_ml_features.py',
 'predict_next_week.py',
 'classify_dengue_risk.py',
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
 'data/reports/regional_reconciliation.csv',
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
    with REGIONAL.open(encoding='utf-8-sig', newline='') as f:
        regional_rows=list(csv.DictReader(f))
    totals={}
    for r in regional_rows:
        yr,wk,region=int(r['year']),int(r['week']),int(r['health_region'])
        key=(yr,wk,region)
        if (yr, wk) < (SWITCH_YEAR, SWITCH_WEEK):
            continue
        if key in totals or region not in range(1,14) or int(r['regional_total_cases'])<0:
            raise ValueError('Duplicate/invalid independently collected regional total: '+str(key))
        if r.get('total_source') not in {'ddc_kpi_tableau_csv', 'ddc_new_cases_kpi'}:
            raise ValueError('Regional total lacks DDC KPI provenance: '+str(key))
        if canonical_ddc_period(r)!=weeks.get((yr,wk)):
            raise ValueError('Regional total date mismatch: '+str(key))
        totals[key]=int(r['regional_total_cases'])
    expected={(y,w,r) for (y,w) in weeks for r in range(1,14)
              if (y,w)>=(SWITCH_YEAR,SWITCH_WEEK)}
    if set(totals)!=expected:
        missing=sorted(expected-set(totals))
        raise ValueError(f'Regional totals incomplete or extra; missing examples={missing[:20]}. Backfill reporting weeks.')
    sums={}
    for r in rows:
        key=(int(r['year']),int(r['week']),int(r['health_region']))
        sums[key]=sums.get(key,0)+int(r['dengue_cases'])
    conflicts = [(k, sums[k], totals[k]) for k in sorted(expected) if sums[k] > totals[k]]
    if conflicts:
        print('WARNING: TOP-5 > KPI for region-weeks:', conflicts)
        print('Original DDC counts will be retained; unlisted provinces use ASSUMED ZERO '
              'when Top-5 exceeds KPI. Signed differences stay in the audit.')
    print(f'DDC MASTER OK: {len(weeks)} consecutive weeks, {len(rows)} observed reports; latest ending {ordered[-1][1]}')
    print(f'REGIONAL TOTALS OK: {len(expected)} independently reported region-weeks since 2026 W48')
    print('LEGACY MODE: earlier weeks use only archived existing province estimates (not missing KPI totals)')
    return ordered[-1][1]

def evaluate_forecast_readiness(last_end, last_periods, published_manifest=None, force_rerun=False):
    """Return (ready, explanation) while keeping new-week and rollback safeguards.

    Short DDC periods use explicit seven-day-equivalent input features and
    target-duration-adjusted predictions. These are exploratory extrapolations,
    not an independently validated short-week model.
    """
    if published_manifest is not None:
        previous = published_manifest.get('input_week_end')
        if previous:
            prior = date.fromisoformat(str(previous))
            if last_end < prior:
                raise ValueError(f'Latest collected DDC week {last_end} is older than '
                                 f'already published input week {prior}; refusing rollback')
            if last_end == prior and not force_rerun:
                return False, (f'No new DDC reporting week since published input {prior}. '
                               'Existing forecast remains untouched; use --force-rerun to intentionally rebuild.')
    periods = list(last_periods)
    if len(periods) < HISTORY_WEEKS:
        raise ValueError(f'Need {HISTORY_WEEKS} reporting weeks; found {len(periods)}')
    recent = periods[-HISTORY_WEEKS:]
    if recent[-1][1] != last_end:
        raise ValueError('Latest reporting week dates do not match the master')
    partial = [(a.isoformat(), b.isoformat(), (b - a).days + 1)
               for a, b in recent if (b - a).days != 6]
    if partial:
        print('WARNING: Partial input weeks will use seven-day-equivalent dengue '
              'and rainfall features (duration adjustment); these are unvalidated '
              'extrapolations:', partial)
    forecast_start = last_end + timedelta(days=1)
    if forecast_start.year != last_end.year:
        target_week = 1
        target_year = forecast_start.year
    else:
        target_year = forecast_start.year
        first_sat = date(target_year, 1, 1) + timedelta(
            days=(5 - date(target_year, 1, 1).weekday()) % 7)
        target_week = 1 if forecast_start <= first_sat else (
            2 + (forecast_start - (first_sat + timedelta(days=1))).days // 7)
    actual_start, actual_end = expected_ddc_period(target_year, target_week)
    if actual_start != forecast_start:
        raise ValueError('Calculated target DDC period does not immediately follow source week')
    target_days = (actual_end - actual_start).days + 1
    if not 1 <= target_days <= 7:
        raise ValueError('Invalid target DDC reporting duration')
    return True, (f'Forecast ready: completed input {last_end}; target {actual_start} '
                  f'to {actual_end} ({target_days} day(s), '
                  'duration-adjusted exploratory prediction if shorter than seven days)')


def load_published_manifest():
    p = ROOT / 'data/processed/weekly_pipeline_manifest.json'
    if not p.is_file():
        return None
    payload = json.loads(p.read_text(encoding='utf-8-sig'))
    if not isinstance(payload, dict):
        raise ValueError('Existing weekly pipeline manifest must be a JSON object')
    return payload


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
    # Stage independent regional totals alongside the provincial master.
    staged_regional=STAGE/'data/recent/thailand_ddc_regional_totals_master.csv'
    with REGIONAL.open(encoding='utf-8-sig',newline='') as f:
        totals=list(csv.DictReader(f))
    for r in totals:
        begin,end=canonical_ddc_period(r)
        r['week_start']=begin.isoformat();r['week_end']=end.isoformat()
    # Include one extra raw report when the 15th most recent is the Dec-year-end
    # half of a complete cross-year pair, preserving 14 model input weeks.
    all_weeks = sorted({(int(r['year']),int(r['week'])) for r in normalized_master_rows()})
    recent_weeks = all_weeks[-HISTORY_WEEKS:]
    if len(all_weeks) > HISTORY_WEEKS:
        older = all_weeks[-HISTORY_WEEKS-1]
        original = normalized_master_rows()
        older_period = next((canonical_ddc_period(r) for r in original if (int(r['year']),int(r['week'])) == older), None)
        if older_period is not None and older_period[1].month == 12 and older_period[1].day == 31:
            recent_weeks = all_weeks[-HISTORY_WEEKS-1:]
            print('Including extra Dec31 partial reporting week for complete 7-day model history')
    selected = set(recent_weeks)
    totals = [r for r in totals if (int(r['year']),int(r['week'])) in selected]
    with staged_regional.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=totals[0].keys());writer.writeheader();writer.writerows(totals)
    staged_master = STAGE/'data/raw/thailand_ddc_weekly_master.csv'
    staged_master.parent.mkdir(parents=True, exist_ok=True)
    rows = [r for r in normalized_master_rows()
            if (int(r['year']),int(r['week'])) in selected]
    with staged_master.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    # Preserve old ML-estimated cases ONLY for earlier reporting periods.
    if any((y,w)<(SWITCH_YEAR,SWITCH_WEEK) for y,w in recent_weeks):
        if not LEGACY_ARCHIVE.is_file():
            raise FileNotFoundError('Historical saved ML case archive missing: '+str(LEGACY_ARCHIVE))
        copy_file(LEGACY_ARCHIVE,STAGE/'data/processed/legacy_case_archive.csv')
    # Reuse previous daily weather to reduce API calls and risk of rate limits.
    daily=ROOT/'data/raw/thailand_weather_daily.csv'
    if daily.is_file():copy_file(daily,STAGE/'data/raw/thailand_weather_daily.csv')

def execute(script, args=()):
    cmd=[sys.executable, '-u',str(STAGE/'scripts'/script),*args]
    print('\n###',script,flush=True)
    subprocess.run(cmd,cwd=STAGE,check=True)

def audit_statistics(audit):
    """Separate positive unallocated cases from negative source discrepancies."""
    import pandas as pd
    mandatory = {'regional_total_cases','assigned_total','unallocated_regional_cases',
                 'method','fully_reconciled'}
    if mandatory - set(audit.columns):
        raise ValueError('Regional audit missing columns: '+str(sorted(mandatory-set(audit.columns))))
    signed = pd.to_numeric(audit['unallocated_regional_cases'], errors='raise')
    if signed.isna().any() or (signed % 1 != 0).any():
        raise ValueError('Audit signed discrepancies must be whole numbers')
    assigned = pd.to_numeric(audit['assigned_total'], errors='raise')
    official = pd.to_numeric(audit['regional_total_cases'], errors='raise')
    if not (assigned + signed).eq(official).all():
        raise ValueError('Audit assigned + signed difference must equal KPI in every region')
    positive = int(signed.clip(lower=0).sum())
    negative = int(signed.clip(upper=0).sum())
    return {
        'positive_unallocated_cases': positive,
        'negative_kpi_discrepancy': negative,
        'net_signed_discrepancy': int(signed.sum()),
        'regions_with_positive_unallocated': int(signed.gt(0).sum()),
        'regions_with_negative_kpi_discrepancy': int(signed.lt(0).sum()),
        'all_regions_fully_reconciled': bool(signed.eq(0).all()),
    }


def validate_cross_files(expected_end):
    import pandas as pd
    merged=pd.read_csv(STAGE/'data/processed/thailand_merged_raw.csv')
    est=pd.read_csv(STAGE/'data/processed/thailand_cases_estimated.csv')
    forecast=pd.read_csv(STAGE/'data/processed/thailand_next_week_forecast.csv')
    risk=pd.read_csv(STAGE/'data/processed/thailand_next_week_risk.csv')
    reconciliation=pd.read_csv(STAGE/'data/reports/regional_reconciliation.csv')
    expected = reconciliation['assigned_total'] + reconciliation['unallocated_regional_cases']
    if not expected.eq(reconciliation['regional_total_cases']).all():
        raise ValueError('Regional accounting (assigned + unallocated) does not match official totals')
    # A negative unallocated value is a SIGNED KPI-vs-provinces discrepancy,
    # not a negative number of real cases. Explicitly mark conflicts.
    kpi_conflict = reconciliation['method'].isin([
        'kpi_conflict_bounded_midpoint', 'kpi_conflict_direct_only',
        'kpi_conflict_assumed_zero'])
    if not reconciliation.loc[kpi_conflict, 'unallocated_regional_cases'].lt(0).all():
        raise ValueError('KPI conflict method must have a negative signed discrepancy')
    zero_assumed = reconciliation['method'].eq('assumed_zero_top5_unallocated')
    if not reconciliation.loc[zero_assumed, 'unallocated_regional_cases'].gt(0).all():
        raise ValueError('Inconsistent positive residual for Top-5 assumed zeros')
    valid_conflict = reconciliation['method'].isin([
        'historical_weekly_share_rank_conflict',
        'bounded_midpoint_fallback_unallocated',
        'kpi_conflict_bounded_midpoint',
        'kpi_conflict_direct_only',
        'kpi_conflict_assumed_zero',
        'kpi_positive_gap_no_unlisted',
    ])
    if reconciliation.loc[~(zero_assumed | valid_conflict), 'unallocated_regional_cases'].ne(0).any():
        raise ValueError('Unexplained unallocated regional cases outside documented methods')
    stats = audit_statistics(reconciliation)
    print('REGIONAL ACCOUNTING: assigned + signed discrepancy = KPI;',
          'positive unallocated:', stats['positive_unallocated_cases'],
          'negative KPI discrepancy:', stats['negative_kpi_discrepancy'],
          'net signed difference:', stats['net_signed_discrepancy'])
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
    target_start = date.fromisoformat(start)
    target_year = target_start.year
    first_sat = date(target_year, 1, 1) + timedelta(days=(5-date(target_year,1,1).weekday())%7)
    target_week = 1 if target_start <= first_sat else 2 + (target_start-(first_sat+timedelta(days=1))).days//7
    official_start, official_end = expected_ddc_period(target_year, target_week)
    if official_start != target_start or not forecast['forecast_week_end'].eq(official_end.isoformat()).all():
        raise ValueError('Forecast target dates must match DDC reporting calendar, including short weeks')
    expected_days = (official_end-official_start).days+1
    if ('forecast_reporting_days' not in forecast or
        not pd.to_numeric(forecast['forecast_reporting_days'], errors='coerce').eq(expected_days).all()):
        raise ValueError('Forecast duration metadata disagrees with the DDC reporting calendar')
    if not risk['forecast_week_end'].eq(official_end.isoformat()).all():
        raise ValueError('Risk forecast end does not match the DDC reporting calendar')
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
    import pandas as pd
    report = pd.read_csv(STAGE/'data/reports/regional_reconciliation.csv')
    stats = audit_statistics(report)
    manifest={
        'forecast_week_start': start,
        'input_week_end': end.isoformat(),
        'province_count': 77,
        'method': 'LightGBM one-DDC-reporting-period-ahead',
        'forecast_reporting_days': (date.fromisoformat(
            str(pd.read_csv(STAGE/'data/processed/thailand_next_week_forecast.csv')['forecast_week_end'].iloc[0]))
            - date.fromisoformat(start)).days + 1,
        'partial_week_method': str(pd.read_csv(STAGE/'data/processed/thailand_next_week_forecast.csv')['partial_week_method'].iloc[0]),
        'partial_week_method_validation': 'not_independently_backtested',
        'case_preparation': 'DDC regional reconciliation; seasonal historical share; midpoint fallback; assumed zeros',
        **stats,
        # Retained as a legacy field. It is SIGNED, not the real count of
        # unallocated cases; readers should prefer positive_unallocated_cases.
        'unallocated_regional_cases': stats['net_signed_discrepancy'],
        'regional_accounting_status': ('fully_reconciled' if stats['all_regions_fully_reconciled']
                                       else 'validated_with_reported_source_discrepancies'),
        'published_outputs': sorted(OUTPUTS),
        'status': 'validated',
    }
    p=ROOT/'data/processed/weekly_pipeline_manifest.json'
    p.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('PUBLISHED validated outputs and manifest',p)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check-inputs',action='store_true',help='Check artifact paths and DDC dates without network or inference')
    ap.add_argument('--reuse-weather',action='store_true',help='Use existing daily weather, do not call Open-Meteo')
    ap.add_argument('--force-rerun', action='store_true', help='Intentionally regenerate existing published input week')
    args=ap.parse_args()
    for rel in NEEDED:
        if not (ROOT/rel).is_file():raise FileNotFoundError(f'Missing required pipeline input: {rel}')
    metadata=json.loads((ROOT/'artifacts_fyp/five_ml_model_training/selected_model_metadata.json').read_text(encoding='utf-8'))
    if metadata.get('selected_model') != 'LightGBM' or metadata.get('mode') != 'dengue_weather':
        raise ValueError('Please upload freshly trained LightGBM dengue_weather metadata and model before running forecast.')
    latest=validate_master()
    # Detect repeats and partial reporting periods BEFORE weather API requests,
    # staging, or any file publication. Cloudflare remains responsible for triggering.
    with MASTER.open(encoding='utf-8-sig',newline='') as f:
        report_rows=list(csv.DictReader(f))
    all_periods=sorted({canonical_ddc_period(row) for row in report_rows},key=lambda item:item[0])
    ready, reason = evaluate_forecast_readiness(latest, all_periods,
                                               load_published_manifest(), args.force_rerun)
    print(('READINESS PASS: ' if ready else 'FORECAST SKIPPED: ')+reason)
    if not ready:
        print('No existing processed forecast or dashboard output was overwritten.')
        return
    # Check the archive before reporting successful preflight.
    import pandas as pd
    raw=pd.read_csv(MASTER,encoding='utf-8-sig')
    last14=sorted(set(zip(raw.year.astype(int),raw.week.astype(int))))[-HISTORY_WEEKS:]
    legacy_keys={w for w in last14 if w<(SWITCH_YEAR,SWITCH_WEEK)}
    if legacy_keys:
        if not LEGACY_ARCHIVE.is_file():
            raise FileNotFoundError('Saved pre-Week-48 ML-imputed province-week records required: '+str(LEGACY_ARCHIVE)+'. Existing Top-5 alone cannot supply missing provinces.')
        old=pd.read_csv(LEGACY_ARCHIVE,encoding='utf-8-sig',dtype={'province_id':str},low_memory=False)
        needed={'year','week','province_id','cases_for_forecasting'}
        if needed-set(old):
            raise ValueError('Legacy archive missing columns: '+str(sorted(needed-set(old))))
        old['year']=pd.to_numeric(old['year'],errors='raise').astype(int)
        old['week']=pd.to_numeric(old['week'],errors='raise').astype(int)
        old=old.loc[[tuple(x) in legacy_keys for x in zip(old.year,old.week)]]
        if old.duplicated(['year','week','province_id']).any():
            raise ValueError('Legacy archive has duplicate province-week keys')
        coverage=old.groupby(['year','week']).province_id.nunique()
        if any(coverage.get(k,0)!=77 for k in legacy_keys):
            raise ValueError('Historical ML archive does not contain all 77 provinces for every required legacy week: '+str(sorted(k for k in legacy_keys if coverage.get(k,0)!=77)))
        if pd.to_numeric(old['cases_for_forecasting'],errors='coerce').isna().any():
            raise ValueError('Historical ML archive contains missing case estimates')
        print(f'LEGACY ARCHIVE OK: {len(legacy_keys)} complete weeks x 77 provinces')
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
