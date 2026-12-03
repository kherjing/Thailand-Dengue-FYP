"""Merge observed DDC top-five cases with the full 77-province weekly weather panel.
Missing dengue cases remain unknown until the explicit reconciliation stage.
"""
import argparse
import json
import unicodedata
import pandas as pd
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def resolve(p):
    p=Path(p)
    return p if p.is_absolute() else ROOT/p

def norm(x):
    s=unicodedata.normalize('NFC',str(x)).strip()
    return s.replace('จังหวัด','').replace('จ.','').replace(' ','').replace('\u200b','')
ALIASES={'กรุงเทพฯ':'กรุงเทพมหานคร','กทม':'กรุงเทพมหานคร','อยุธยา':'พระนครศรีอยุธยา'}

def merge_data(ddc,weather,reference,regional_totals=None):
    needed={'year','week','week_start','week_end','health_region','province_th','dengue_cases'}
    missing=needed-set(ddc.columns)
    if missing:raise ValueError(f'DDC missing columns: {sorted(missing)}')
    needed_weather={'province_id','week_start','week_end','complete_weather_week','temp_mean','rh_mean','rainfall_total'}
    if needed_weather-set(weather.columns):raise ValueError(f'Weather missing columns: {sorted(needed_weather-set(weather.columns))}')
    if len(reference)!=77 or reference.province_id.duplicated().any() or reference.province_th.duplicated().any():raise ValueError('Invalid province reference')
    d=ddc.copy(); w=weather.copy(); r=reference.copy()
    for c in ['week_start','week_end']:
        d[c]=pd.to_datetime(d[c],errors='raise');w[c]=pd.to_datetime(w[c],errors='raise')
    d['health_region']=pd.to_numeric(d.health_region,errors='raise').astype(int)
    d['year']=pd.to_numeric(d.year,errors='raise').astype(int)
    d['week']=pd.to_numeric(d.week,errors='raise').astype(int)
    d['dengue_cases']=pd.to_numeric(d.dengue_cases,errors='raise')
    if d.empty: raise ValueError('DDC master has no data')
    if d.dengue_cases.isna().any() or (d.dengue_cases<0).any() or (d.dengue_cases%1!=0).any():raise ValueError('Invalid observed dengue counts')
    
    # Normal reporting weeks: Sunday to Saturday
    normal_week = (
        (d["week_start"].dt.dayofweek == 6)
        & (d["week_end"].dt.dayofweek == 5)
        & ((d["week_end"] - d["week_start"]).dt.days == 6)
    )

    # Week 1: January 1 to the first Saturday of the year
    first_day = pd.to_datetime(d["year"].astype(str) + "-01-01")

    first_saturday = first_day + pd.to_timedelta(
        (5 - first_day.dt.dayofweek) % 7,
        unit="D"
    )

    partial_week1 = (
        (d["week"] == 1)
        & (d["week_start"] == first_day)
        & (d["week_end"] == first_saturday)
    )

    # The final DDC week may end on December 31 before Saturday.
    year_end = pd.to_datetime(d["year"].astype(str) + "-12-31")
    partial_year_end = (
        (d["week_start"].dt.dayofweek == 6)
        & d["week_end"].eq(year_end)
        & ((d["week_end"] - d["week_start"]).dt.days.between(0, 5))
        & d["week_start"].gt(first_saturday)
    )
    if not (normal_week | partial_week1 | partial_year_end).all():
        raise ValueError("Invalid DDC reporting week dates")

    r['_key']=r.province_th.map(norm)
    d['_key']=d.province_th.map(norm).replace(ALIASES)
    if r._key.duplicated().any():raise ValueError('Reference has duplicate normalized Thai names')
    mapped=d.merge(r[['province_id','province_en','health_region','_key']],on='_key',how='left',suffixes=('_ddc','_reference'),validate='many_to_one')
    if mapped.province_id.isna().any():raise ValueError('Unmapped DDC provinces: '+str(mapped.loc[mapped.province_id.isna(),'province_th'].drop_duplicates().tolist()))
    mismatched=mapped[mapped.health_region_ddc!=mapped.health_region_reference]
    if not mismatched.empty:raise ValueError('Health region mismatch: '+str(mismatched[['province_th','health_region_ddc','health_region_reference']].to_dict('records')))
    if mapped.duplicated(['week_start','province_id']).any():raise ValueError('Duplicate province-week in DDC master')
    weeks=d[['week_start','week_end','year','week']].drop_duplicates()
    if weeks.duplicated(['week_start']).any() or weeks.duplicated(['year','week']).any():raise ValueError('Inconsistent DDC epidemiological week labels')
    if w.duplicated(['province_id','week_start']).any():raise ValueError('Duplicate province-week in weather')
    # Do not infer or overwrite the DDC epi-week number from ISO weeks.
    panel=weeks.assign(_join=1).merge(r.drop(columns='_key').assign(_join=1),on='_join').drop(columns='_join')
    obs=mapped[['province_id','week_start','dengue_cases'] + (['source_status'] if 'source_status' in mapped else [])]
    panel=panel.merge(obs,on=['province_id','week_start'],how='left',validate='one_to_one')
    if regional_totals is not None:
        totals=regional_totals.copy()
        required={'week_start','health_region','regional_total_cases'}
        if required-set(totals.columns):
            raise ValueError(f'Regional totals missing columns: {sorted(required-set(totals.columns))}')
        totals['week_start']=pd.to_datetime(totals['week_start'],errors='raise')
        totals['health_region']=pd.to_numeric(totals['health_region'],errors='raise').astype(int)
        totals['regional_total_cases']=pd.to_numeric(totals['regional_total_cases'],errors='raise')
        if totals.duplicated(['week_start','health_region']).any():
            raise ValueError('Duplicate regional totals')
        if totals['regional_total_cases'].isna().any() or (totals['regional_total_cases']<0).any() or (totals['regional_total_cases']%1!=0).any():
            raise ValueError('Invalid regional totals')
        panel=panel.merge(totals[['week_start','health_region','regional_total_cases']],
                          on=['week_start','health_region'],how='left',validate='many_to_one')
        # Legacy weeks before first KPI capture intentionally lack regional totals.
        # They MUST have separately archived 77-province estimates at Phase 3.
        switch = pd.Timestamp('2026-11-22')  # DDC 2026 Week 48 begins here
        missing_current = panel['week_start'].ge(switch) & panel['regional_total_cases'].isna()
        if missing_current.any():
            raise ValueError('Regional KPI totals missing for Week 48 onward; collector/backfill required.')
    panel['case_status']=panel.dengue_cases.notna().map({True:'observed',False:'unobserved_top5'})
    weather_cols=['province_id','week_start','week_end']+[c for c in w.columns if c not in ['province_id','week_start','week_end','province_en','province_th','health_region','year','week']]
    panel=panel.merge(w[weather_cols].rename(columns={'week_end':'weather_week_end'}),on=['province_id','week_start'],how='left',validate='one_to_one')
    if (panel.weather_week_end.notna() & (panel.weather_week_end!=panel.week_end)).any():raise ValueError('Weather week_end mismatch')
    panel=panel.drop(columns='weather_week_end')
    panel['complete_weather_week']=panel.complete_weather_week.fillna(False).astype(bool)
    panel['week_start']=panel.week_start.dt.strftime('%Y-%m-%d');panel['week_end']=panel.week_end.dt.strftime('%Y-%m-%d')
    return panel.sort_values(['week_start','health_region','province_id']).reset_index(drop=True)

def report(df, ref):
    errors = []
    warnings = []

    p = df.copy()

    p["week_start"] = pd.to_datetime(p["week_start"])
    p["week_end"] = pd.to_datetime(p["week_end"])
    p["year"] = pd.to_numeric(p["year"]).astype(int)
    p["week"] = pd.to_numeric(p["week"]).astype(int)

    # 1. Check duplicate province-week records
    if p.duplicated(["week_start", "province_id"]).any():
        errors.append("Duplicate province-weeks")

    # 2. Validate reporting week boundaries
    normal_week = (
        (p["week_start"].dt.dayofweek == 6)
        & (p["week_end"].dt.dayofweek == 5)
        & ((p["week_end"] - p["week_start"]).dt.days == 6)
    )

    january_first = pd.to_datetime(
        p["year"].astype(str) + "-01-01"
    )

    first_saturday = january_first + pd.to_timedelta(
        (5 - january_first.dt.dayofweek) % 7,
        unit="D"
    )

    partial_week1 = (
        (p["week"] == 1)
        & (p["week_start"] == january_first)
        & (p["week_end"] == first_saturday)
    )

    if not (normal_week | partial_week1).all():
        errors.append("Invalid week boundaries")

    # 3. Check province reference
    if (~p["province_id"].isin(ref["province_id"])).any():
        errors.append("Unknown provinces")

    # 4. Check case status
    observed = p["case_status"] == "observed"

    if (observed != p["dengue_cases"].notna()).any():
        errors.append("Incorrect case-status flag")

    # 5. Validate observed dengue counts
    cases = p["dengue_cases"].dropna()

    if ((cases < 0) | (cases % 1 != 0)).any():
        errors.append("Negative or noninteger dengue counts")

    # 6. Check health region coverage
    coverage = p.groupby(
        ["year", "week", "week_start", "week_end", "health_region"],
        as_index=False
    ).agg(
        provinces_total=("province_id", "nunique"),
        observed=("dengue_cases", "count"),
        weather_complete=("complete_weather_week", "sum")
    )

    expected = (
        ref.groupby("health_region")
        .size()
        .rename("expected_provinces")
        .reset_index()
    )

    coverage = coverage.merge(
        expected,
        on="health_region",
        validate="many_to_one"
    )

    coverage["unobserved"] = (
        coverage["provinces_total"] - coverage["observed"]
    )

    if (
        coverage["provinces_total"] != coverage["expected_provinces"]
    ).any():
        errors.append("Incorrect province coverage in region-week")

    if (coverage.groupby("week_start").size() != 13).any():
        errors.append("Missing health region in reporting week")

    if (coverage["observed"] > coverage["provinces_total"]).any():
        errors.append("Observed count exceeds province count")

    # 7. Independently reported regional totals and Top-5 residuals.
    if 'regional_total_cases' not in p.columns:
        errors.append('Regional DDC totals missing from merged panel')
    else:
        regional=p.groupby(['year','week','health_region']).agg(
            region_total=('regional_total_cases','first'),
            region_total_count=('regional_total_cases','nunique'),
            observed_cases=('dengue_cases','sum'),
            observed_provinces=('dengue_cases','count')).reset_index()
        current = regional['year'].gt(2026) | (regional['year'].eq(2026) & regional['week'].ge(48))
        if regional.loc[current,'region_total'].isna().any() or regional.loc[current,'region_total_count'].ne(1).any():
            errors.append('Missing or inconsistent regional weekly total from Week 48 onward')
        # A negative KPI residual is a source-data conflict, not a negative case.
        # The downstream estimator keeps DDC observations and assumes zero for
        # unlisted provinces in that region-week, recording a signed audit gap.
        # Do not block an otherwise valid merge on a KPI/Top-5 disagreement.
        conflict = current & regional['observed_cases'].gt(regional['region_total'])
        if conflict.any():
            examples = regional.loc[conflict, ['year', 'week', 'health_region',
                                               'observed_cases', 'region_total']].to_dict('records')
            warnings.append(
                f'{int(conflict.sum())} region-week KPI conflicts (Top-5 sum > official total); '
                f'original counts preserved, missing provinces handled downstream. Details: {examples}'
            )
            print('WARNING: TOP-5 > KPI in merged data:', examples)
        coverage=coverage.merge(regional[['year','week','health_region','region_total','observed_cases']].rename(
            columns={'region_total':'regional_total_cases','observed_cases':'top5_sum'}),
            on=['year','week','health_region'],how='left',validate='one_to_one')
        coverage['remaining_cases']=coverage['regional_total_cases']-coverage['top5_sum']
        coverage['kpi_conflict']=coverage['remaining_cases'].lt(0).fillna(False)
        coverage['signed_kpi_minus_top5']=coverage['remaining_cases']

    # 8. Check weather completeness
    weather_complete = (
        p["complete_weather_week"]
        .fillna(False)
        .astype(bool)
    )

    if (~weather_complete).any():
        warnings.append(
            "Some weather weeks incomplete: "
            "do not use partial weather in inference"
        )

    # 8. Report missing dengue cases
    if (coverage["unobserved"] > 0).any():
        warnings.append(
            "Unlisted DDC provinces are unknown, not zero"
        )

    missing = p.loc[
        p["case_status"] == "unobserved_top5",
        [
            "year",
            "week",
            "week_start",
            "health_region",
            "province_id",
            "province_en",
            "province_th"
        ]
    ].copy()

    # 9. Validation summary
    summary = {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "weeks": int(p["week_start"].nunique()),
        "province_week_rows": int(len(p)),
        "observed_case_rows": int(p["dengue_cases"].notna().sum()),
        "unobserved_case_rows": int(p["dengue_cases"].isna().sum()),
        "complete_weather_rows": int(weather_complete.sum()),
        "incomplete_weather_rows": int((~weather_complete).sum())
    }

    return summary, coverage, missing



def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--ddc',default='data/raw/thailand_ddc_weekly_master.csv')
    ap.add_argument('--regional-totals',default='data/recent/thailand_ddc_regional_totals_master.csv')
    ap.add_argument('--weather',default='data/interim/thailand_weather_weekly.csv')
    ap.add_argument('--reference',default='data/reference/thailand_provinces.csv')
    ap.add_argument('--output',default='data/processed/thailand_merged_raw.csv')
    a=ap.parse_args()
    d=pd.read_csv(resolve(a.ddc),encoding='utf-8-sig')
    w=pd.read_csv(resolve(a.weather),encoding='utf-8-sig',dtype={'province_id':str})
    ref=pd.read_csv(resolve(a.reference),encoding='utf-8-sig',dtype={'province_id':str})
    regional=pd.read_csv(resolve(a.regional_totals),encoding="utf-8-sig")
    result=merge_data(d,w,ref,regional)
    # Integrated data validation: publish the same audit outputs only for a valid merge.
    summary, coverage, missing = report(result, ref)
    report_dir = resolve('data/reports')
    report_dir.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(report_dir/'health_region_week_coverage.csv',index=False,encoding='utf-8-sig')
    missing.to_csv(report_dir/'missing_province_weeks.csv',index=False,encoding='utf-8-sig')
    (report_dir/'validation_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if not summary['passed']:
        raise ValueError('Merged data validation failed: '+ '; '.join(summary['errors']))
    print('MERGED DATA VALIDATION PASS:',len(result),'province-weeks')
    output=resolve(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix('.csv.tmp');result.to_csv(tmp,index=False,encoding='utf-8-sig');tmp.replace(output)
    print(f'MERGE OK: {len(result)} rows across {result.week_start.nunique()} reporting weeks')
    print(result.case_status.value_counts().to_string())
    print(f'Complete weather rows: {result.complete_weather_week.sum()}/{len(result)}')
if __name__=='__main__':main()
