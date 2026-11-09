"""Merge observed DDC top-five cases with the full 77-province weekly weather panel.
No missing dengue case is ever interpreted as zero.
"""
import argparse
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

def merge_data(ddc,weather,reference):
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

    if not (normal_week | partial_week1).all():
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
    panel['case_status']=panel.dengue_cases.notna().map({True:'observed',False:'unobserved_top5'})
    weather_cols=['province_id','week_start','week_end']+[c for c in w.columns if c not in ['province_id','week_start','week_end','province_en','province_th','health_region','year','week']]
    panel=panel.merge(w[weather_cols].rename(columns={'week_end':'weather_week_end'}),on=['province_id','week_start'],how='left',validate='one_to_one')
    if (panel.weather_week_end.notna() & (panel.weather_week_end!=panel.week_end)).any():raise ValueError('Weather week_end mismatch')
    panel=panel.drop(columns='weather_week_end')
    panel['complete_weather_week']=panel.complete_weather_week.fillna(False).astype(bool)
    panel['week_start']=panel.week_start.dt.strftime('%Y-%m-%d');panel['week_end']=panel.week_end.dt.strftime('%Y-%m-%d')
    return panel.sort_values(['week_start','health_region','province_id']).reset_index(drop=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--ddc',default='data/raw/thailand_ddc_weekly_master.csv')
    ap.add_argument('--weather',default='data/interim/thailand_weather_weekly.csv')
    ap.add_argument('--reference',default='data/reference/thailand_provinces.csv')
    ap.add_argument('--output',default='data/processed/thailand_merged_raw.csv')
    a=ap.parse_args()
    d=pd.read_csv(resolve(a.ddc),encoding='utf-8-sig')
    w=pd.read_csv(resolve(a.weather),encoding='utf-8-sig',dtype={'province_id':str})
    ref=pd.read_csv(resolve(a.reference),encoding='utf-8-sig',dtype={'province_id':str})
    result=merge_data(d,w,ref)
    output=resolve(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix('.csv.tmp');result.to_csv(tmp,index=False,encoding='utf-8-sig');tmp.replace(output)
    print(f'MERGE OK: {len(result)} rows across {result.week_start.nunique()} reporting weeks')
    print(result.case_status.value_counts().to_string())
    print(f'Complete weather rows: {result.complete_weather_week.sum()}/{len(result)}')
if __name__=='__main__':main()
