from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def file_path(s):
    p=Path(s)
    return p if p.is_absolute() else ROOT/p
def save_csv(df,s):
    p=file_path(s);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp')
    df.to_csv(temp,index=False,encoding='utf-8-sig');temp.replace(p)
    print(f'Saved {len(df)} rows -> {p}')
def provinces():
    p=pd.read_csv(file_path('data/reference/thailand_provinces.csv'),encoding='utf-8-sig',dtype={'province_id':str})
    if len(p)!=77 or p.province_id.duplicated().any() or p.province_th.duplicated().any() or set(p.health_region)!=set(range(1,14)):
        raise ValueError('77-province reference is not valid')
    if p[['latitude','longitude']].isna().any().any():raise ValueError('Missing coordinates')
    return p
