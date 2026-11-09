"""Resumable daily ERA5 downloader. Preserves data on HTTP 429 and retries missing dates only."""
import argparse
import time
from datetime import date, timedelta
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from common import provinces, file_path, save_csv

VARIABLES = ['temperature_2m_mean','temperature_2m_min','temperature_2m_max',
             'relative_humidity_2m_mean','relative_humidity_2m_min','relative_humidity_2m_max',
             'precipitation_sum']
SOURCE = 'https://archive-api.open-meteo.com/v1/archive'

class ApiRateLimited(RuntimeError):
    pass

def collect(start, end, output, limit=77, sleep=3.0, overwrite_existing=False):
    if sleep < 0: raise ValueError('sleep must be nonnegative')
    reference = provinces().head(limit)
    target = file_path(output)
    old = pd.read_csv(target, encoding='utf-8-sig', dtype={'province_id':str}) if target.exists() else pd.DataFrame()
    if not old.empty:
        if not {'province_id','date',*VARIABLES}.issubset(old.columns):
            raise ValueError('Existing weather CSV does not have expected columns')
        old = old.drop_duplicates(['province_id','date'],keep='last')
    expected = pd.date_range(start,end,freq='D').strftime('%Y-%m-%d').tolist()
    if not expected: raise ValueError('Empty requested date range')
    session=requests.Session()
    # Avoid repeated automatic 429 retries that worsen rate limits.
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=2, backoff_factor=2, status_forcelist=[500,502,503,504], respect_retry_after_header=True)))
    all_data = old.copy()
    failures=[]; fetched_count=0; skipped=0
    for i,p in enumerate(reference.itertuples(index=False),1):
        current=all_data[all_data.province_id==p.province_id] if not all_data.empty else pd.DataFrame()
        if current.empty:
            missing=expected
        else:
            # Rows with blank values are retried as well as missing dates.
            good=current[current[VARIABLES].notna().all(axis=1)]
            missing=sorted(set(expected)-set(good.date.astype(str)))
            if overwrite_existing:
                missing=expected
        if not missing:
            skipped += 1
            print(f'[{i}/{len(reference)}] {p.province_en}: already complete, skipped')
            continue
        request_start=min(missing);request_end=max(missing)
        print(f'[{i}/{len(reference)}] {p.province_en}: requesting {request_start} to {request_end} ({len(missing)} missing day(s))')
        try:
            response=session.get(SOURCE,params={
                'latitude':p.latitude,'longitude':p.longitude,
                'start_date':request_start,'end_date':request_end,
                'daily':','.join(VARIABLES),'timezone':'Asia/Bangkok','models':'era5'
            },timeout=100)
            if getattr(response, 'status_code', 200) == 429:
                retry_after=response.headers.get('Retry-After','not provided')
                raise ApiRateLimited(f'HTTP 429 for {p.province_en}; Retry-After={retry_after}. Stop and resume later; data saved.')
            response.raise_for_status()
            data=response.json()
            if data.get('error'): raise RuntimeError(str(data.get('reason',data)))
            daily=pd.DataFrame(data.get('daily',{})).rename(columns={'time':'date'})
            if daily.empty or not {'date',*VARIABLES}.issubset(daily): raise ValueError('Missing weather days or variables')
            daily.insert(0,'province_id',p.province_id)
            daily.insert(1,'province_en',p.province_en)
            daily['weather_source']='open_meteo_era5'
            # Only overwrite records returned by API; preserve every other day.
            all_data = pd.concat([all_data,daily],ignore_index=True).drop_duplicates(['province_id','date'],keep='last')
            save_csv(all_data.sort_values(['province_id','date']),output)  # checkpoint after every success
            fetched_count+=1
        except ApiRateLimited as e:
            print('RATE LIMITED:',e)
            raise RuntimeError(str(e)) from e
        except Exception as e:
            failures.append(f'{p.province_en}: {e}')
            print('ERROR:',failures[-1])
        time.sleep(sleep)
    if not target.exists(): raise RuntimeError('No daily weather data saved')
    if failures: raise RuntimeError(f'{len(failures)} province requests failed; successful data preserved. Retry same command: '+'; '.join(failures))
    print(f'WEATHER OK: {fetched_count} fetched, {skipped} already complete; {len(all_data)} province-days saved')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--start',default='2024-01-01')
    p.add_argument('--end',default=None)
    p.add_argument('--output',default='data/raw/thailand_weather_daily.csv')
    p.add_argument('--limit',type=int,default=77)
    p.add_argument('--sleep',type=float,default=3.0)
    p.add_argument('--overwrite-existing',action='store_true')
    a=p.parse_args()
    end=a.end or (date.today()-timedelta(days=7)).isoformat()
    if date.fromisoformat(a.start)>date.fromisoformat(end): raise ValueError('start > end')
    if not 1<=a.limit<=77: raise ValueError('limit must be 1..77')
    collect(a.start,end,a.output,a.limit,a.sleep,a.overwrite_existing)
if __name__=='__main__':main()


def backfill_ifs(start, end, output='data/raw/thailand_weather_daily.csv', limit=77, sleep=3.0):
    """Fill only absent/incomplete daily values via ECMWF IFS; never replace valid ERA5.

    Valid weather means ALL requested daily variables are non-null. Saves after each
    province and stops safely on 429. Run ERA5 first, then this operation.
    """
    reference = provinces().head(limit)
    target = file_path(output)
    if not target.exists():
        raise FileNotFoundError(f'ERA5 weather file missing: {target}')
    all_data = pd.read_csv(target, encoding='utf-8-sig', dtype={'province_id': str})
    if not {'province_id','date',*VARIABLES}.issubset(all_data):
        raise ValueError('Weather CSV is missing required columns')
    if 'weather_source' not in all_data:
        all_data['weather_source'] = 'open_meteo_era5_legacy'
    all_data = all_data.drop_duplicates(['province_id','date'],keep='last')
    dates = pd.date_range(start,end,freq='D').strftime('%Y-%m-%d').tolist()
    session=requests.Session()
    session.mount('https://',HTTPAdapter(max_retries=Retry(total=2,backoff_factor=2,status_forcelist=[500,502,503,504])))
    fetched=0;skipped=0; failures=[]
    for i,p in enumerate(reference.itertuples(index=False),1):
        existing=all_data[all_data.province_id==p.province_id]
        good=existing[existing[VARIABLES].notna().all(axis=1)]
        missing=set(dates)-set(good.date.astype(str))
        if not missing:
            skipped+=1;print(f'IFS [{i}/{len(reference)}] {p.province_en}: complete, skip');continue
        print(f'IFS [{i}/{len(reference)}] {p.province_en}: {len(missing)} incomplete/missing daily records')
        # Minimal contiguous requests only; avoid querying a whole multi-year range.
        missing_dates=sorted(pd.Timestamp(x) for x in missing)
        spans=[]
        lo=hi=missing_dates[0]
        for item in missing_dates[1:]:
            if item-hi>pd.Timedelta(days=1):
                spans.append((lo,hi));lo=item
            hi=item
        spans.append((lo,hi))
        try:
            for lo,hi in spans:
                response=session.get(SOURCE,params={
                    'latitude':p.latitude,'longitude':p.longitude,
                    'start_date':lo.strftime('%Y-%m-%d'),'end_date':hi.strftime('%Y-%m-%d'),
                    'daily':','.join(VARIABLES),'timezone':'Asia/Bangkok','models':'ecmwf_ifs'
                },timeout=100)
                if response.status_code==429:
                    raise ApiRateLimited(f'IFS HTTP 429: {p.province_en}, stop to respect API quota; data checkpointed')
                response.raise_for_status()
                payload=response.json()
                if payload.get('error'):raise ValueError(str(payload.get('reason',payload)))
                incoming=pd.DataFrame(payload.get('daily',{})).rename(columns={'time':'date'})
                if incoming.empty or not {'date',*VARIABLES}.issubset(incoming):
                    raise ValueError(f'IFS returned missing columns for {p.province_en}')
                # Only fully valid days replace absent/partial days; no future/null placeholders.
                for name in VARIABLES: incoming[name]=pd.to_numeric(incoming[name],errors='coerce')
                incoming=incoming[incoming[VARIABLES].notna().all(axis=1)]
                incoming=incoming[incoming.date.astype(str).isin(missing)]
                if incoming.empty:continue
                incoming.insert(0,'province_id',p.province_id)
                incoming.insert(1,'province_en',p.province_en)
                incoming['weather_source']='open_meteo_ecmwf_ifs'
                # Do not replace complete ERA5 or other complete records.
                replace_keys=set(zip(incoming.province_id,incoming.date))
                all_data=all_data[~pd.Series(list(zip(all_data.province_id,all_data.date)),index=all_data.index).isin(replace_keys)]
                all_data=pd.concat([all_data,incoming],ignore_index=True)
                save_csv(all_data.sort_values(['province_id','date']),output)
                fetched+=len(incoming)
                time.sleep(sleep)
        except ApiRateLimited:
            raise
        except Exception as exc:
            failures.append(f'{p.province_en}: {exc}');print('IFS ERROR:',failures[-1])
    print(f'IFS BACKFILL: {fetched} day records added, {skipped} provinces already complete, errors={len(failures)}')
    if failures:raise RuntimeError('IFS backfill incomplete: '+'; '.join(failures))
    return fetched
