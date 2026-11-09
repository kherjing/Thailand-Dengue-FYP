"""Update historical ERA5 then fill all absent daily weather with IFS for DDC weeks.

Run inside the pipeline staging directory. Designed to fail closed if any date
cannot be collected: downstream weekly completeness checks reject it.
"""
from datetime import timedelta
from pathlib import Path
import pandas as pd
from open_meteo_collector import collect, backfill_ifs

ROOT = Path(__file__).resolve().parents[1]
DDC = ROOT / 'data/raw/thailand_ddc_weekly_master.csv'
WEATHER = ROOT / 'data/raw/thailand_weather_daily.csv'


def main():
    d = pd.read_csv(DDC, encoding='utf-8-sig')
    start = pd.to_datetime(d['week_start']).min().date()
    end = pd.to_datetime(d['week_end']).max().date()
    # Open-Meteo ERA5 archive can lag recent reporting weeks. Request its
    # historical range only; IFS fallback fills the latest days.
    era5_end = min(end, end - timedelta(days=10))
    if start <= era5_end:
        collect(start.isoformat(), era5_end.isoformat(),
                'data/raw/thailand_weather_daily.csv', limit=77, sleep=2.0)
    backfill_ifs(start.isoformat(), end.isoformat(),
                 'data/raw/thailand_weather_daily.csv', limit=77, sleep=2.0)
    weather = pd.read_csv(WEATHER, encoding='utf-8-sig',dtype={'province_id':str})
    required = ['temperature_2m_mean','temperature_2m_min','temperature_2m_max',
                'relative_humidity_2m_mean','relative_humidity_2m_min',
                'relative_humidity_2m_max','precipitation_sum']
    targets = pd.date_range(start,end).strftime('%Y-%m-%d')
    good=weather.loc[weather[required].notna().all(axis=1)]
    good=good.loc[good['date'].isin(targets)]
    expected=77*len(targets)
    if len(good.drop_duplicates(['province_id','date'])) != expected:
        raise RuntimeError(f'Weather incomplete: {len(good)} valid rows, need {expected}. Do not publish.')
    print(f'WEATHER COMPLETE: 77 provinces, {start} to {end}, {expected} province-days')

if __name__=='__main__':
    main()
