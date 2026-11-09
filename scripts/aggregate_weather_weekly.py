"""Aggregate Open-Meteo daily weather into Thailand DDC reporting weeks.

Each year starts on 1 January. Week 1 ends on the first Saturday;
subsequent weeks run Sunday to Saturday. At the year boundary,
the last week can also be shorter than seven days.
"""
import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    'temperature_2m_mean', 'temperature_2m_min', 'temperature_2m_max',
    'relative_humidity_2m_mean', 'relative_humidity_2m_min',
    'relative_humidity_2m_max', 'precipitation_sum',
]
MEASURES = [
    'temp_mean', 'temp_min', 'temp_max', 'rh_mean', 'rh_min', 'rh_max',
    'rainfall_total', 'rainfall_max_day', 'rainy_days', 'dry_days',
]


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def aggregate(raw):
    d = raw.copy()
    required = {'province_id', 'date', *REQUIRED}
    missing = required - set(d.columns)
    if missing:
        raise ValueError(f'Missing daily weather columns: {sorted(missing)}')

    d['date'] = pd.to_datetime(d['date'], errors='raise').dt.normalize()
    if d.duplicated(['province_id', 'date']).any():
        raise ValueError('Duplicate province/date weather rows')

    for col in REQUIRED:
        d[col] = pd.to_numeric(d[col], errors='coerce')

    if 'weather_source' not in d.columns:
        d['weather_source'] = 'unknown_legacy'

    # DDC reporting year begins on January 1, even if that is not a Sunday.
    sunday = d['date'] - pd.to_timedelta(
        (d['date'].dt.dayofweek + 1) % 7, unit='D'
    )
    jan1 = pd.to_datetime(d['date'].dt.year.astype(str) + '-01-01')
    dec31 = pd.to_datetime(d['date'].dt.year.astype(str) + '-12-31')

    d['week_start'] = sunday.where(sunday >= jan1, jan1)
    saturday = sunday + pd.Timedelta(days=6)
    d['week_end'] = saturday.where(saturday <= dec31, dec31)
    d['expected_days'] = (d['week_end'] - d['week_start']).dt.days + 1

    d['rainy'] = d['precipitation_sum'].ge(1).where(
        d['precipitation_sum'].notna()
    ).astype(float)

    w = d.groupby(['province_id', 'week_start', 'week_end'], as_index=False).agg(
        days_present=('date', 'nunique'),
        expected_days=('expected_days', 'first'),
        temp_mean=('temperature_2m_mean', 'mean'),
        temp_min=('temperature_2m_min', 'min'),
        temp_max=('temperature_2m_max', 'max'),
        rh_mean=('relative_humidity_2m_mean', 'mean'),
        rh_min=('relative_humidity_2m_min', 'min'),
        rh_max=('relative_humidity_2m_max', 'max'),
        rainfall_total=('precipitation_sum', lambda x: x.sum(min_count=1)),
        rainfall_max_day=('precipitation_sum', 'max'),
        rainy_days=('rainy', lambda x: x.sum(min_count=1)),
        temp_days=('temperature_2m_mean', 'count'),
        humidity_days=('relative_humidity_2m_mean', 'count'),
        rain_days=('precipitation_sum', 'count'),
        weather_sources=('weather_source', lambda x: '|'.join(sorted(set(x.dropna().astype(str))))),
    )

    # Completeness covers every daily variable, not only the mean values.
    daily_complete = d[REQUIRED].notna().all(axis=1).astype(int)
    d['valid_days'] = daily_complete
    counts = d.groupby(['province_id', 'week_start', 'week_end'])['valid_days'].sum().reset_index()
    w = w.merge(counts, on=['province_id', 'week_start', 'week_end'], validate='one_to_one')

    w['complete_weather_week'] = (
        (w['days_present'] == w['expected_days'])
        & (w['valid_days'] == w['expected_days'])
    )

    def source_label(s):
        s = str(s).lower()
        if 'era5' in s and 'ecmwf_ifs' in s:
            return 'mixed_era5_ifs'
        if 'ecmwf_ifs' in s:
            return 'open_meteo_ecmwf_ifs'
        if 'era5' in s:
            return 'open_meteo_era5'
        return s

    w['weather_source'] = w['weather_sources'].map(source_label)
    w['dry_days'] = w['rain_days'] - w['rainy_days']
    w.loc[~w['complete_weather_week'], MEASURES] = float('nan')
    w['week_start'] = w['week_start'].dt.strftime('%Y-%m-%d')
    w['week_end'] = w['week_end'].dt.strftime('%Y-%m-%d')
    return w.sort_values(['week_start', 'province_id']).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/raw/thailand_weather_daily.csv')
    parser.add_argument('--output', default='data/interim/thailand_weather_weekly.csv')
    args = parser.parse_args()

    daily = pd.read_csv(resolve(args.input), encoding='utf-8-sig', dtype={'province_id': str})
    weekly = aggregate(daily)

    output = resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(output, index=False, encoding='utf-8-sig')

    complete = int(weekly['complete_weather_week'].sum())
    print(f'Saved {len(weekly)} rows -> {output}')
    print(f'WEEKLY OK: {complete} complete / {len(weekly) - complete} incomplete province-weeks')
    for year in sorted(pd.to_datetime(weekly['week_start']).dt.year.unique()):
        part = weekly[(weekly['week_start'] == f'{year}-01-01')]
        if not part.empty:
            print(f'{year} Week 1: {part.week_start.iloc[0]} to {part.week_end.iloc[0]}, '
                  f'{int(part.complete_weather_week.sum())}/{len(part)} provinces complete')


if __name__ == '__main__':
    main()
