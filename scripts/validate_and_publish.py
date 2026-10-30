"""Validate the latest 13-region DDC extraction and preserve historical reporting weeks."""
from pathlib import Path
import csv
import os
import shutil

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'scripts' / 'ddc_selenium_output'
DST = ROOT / 'data' / 'recent'
DST.mkdir(parents=True, exist_ok=True)
NAME = 'thailand_ddc_weekly_master.csv'
FIELDS = ['year', 'week', 'week_start', 'week_end', 'health_region',
          'province_th', 'dengue_cases', 'source_status']


def load_records(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise SystemExit(f'FAILED: Invalid columns in {path}')
        return list(reader)


def period(row):
    return (int(row['year']), int(row['week']), row['week_start'], row['week_end'])


def check_records(rows, label):
    seen = set()
    dates = {}
    for row in rows:
        try:
            year, week, start, end = period(row)
            region = int(row['health_region'])
            count = int(row['dengue_cases'])
        except (ValueError, TypeError, KeyError) as exc:
            raise SystemExit(f'FAILED: invalid {label} record: {exc}') from exc
        if not (1 <= week <= 53 and 1 <= region <= 13 and count >= 0 and row['province_th'].strip()):
            raise SystemExit(f'FAILED: invalid {label} record values')
        year_week = (year, week)
        if year_week in dates and dates[year_week] != (start, end):
            raise SystemExit(f'FAILED: conflicting dates for week {year_week} in {label}')
        dates[year_week] = (start, end)
        key = (year, week, region, row['province_th'].strip())
        if key in seen:
            raise SystemExit(f'FAILED: duplicate record {key} in {label}')
        seen.add(key)


collected = load_records(SRC / NAME)
if not collected:
    raise SystemExit('FAILED: collector master missing or empty')
check_records(collected, 'collector')

latest = max((period(row) for row in collected), key=lambda p: p[3])
current = [row for row in collected if period(row) == latest]
regions = {int(row['health_region']) for row in current}
if regions != set(range(1, 14)):
    raise SystemExit(f'FAILED: latest week missing regions: {sorted(set(range(1,14))-regions)}')
for region in range(1, 14):
    n = sum(int(row['health_region']) == region for row in current)
    if not 1 <= n <= 5:
        raise SystemExit(f'FAILED: region {region} contains {n} rows')

weekly = SRC / f'thailand_ddc_summary_{latest[0]}_W{latest[1]:02d}.csv'
if not weekly.is_file():
    raise SystemExit(f'FAILED: missing weekly CSV: {weekly}')
weekly_records = load_records(weekly)
check_records(weekly_records, 'weekly')
if len(weekly_records) != len(current) or {
    (int(r['health_region']), r['province_th'], int(r['dengue_cases']))
    for r in weekly_records
} != {
    (int(r['health_region']), r['province_th'], int(r['dengue_cases']))
    for r in current
}:
    raise SystemExit('FAILED: weekly CSV does not match current collector period')

previous = load_records(DST / NAME)
check_records(previous, 'published master')

# Preserve every older week, replacing only the freshly verified week.
current_year_week = latest[:2]
retained = [row for row in previous if (int(row['year']), int(row['week'])) != current_year_week]
# If the collector output also contains older periods, retain those if the published
# master does not yet have them; published records take precedence for existing periods.
published_periods = {(int(r['year']), int(r['week'])) for r in retained}
collector_older = [r for r in collected if (int(r['year']), int(r['week'])) != current_year_week
                   and (int(r['year']), int(r['week'])) not in published_periods]
merged = retained + collector_older + current
check_records(merged, 'merged master')
merged.sort(key=lambda r: (int(r['year']), int(r['week']), int(r['health_region']), r['province_th']))

path = DST / NAME
tmp = path.with_suffix('.tmp')
with tmp.open('w', encoding='utf-8-sig', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows([{key: row.get(key, '') for key in FIELDS} for row in merged])
os.replace(tmp, path)
shutil.copy2(weekly, DST / weekly.name)
print(f'VALIDATED: {latest}; current week {len(current)} rows / 13 regions')
print(f'PUBLISHED: {len(merged)} cumulative records across '
      f'{len({(r["year"], r["week"]) for r in merged})} reporting weeks')
print('Published files to', DST)
