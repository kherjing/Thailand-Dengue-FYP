"""Validate successful DDC collection; stage current week and cumulative master for git."""
from pathlib import Path
import csv, shutil, sys
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'scripts' / 'ddc_selenium_output'
DST = ROOT / 'data' / 'recent'
DST.mkdir(parents=True, exist_ok=True)
master = SRC / 'thailand_ddc_weekly_master.csv'
if not master.is_file():
    raise SystemExit('FAILED: Missing master CSV (all 13 regions must complete).')
with master.open(encoding='utf-8-sig', newline='') as f:
    records = list(csv.DictReader(f))
if not records:
    raise SystemExit('FAILED: master CSV empty')
expected = {'year','week','week_start','week_end','health_region','province_th','dengue_cases','source_status'}
if not expected.issubset(records[0]):
    raise SystemExit('FAILED: unexpected master columns')
periods = {(r['year'], r['week'], r['week_start'], r['week_end']) for r in records}
latest = max(periods, key=lambda p:p[3])
week_records = [r for r in records if (r['year'],r['week'],r['week_start'],r['week_end']) == latest]
regions = {int(r['health_region']) for r in week_records}
if regions != set(range(1,14)):
    raise SystemExit(f'FAILED: latest period has regions {sorted(regions)}, expected 1-13')
keys = [(r['year'],r['week'],r['health_region'],r['province_th']) for r in records]
if len(keys) != len(set(keys)):
    raise SystemExit('FAILED: duplicate province-week-region keys in master')
for r in records:
    if not r['province_th'].strip() or not r['dengue_cases'].isdigit() or int(r['dengue_cases']) < 0:
        raise SystemExit('FAILED: invalid province or count')
for region in range(1,14):
    n = sum(int(r['health_region']) == region for r in week_records)
    if not 1 <= n <= 5:
        raise SystemExit(f'FAILED: region {region} contains {n} rows (expected 1-5)')
weekly = SRC / f'thailand_ddc_summary_{latest[0]}_W{int(latest[1]):02d}.csv'
if not weekly.exists():
    raise SystemExit(f'FAILED: missing weekly CSV {weekly}')
shutil.copy2(master, DST / master.name)
shutil.copy2(weekly, DST / weekly.name)
print(f'VALIDATED: {latest}; {len(week_records)} rows / 13 regions; {len(records)} cumulative rows')
print('Published files to', DST)
