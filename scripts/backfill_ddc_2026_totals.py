"""One-time 2026 DDC national + 13-health-region weekly TOTALS backfill.

Uses the *same* tested Selenium Tableau controls/KPI CSV parser from
scripts/ddc_auto_collector.py. Does NOT scrape the Top-5 provincial chart.

Run from repository root:
    python scripts/backfill_ddc_2026_totals.py
    python scripts/backfill_ddc_2026_totals.py --start-week 40 --end-week 48
    python scripts/backfill_ddc_2026_totals.py --retry-failed

Only completed DDC reporting weeks are attempted; exact Tableau week selection
is verified. A week is added to the master CSVs only after all 14 official
KPIs have been downloaded and parsed successfully.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

import ddc_auto_collector as ddc

ROOT = ddc.ROOT
NATIONAL_PATH = ROOT / 'thailand_ddc_national_weekly_master.csv'
REGIONAL_PATH = ROOT / 'thailand_ddc_regional_totals_master.csv'
STATUS_PATH = ROOT / 'backfill_2026_status.json'


def expected_2026_periods():
    """DDC calendar is Sunday-Saturday, with a Jan 1 short first period.
    Dates are TARGETS, never assumed published data; Tableau must verify each.
    """
    start = date(2026, 1, 1)
    end = date(2026, 1, 3)
    week = 1
    while start.year == 2026:
        yield week, start, min(end, date(2026, 12, 31))
        start = end + timedelta(days=1)
        end = min(start + timedelta(days=6), date(2026, 12, 31))
        week += 1


def read_csv(path):
    if not path.exists():
        return []
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def complete_weeks():
    """A completed week must appear in BOTH masters with all 13 regions."""
    national = {}
    for r in read_csv(NATIONAL_PATH):
        if str(r.get('year')) == '2026' and r.get('week_end') and str(r.get('weekly_new_cases', '')).isdigit():
            national[r['week_end']] = r
    regions = {}
    for r in read_csv(REGIONAL_PATH):
        if str(r.get('year')) == '2026' and r.get('week_end'):
            regions.setdefault(r['week_end'], {})[str(r.get('health_region'))] = r
    return {end for end in national if set(regions.get(end, {})) == {str(x) for x in range(1,14)}}


def load_status():
    try:
        return json.loads(STATUS_PATH.read_text(encoding='utf-8'))
    except (FileNotFoundError, ValueError):
        return {'year': 2026, 'completed': {}, 'failed': {}}


def save_status(status):
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(STATUS_PATH)


def save_master(path, rows, fields, sort_key):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: row.get(k, '') for k in fields} for row in sorted(rows, key=sort_key)])
    os.replace(tmp, path)


def commit_week(week, start, end, national_cases, regional_cases):
    """Only commit after 1 national + 13 unique regional totals were verified."""
    if len(regional_cases) != 13 or set(regional_cases) != set(ddc.REGIONS):
        raise ValueError('Cannot publish: not all 13 regional totals were verified')
    stamp = datetime.now(ZoneInfo('Asia/Bangkok')).isoformat(timespec='seconds')
    national = {
        'year': 2026, 'week': week, 'week_start': start.isoformat(),
        'week_end': end.isoformat(), 'weekly_new_cases': national_cases,
        'source_url': ddc.URL, 'recorded_at': stamp,
    }
    region_rows = [{
        'year': 2026, 'week': week, 'week_start': start.isoformat(),
        'week_end': end.isoformat(), 'health_region': region,
        'regional_total_cases': regional_cases[region],
        'total_source': 'ddc_kpi_tableau_csv',
    } for region in ddc.REGIONS]
    old_national = [r for r in read_csv(NATIONAL_PATH)
                    if not (str(r.get('year')) == '2026' and r.get('week_end') == end.isoformat())]
    old_regional = [r for r in read_csv(REGIONAL_PATH)
                    if not (str(r.get('year')) == '2026' and r.get('week_end') == end.isoformat())]
    save_master(NATIONAL_PATH, old_national + [national], ddc.NATIONAL_FIELDS,
                lambda r: (int(r['year']), r['week_end']))
    save_master(REGIONAL_PATH, old_regional + region_rows, ddc.REGION_FIELDS,
                lambda r: (int(r['year']), r['week_end'], int(r['health_region'])))
    national_minus_regions = national_cases - sum(regional_cases.values())
    if national_minus_regions:
        print(f'  NOTE national KPI differs from sum of region KPIs by {national_minus_regions:+,}; values preserved independently.')
    # Also create weekly totals files to maintain compatibility with existing automation.
    ddc.save_national_csv(ROOT / f'thailand_ddc_national_2026_W{week:02d}.csv', [national])
    ddc.save_regional_csv(ROOT / f'thailand_ddc_regional_2026_W{week:02d}.csv', region_rows)


def collect_week(driver, week, expected_start, expected_end):
    """Open fresh Tableau view, explicitly choose EXACT eligible DDC week."""
    driver.get(ddc.URL)
    WebDriverWait(driver, 45).until(
        lambda d: bool(d.find_elements(By.CSS_SELECTOR, '#tabZoneId30 .tabComboBoxName')))
    ddc.activate_custom_week_mode(driver)
    os.environ['DDC_TARGET_WEEK_END'] = expected_end.isoformat()
    try:
        label, selected_week, start, end = ddc.select_latest_completed_week(driver)
    finally:
        os.environ.pop('DDC_TARGET_WEEK_END', None)
    if (selected_week, start, end) != (week, expected_start, expected_end):
        raise RuntimeError(f'Unexpected DDC period: wanted week {week} {expected_start}–{expected_end}; got {selected_week} {start}–{end}: {label}')
    ddc.choose_disease(driver)
    if not ddc.safe_week_matches(driver, 'tabZoneId7', week, start, end):
        raise RuntimeError('Week changed when choosing the dengue disease filter')
    main_handle = driver.current_window_handle
    ddc.choose_all_regions(driver)
    if not ddc.safe_week_matches(driver, 'tabZoneId7', week, start, end):
        raise RuntimeError('Week changed when selecting All Regions')
    national_cases = ddc.national_total_from_dashboard(driver, main_handle, 2026, week)
    print(f'  National cases: {national_cases:,}')
    regional_cases = {}
    for region in ddc.REGIONS:
        driver.switch_to.window(main_handle)
        ddc.dismiss_overlay(driver)
        if not ddc.safe_week_matches(driver, 'tabZoneId7', week, start, end):
            raise RuntimeError(f'Week changed before region {region}')
        if ddc.filter_value(driver, 'tabZoneId30') != 'ไข้เลือดออก(รวม)':
            raise RuntimeError(f'Disease changed before region {region}')
        ddc.choose_region(driver, region)
        count = ddc.regional_total_from_dashboard(driver, main_handle, region, 2026, week)
        regional_cases[region] = count
        print(f'  Health region {region:>2}: {count:,}')
    return national_cases, regional_cases


def main():
    parser = argparse.ArgumentParser(description='Backfill official DDC nationwide + region totals for completed 2026 weeks.')
    parser.add_argument('--start-week', type=int, default=1)
    parser.add_argument('--end-week', type=int, default=53)
    parser.add_argument('--retry-failed', action='store_true', help='Only attempt failed weeks recorded in the status file.')
    parser.add_argument('--overwrite', action='store_true', help='Recollect weeks already present in both masters.')
    parser.add_argument('--max-weeks', type=int, default=0, help='Optional maximum weeks to process this run (0 means all).')
    args = parser.parse_args()
    if not (1 <= args.start_week <= args.end_week <= 53):
        parser.error('Week range must be between 1 and 53')
    now, cutoff = ddc.reporting_cutoff()
    print(f'Thailand local time: {now.isoformat(timespec="seconds")}; last safe week end: {cutoff}')
    status = load_status()
    already = complete_weeks()
    periods = [(w, s, e) for w, s, e in expected_2026_periods()
               if args.start_week <= w <= args.end_week and e <= cutoff
               and (not args.retry_failed or e.isoformat() in status['failed'])
               and (args.overwrite or e.isoformat() not in already)]
    print(f'Backfill target weeks: {len(periods)}; already complete: {len(already)}')
    if args.max_weeks > 0:
        periods = periods[:args.max_weeks]
    if not periods:
        print('No eligible uncollected DDC 2026 reporting periods.')
        return
    driver = ddc.driver_start()
    failures = []
    try:
        for idx, (week, start, end) in enumerate(periods, 1):
            print(f'\n[{idx}/{len(periods)}] DDC 2026 Week {week:02d}: {start} to {end}', flush=True)
            try:
                national_cases, regional_cases = collect_week(driver, week, start, end)
                commit_week(week, start, end, national_cases, regional_cases)
                status['completed'][end.isoformat()] = {
                    'week': week, 'national_cases': national_cases,
                    'region_count': len(regional_cases),
                    'recorded_at': datetime.now(ZoneInfo('Asia/Bangkok')).isoformat(timespec='seconds')}
                status['failed'].pop(end.isoformat(), None)
                print(f'  SAVED verified 14 KPI totals for Week {week:02d}', flush=True)
            except Exception as exc:
                reason = f'{type(exc).__name__}: {exc}'
                failures.append((week, reason))
                status['failed'][end.isoformat()] = {'week': week, 'error': reason}
                try:
                    driver.save_screenshot(str(ddc.DEBUG / f'backfill_2026_week_{week:02d}.png'))
                except Exception:
                    pass
                print(f'  FAILED Week {week:02d}: {reason}', flush=True)
            finally:
                save_status(status)
    finally:
        driver.quit()
    print(f'\nCompleted weeks in both CSVs: {len(complete_weeks())}')
    print('National:', NATIONAL_PATH)
    print('Regional:', REGIONAL_PATH)
    print('Status:', STATUS_PATH)
    if failures:
        print('Failed weeks:', [x[0] for x in failures]); sys.exit(1)


if __name__ == '__main__':
    main()
