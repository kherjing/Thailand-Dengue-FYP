"""Safely publish locally backfilled DDC official national/regional totals.

Run at repository root: python scripts/publish_ddc_backfill.py
Preview only:          python scripts/publish_ddc_backfill.py --dry-run

Does not scrape, modify provincial observations, or fabricate missing weeks.
Existing published case values always win; conflicting backfill values are audited.
New fully validated weeks are still added when other weeks have conflicts.
"""
from __future__ import annotations
import argparse
import csv
import shutil
from collections import defaultdict
from datetime import date, timedelta, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'scripts' / 'ddc_selenium_output'
DST = ROOT / 'data' / 'recent'
NATIONAL_SRC = SRC / 'thailand_ddc_national_weekly_master.csv'
REGIONAL_SRC = SRC / 'thailand_ddc_regional_totals_master.csv'
NATIONAL_DST = DST / 'thailand_ddc_official_summary.csv'
REGIONAL_DST = DST / 'thailand_ddc_regional_totals_master.csv'
NF = ['year','week','week_start','week_end','weekly_new_cases','source_url','recorded_at']
RF = ['year','week','week_start','week_end','health_region','regional_total_cases','total_source']


def read(path, cols):
    if not path.exists():
        return []
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        rd = csv.DictReader(f)
        if not set(cols).issubset(rd.fieldnames or []):
            raise ValueError(f'Unexpected schema in {path}: {rd.fieldnames}')
        return [{k: str(r.get(k,'')).strip() for k in cols} for r in rd]


def expected_period(y, w):
    jan1 = date(y, 1, 1)
    sat = jan1 + timedelta(days=(5 - jan1.weekday()) % 7)
    if w == 1:
        return jan1, sat
    start = sat + timedelta(days=1 + (w - 2) * 7)
    if start.year != y:
        raise ValueError(f'Invalid DDC reporting week {y} W{w}')
    return start, min(start + timedelta(days=6), date(y,12,31))


def validate_period(row):
    y, w = int(row['year']), int(row['week'])
    if not 1 <= w <= 53:
        raise ValueError(f'Invalid week {y} W{w}')
    actual = date.fromisoformat(row['week_start']), date.fromisoformat(row['week_end'])
    if actual != expected_period(y, w):
        raise ValueError(f'Unexpected reporting dates for {y} W{w}: {actual}')
    return y, w


def national_map(rows):
    result = {}
    for r in rows:
        key = validate_period(r)
        if not r['weekly_new_cases'].replace(',','').isdigit():
            raise ValueError(f'Invalid official national cases: {key}')
        r['weekly_new_cases'] = str(int(r['weekly_new_cases'].replace(',','')))
        if not r['source_url'].startswith('https://dvis3.ddc.moph.go.th/'):
            raise ValueError(f'Invalid source URL: {key}')
        if key in result and result[key] != r:
            raise ValueError(f'Conflicting national rows for {key}')
        result[key] = r
    return result


def regional_map(rows):
    result = {}
    for r in rows:
        yw = validate_period(r)
        reg = int(r['health_region'])
        if not 1 <= reg <= 13 or not r['regional_total_cases'].replace(',','').isdigit():
            raise ValueError(f'Invalid region or case count: {yw} {reg}')
        if r['total_source'] not in {'ddc_kpi_tableau_csv', 'ddc_new_cases_kpi'}:
            raise ValueError(f'Unsupported regional source label: {yw} {reg}')
        r['regional_total_cases'] = str(int(r['regional_total_cases'].replace(',','')))
        key = (*yw, reg)
        if key in result and result[key] != r:
            raise ValueError(f'Conflicting regional rows for {key}')
        result[key] = r
    return result


def write(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true', help='Validate and preview; do not publish')
    args = ap.parse_args()
    src_n = national_map(read(NATIONAL_SRC, NF))
    src_r = regional_map(read(REGIONAL_SRC, RF))
    if not src_n or not src_r:
        raise SystemExit('No backfilled master data found under scripts/ddc_selenium_output/')
    dst_n = national_map(read(NATIONAL_DST, NF))
    dst_r = regional_map(read(REGIONAL_DST, RF))
    week_regions = defaultdict(set)
    for (y,w,reg) in src_r:
        week_regions[y,w].add(reg)
    complete = {yw for yw in src_n if week_regions.get(yw) == set(range(1,14))}
    skipped = sorted(set(src_n) - complete)
    if skipped:
        print(f'SKIPPED incomplete weeks (national + 13 regions required): {skipped}')
    if not complete:
        raise SystemExit('No fully verified national+regional week to publish.')
    # Keep previously published values untouched. A dashboard can revise historical
    # totals; a local backfill should never silently replace an existing published KPI.
    # Conflicts are audited separately while missing verified weeks can still be added.
    conflicts = []
    for yw in sorted(complete):
        if yw in dst_n and dst_n[yw]['weekly_new_cases'] != src_n[yw]['weekly_new_cases']:
            conflicts.append({
                'type': 'national', 'year': yw[0], 'week': yw[1], 'health_region': '',
                'published_cases': dst_n[yw]['weekly_new_cases'],
                'backfill_cases': src_n[yw]['weekly_new_cases'],
                'resolution': 'KEEP_PUBLISHED_REVIEW_MANUALLY'})
        for reg in range(1, 14):
            k = (*yw, reg)
            if k in dst_r and dst_r[k]['regional_total_cases'] != src_r[k]['regional_total_cases']:
                conflicts.append({
                    'type': 'region', 'year': yw[0], 'week': yw[1], 'health_region': reg,
                    'published_cases': dst_r[k]['regional_total_cases'],
                    'backfill_cases': src_r[k]['regional_total_cases'],
                    'resolution': 'KEEP_PUBLISHED_REVIEW_MANUALLY'})
    if conflicts:
        print(f'WARNING: {len(conflicts)} existing/backfill differences found. '
              'Previously published values will be kept unchanged.', flush=True)
        for item in conflicts[:20]:
            print('  REVIEW:', item, flush=True)
    else:
        print('No conflicting published/backfill counts.', flush=True)
    new_n = sum(yw not in dst_n for yw in complete)
    new_r = sum((*yw, reg) not in dst_r for yw in complete for reg in range(1,14))
    print(f'Backfill available: {len(src_n)} national weeks; {len(src_r)} regional rows')
    print(f'Complete weeks: {len(complete)}, new national weeks: {new_n}, new region rows: {new_r}')
    if args.dry_run:
        print(f'DRY RUN: {len(conflicts)} differences would be reported; no files changed')
        return
    for yw in sorted(complete):
        dst_n.setdefault(yw, src_n[yw])
        for reg in range(1,14):
            k = (*yw, reg)
            dst_r.setdefault(k, src_r[k])
    # Backup both outputs before atomic individual-file replacement.
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup_dir = DST / '_backup_before_backfill' / stamp
    backup_dir.mkdir(parents=True, exist_ok=True)
    for path in (NATIONAL_DST, REGIONAL_DST):
        if path.exists():
            shutil.copy2(path, backup_dir / path.name)
    if conflicts:
        # Audit is placed outside data/recent so it cannot accidentally be used
        # as a forecasting input or included by a broad git add data/recent/.
        audit_dir = SRC / 'backfill_conflict_reports'
        audit_dir.mkdir(parents=True, exist_ok=True)
        audit_path = audit_dir / f'conflicts_{stamp}.csv'
        write(audit_path,
              ['type','year','week','health_region','published_cases','backfill_cases','resolution'],
              conflicts)
        print(f'REVIEW BEFORE REPLACING ANY VALUES: {audit_path}')
    write(NATIONAL_DST, NF, [dst_n[k] for k in sorted(dst_n)])
    write(REGIONAL_DST, RF, [dst_r[k] for k in sorted(dst_r)])
    print(f'PUBLISHED: {len(dst_n)} national weeks, {len(dst_r)} region rows')
    print(f'Existing published KPI counts preserved; {len(conflicts)} differences flagged.')
    print(f'Backup: {backup_dir}')
    print('Next: inspect CSVs, then git add data/recent/ and commit/push.')

if __name__ == '__main__':
    main()
