"""Validate newly collected DDC week and safely merge it with historical master.

A run may collect Week 43 even when a provisional Week 44 exists in the master.
The *current run* is identified from its weekly CSV, NOT max(master.week).
"""
from pathlib import Path
from datetime import date, timedelta, datetime
import csv
import os
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'scripts' / 'ddc_selenium_output'
DST = ROOT / 'data' / 'recent'
NAME = 'thailand_ddc_weekly_master.csv'
FIELDS = ['year','week','week_start','week_end','health_region','province_th','dengue_cases','source_status']
PATTERN = re.compile(r'thailand_ddc_summary_(\d{4})_W(\d{2})\.csv$')
NATIONAL_NAME = 'thailand_ddc_official_summary.csv'
NATIONAL_FIELDS = ['year','week','week_start','week_end','weekly_new_cases','source_url','recorded_at']
NATIONAL_PATTERN = re.compile(r'thailand_ddc_national_(\d{4})_W(\d{2})\.csv$')
REGIONAL_NAME = 'thailand_ddc_regional_totals_master.csv'
REGIONAL_FIELDS = ['year','week','week_start','week_end','health_region','regional_total_cases','total_source']
REGIONAL_PATTERN = re.compile(r'thailand_ddc_regional_(\d{4})_W(\d{2})\.csv$')


def read_records(p):
    if not p.exists():
        return []
    with p.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise SystemExit(f'FAILED: invalid CSV columns: {p}')
        return list(reader)


def expected_ddc_period(year, week):
    """DDC reporting calendar: partial Week 1, then Sunday–Saturday weeks."""
    jan1 = date(year, 1, 1)
    first_saturday = jan1 + timedelta(days=(5 - jan1.weekday()) % 7)
    if week == 1:
        return jan1, first_saturday
    begin = first_saturday + timedelta(days=1 + (week - 2) * 7)
    if begin.year != year:
        raise ValueError(f'Invalid week number {year} W{week}')
    return begin, min(begin + timedelta(days=6), date(year, 12, 31))


def parse_ddc_date(value, expected):
    """Normalize DDC CSV dates against the official reporting year/week.

    DDC master rows can contain DD/MM/YYYY, MM/DD/YYYY, ISO, or
    previously date-swapped ISO strings. The independent year/week columns
    determine the period; inconsistent supplied dates are warned about.
    The original CSV is never modified in place by the forecast runner.
    """
    raw = str(value).strip()
    formats = ('%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y',
               '%d-%m-%Y', '%m-%d-%Y', '%Y/%m/%d')
    candidates = set()
    for fmt in formats:
        try:
            parsed = datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
        candidates.add(parsed)
        if fmt == '%Y-%m-%d':
            try:
                candidates.add(date(parsed.year, parsed.day, parsed.month))
            except ValueError:
                pass
    if not candidates:
        raise ValueError(f'Unparseable DDC date {raw!r}; expected {expected.isoformat()}')
    if not any(c.year == expected.year for c in candidates):
        raise ValueError(f'DDC date year disagrees with reporting year: {raw!r}')
    # Never trust ambiguous text over the DDC year/week schedule.
    # Non-matching values are logged for investigation but normalized.
    if expected not in candidates:
        _warn_ddc_date(raw, expected, sorted(d.isoformat() for d in candidates))
    return expected


_DDC_DATE_WARNINGS = set()


def _warn_ddc_date(raw, expected, interpretations):
    """Print at most one warning per distinct bad input/date combination."""
    token = (raw, expected.isoformat())
    if token in _DDC_DATE_WARNINGS:
        return
    _DDC_DATE_WARNINGS.add(token)
    print('WARNING DDC_DATE_NORMALIZED:', repr(raw), '->',
          expected.isoformat(), '(year/week authoritative;',
          'parsed candidates:', interpretations, ')', flush=True)


def canonical_ddc_period(row):
    year, week = int(row['year']), int(row['week'])
    if not 1 <= week <= 53:
        raise ValueError(f'Invalid DDC week number {year} W{week}')
    exp_start, exp_end = expected_ddc_period(year, week)
    return (parse_ddc_date(row['week_start'], exp_start),
            parse_ddc_date(row['week_end'], exp_end))


def strictly_verify_fresh_dates(row, label):
    """Reject wrong dates in this run rather than silently rewriting them.

    Historical masters may contain old date-format errors and are normalized by
    canonical_ddc_period. New collector exports MUST carry the correct ISO dates.
    """
    y, w = int(row['year']), int(row['week'])
    expected_start, expected_end = expected_ddc_period(y, w)
    actual = (str(row['week_start']).strip(), str(row['week_end']).strip())
    expected = (expected_start.isoformat(), expected_end.isoformat())
    if actual != expected:
        raise SystemExit(
            f'FAILED: {label} has incorrect reporting dates for {y} W{w:02d}; '
            f'actual={actual}, expected={expected}. '
            'Collector and official DDC week selection must be checked. '
            'No incorrect dates will be published.'
        )


def period(row):
    return (int(row['year']), int(row['week']),
            canonical_ddc_period(row)[0].isoformat(),
            canonical_ddc_period(row)[1].isoformat())


def check_records(rows,label,require_complete=False):
    if not rows:
        raise SystemExit(f'FAILED: {label} is empty')
    seen=set(); week_dates={}; region_counts={}
    for r in rows:
        try:
            y,w,start,end=period(r)
            region=int(r['health_region']);count=int(r['dengue_cases'])
            a=date.fromisoformat(start);b=date.fromisoformat(end)
        except (ValueError, TypeError, KeyError) as exc:
            raise SystemExit(f'FAILED: invalid {label} record {r!r}: {exc}') from exc
        if not (1<=w<=53 and 1<=region<=13 and count>=0 and r['province_th'].strip()):
            raise SystemExit(f'FAILED: invalid {label} record values {r!r}')
        # Thailand DDC Week 1 is Jan 1 through the first Saturday (often < 7 days).
        jan1 = date(y, 1, 1)
        first_saturday = jan1 + timedelta(days=(5 - jan1.weekday()) % 7)
        valid_week1 = w == 1 and a == jan1 and b == first_saturday
        valid_full_week = (a.weekday() == 6 and b.weekday() == 5
                           and b - a == timedelta(days=6)
                           and a.year == b.year)
        valid_year_end = (w > 1 and a.weekday() == 6
                          and b == date(y,12,31) and a.year == y
                          and 1 <= (b-a).days + 1 < 7)
        if not (valid_week1 or (w > 1 and valid_full_week) or valid_year_end):
            raise SystemExit(f'FAILED: invalid DDC reporting week in {label}: {start} to {end}')
        if y != a.year:
            raise SystemExit(f'FAILED: year does not match week_start in {label}: {r!r}')
        key=(y,w)
        if key in week_dates and week_dates[key]!=(a.isoformat(),b.isoformat()):
            raise SystemExit(f'FAILED: conflicting period dates {key} in {label}')
        week_dates[key]=(a.isoformat(),b.isoformat())
        unique=(y,w,region,r['province_th'].strip())
        if unique in seen:
            raise SystemExit(f'FAILED: duplicate {label} province {unique}')
        seen.add(unique)
        region_counts[(key,region)]=region_counts.get((key,region),0)+1
    if require_complete:
        if len(week_dates)!=1:
            raise SystemExit(f'FAILED: expected exactly one week in {label}')
        wk=next(iter(week_dates))
        if {reg for ((yrwk,reg),n) in region_counts.items() if yrwk==wk}!=set(range(1,14)):
            raise SystemExit(f'FAILED: {label} does not contain all 13 regions')
        for region in range(1,14):
            n=region_counts.get((wk,region),0)
            if not 1<=n<=5:
                raise SystemExit(f'FAILED: region {region} has {n} rows in {label}')


def record_key(r):
    return (int(r['year']),int(r['week']),int(r['health_region']),r['province_th'].strip())


def record_values(r):
    return tuple(str(r.get(c,'')) for c in FIELDS)


def validated_national_week(week_period):
    files = sorted(p for p in SRC.glob('thailand_ddc_national_*_W*.csv')
                   if NATIONAL_PATTERN.fullmatch(p.name))
    if len(files) != 1:
        raise SystemExit(f'FAILED: expected 1 national KPI CSV for this run, got {[p.name for p in files]}')
    path = files[0]
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(NATIONAL_FIELDS).issubset(reader.fieldnames or []):
            raise SystemExit('FAILED: national KPI CSV schema incorrect')
        rows = list(reader)
    if len(rows) != 1:
        raise SystemExit('FAILED: national KPI must contain exactly one row')
    row = rows[0]
    strictly_verify_fresh_dates(row, 'new national KPI')
    if (int(row['year']), int(row['week'])) != tuple(week_period[:2]):
        raise SystemExit('FAILED: national KPI week does not match collected provincial records')
    start, end = canonical_ddc_period(row)
    national_dates = (start.isoformat(), end.isoformat())
    provincial_dates = tuple(week_period[2:4])
    if national_dates != provincial_dates:
        raise SystemExit(
            'FAILED: national KPI reporting dates do not match collected provincial records: '
            f'national={national_dates}, provincial={provincial_dates}'
        )
    print(f'VERIFIED national/provincial reporting period: '
          f'{row["year"]} W{int(row["week"]):02d} '
          f'{national_dates[0]} to {national_dates[1]}', flush=True)
    v = str(row['weekly_new_cases']).strip()
    if not v.isdecimal() or int(v) < 0:
        raise SystemExit('FAILED: invalid official national weekly case value')
    if not row['source_url'].startswith('https://dvis3.ddc.moph.go.th/'):
        raise SystemExit('FAILED: national KPI missing official DDC source URL')
    row['week_start'], row['week_end'] = start.isoformat(), end.isoformat()
    return row, path


def _read_csv_validated(path, required, description):
    if not path.is_file():
        raise SystemExit(f'FAILED: missing {description}: {path}')
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(required).issubset(reader.fieldnames or []):
            raise SystemExit(f'FAILED: invalid {description} columns: {path}')
        return list(reader)


def validate_regionals(new_period, fresh):
    """Verify the actual DDC KPI exports for 13 regions; never synthesize totals."""
    files = sorted(p for p in SRC.glob('thailand_ddc_regional_*_W*.csv')
                   if REGIONAL_PATTERN.fullmatch(p.name))
    if len(files) != 1:
        raise SystemExit(f'FAILED: expected exactly one fresh regional KPI CSV, got {[p.name for p in files]}')
    path = files[0]
    rows = _read_csv_validated(path, REGIONAL_FIELDS, 'fresh regional KPI CSV')
    if len(rows) != 13:
        raise SystemExit(f'FAILED: expected 13 regional KPI rows, got {len(rows)}')
    file_match = REGIONAL_PATTERN.fullmatch(path.name)
    file_week = (int(file_match.group(1)), int(file_match.group(2)))
    if file_week != tuple(new_period[:2]):
        raise SystemExit('FAILED: regional KPI filename does not match collected week')
    seen = set()
    top5_sums = {}
    for item in fresh:
        key = int(item['health_region'])
        top5_sums[key] = top5_sums.get(key, 0) + int(item['dengue_cases'])
    for row in rows:
        try:
            yr, wk, region = int(row['year']), int(row['week']), int(row['health_region'])
            total = int(row['regional_total_cases'])
        except (ValueError, TypeError, KeyError) as exc:
            raise SystemExit(f'FAILED: invalid regional KPI row: {row!r}: {exc}') from exc
        if (yr, wk) != tuple(new_period[:2]) or not 1 <= region <= 13 or total < 0:
            raise SystemExit(f'FAILED: regional KPI wrong week/region/count: {row!r}')
        if row.get('total_source') not in {'ddc_kpi_tableau_csv', 'ddc_new_cases_kpi'}:
            raise SystemExit(f'FAILED: regional KPI unverified source: {row!r}')
        strictly_verify_fresh_dates(row, 'new regional KPI')
        if period(row)[2:] != tuple(new_period[2:]):
            raise SystemExit(f'FAILED: regional KPI date mismatch for region {region}')
        if region in seen:
            raise SystemExit(f'FAILED: duplicate regional KPI region {region}')
        seen.add(region)
        if top5_sums[region] > total:
            raise SystemExit(f'FAILED: regional KPI {region} below collected Top-5 counts '
                             f'({total} < {top5_sums[region]})')
    if seen != set(range(1, 14)):
        raise SystemExit(f'FAILED: regional KPI coverage missing: {sorted(set(range(1,14))-seen)}')
    print(f'VERIFIED regional KPIs: {new_period[0]} W{new_period[1]:02d}, 13 regions', flush=True)
    return rows, path


def merge_regional_history(fresh_regionals, collector_regionals, provincial_week_keys):
    """Keep old region-weeks, and replace only the newly verified week.

    Collector regional master is backup for pre-existing regional KPI weeks only.
    The regional published master is never silently completed by estimating counts.
    """
    historical_path = DST / REGIONAL_NAME
    old = (_read_csv_validated(historical_path, REGIONAL_FIELDS, 'published regional master')
           if historical_path.exists() else [])
    incoming = {(int(r['year']), int(r['week']), int(r['health_region'])): r
                for r in fresh_regionals}
    latest_week = (int(fresh_regionals[0]['year']), int(fresh_regionals[0]['week']))
    allowed = set(provincial_week_keys)
    merged = {}
    for source, rows in [('published regional master', old),
                         ('collector regional master', collector_regionals)]:
        seen = set()
        for r in rows:
            try:
                key = (int(r['year']), int(r['week']), int(r['health_region']))
                total = int(r['regional_total_cases'])
            except (KeyError, ValueError, TypeError) as exc:
                raise SystemExit(f'FAILED: malformed {source} row: {r!r}: {exc}') from exc
            if key in seen or not 1 <= key[2] <= 13 or total < 0:
                raise SystemExit(f'FAILED: duplicate/invalid {source} regional KPI: {key}')
            seen.add(key)
            if r.get('total_source') not in {'ddc_kpi_tableau_csv','ddc_new_cases_kpi'}:
                raise SystemExit(f'FAILED: regional KPI provenance invalid in {source}: {key}')
            if key[:2] not in allowed:
                raise SystemExit(f'FAILED: regional KPI for unrecognized provincial week: {key}')
            canonical_ddc_period(r)
            if key[:2] != latest_week and key not in merged:
                merged[key] = r
    merged.update(incoming)
    # Regional KPI coverage is required only since switch-over to direct KPI
    # reconciliation, matching the forecasting pipeline's existing requirement.
    required = {(yr, wk, reg) for yr, wk in allowed if (yr, wk) >= (2026, 48)
                for reg in range(1,14)}
    missing = sorted(required-set(merged))
    if missing:
        raise SystemExit(f'FAILED: independently reported regional KPI weeks missing: {missing[:20]}. '
                         'Restore/backfill actual DDC exports; never fabricate regional totals.')
    output = []
    for key, row in sorted(merged.items()):
        a,b = canonical_ddc_period(row)
        norm = {field: row.get(field, '') for field in REGIONAL_FIELDS}
        norm['week_start'],norm['week_end'] = a.isoformat(),b.isoformat()
        output.append(norm)
    return output


def publish_regional_history(rows, fresh_path):
    DST.mkdir(parents=True, exist_ok=True)
    out = DST / REGIONAL_NAME
    temp = out.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=REGIONAL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, out)
    shutil.copy2(fresh_path, DST / fresh_path.name)
    print(f'PUBLISHED regional KPI master: {len(rows)} region-weeks', flush=True)


def publish_national_week(row, fresh_path):
    output = DST / NATIONAL_NAME
    existing=[]
    if output.exists():
        with output.open(encoding='utf-8-sig', newline='') as f:
            existing=list(csv.DictReader(f))
    existing = [r for r in existing if (str(r['year']),str(r['week'])) !=
                (str(row['year']),str(row['week']))]
    existing.append(row)
    existing.sort(key=lambda r:(int(r['year']),int(r['week'])))
    tmp=output.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=NATIONAL_FIELDS)
        w.writeheader()
        w.writerows([{k:r.get(k,'') for k in NATIONAL_FIELDS} for r in existing])
    os.replace(tmp,output)
    shutil.copy2(fresh_path,DST / fresh_path.name)
    print(f'PUBLISHED official national weekly cases: {row["weekly_new_cases"]} '
          f'for {row["year"]} W{int(row["week"]):02d}')


def main():
    collected=read_records(SRC / NAME)
    check_records(collected,'collector master')

    # This directory normally has ONE weekly CSV generated by this Actions run.
    # Avoid using max(master) because an existing provisional future week may
    # already be preserved in the restored master.
    files=sorted(p for p in SRC.glob('thailand_ddc_summary_*_W*.csv') if PATTERN.fullmatch(p.name))
    if len(files)!=1:
        raise SystemExit(f'FAILED: expected exactly one newly generated weekly CSV, found {len(files)}: {[p.name for p in files]}')
    weekly=files[0]
    fresh=read_records(weekly)
    check_records(fresh,'new weekly CSV',require_complete=True)
    for item in fresh:
        strictly_verify_fresh_dates(item, 'new provincial CSV')
    new_period=period(fresh[0])
    filename=PATTERN.fullmatch(weekly.name)
    if int(filename.group(1))!=new_period[0] or int(filename.group(2))!=new_period[1]:
        raise SystemExit(f'FAILED: weekly filename does not match its reporting period: {weekly.name}, {new_period}')

    relevant=[r for r in collected if period(r)[:2]==new_period[:2]]
    check_records(relevant,'collector current week',require_complete=True)
    if len(relevant)!=len(fresh) or {record_key(r):record_values(r) for r in relevant}!={record_key(r):record_values(r) for r in fresh}:
        raise SystemExit('FAILED: new weekly CSV does not match collector master records')

    national_row, national_path = validated_national_week(new_period)
    fresh_regionals, regional_path = validate_regionals(new_period, fresh)

    # Preflight existing national master BEFORE any provincial output is replaced.
    existing_national = DST / NATIONAL_NAME
    if existing_national.exists():
        with existing_national.open(encoding='utf-8-sig', newline='') as handle:
            rdr = csv.DictReader(handle)
            if not set(NATIONAL_FIELDS).issubset(rdr.fieldnames or []):
                raise SystemExit('FAILED: existing official national summary schema incorrect')
            for old in rdr:
                try:
                    int(old['year']); int(old['week']); int(old['weekly_new_cases'])
                except (KeyError, ValueError, TypeError) as err:
                    raise SystemExit(f'FAILED: corrupt existing national summary: {err}') from err
    historical=read_records(DST / NAME)
    if historical:
        check_records(historical,'published master')
    # Preserve every previous period, including higher-numbered provisional weeks.
    retained=[r for r in historical if period(r)[:2]!=new_period[:2]]
    retained_keys={period(r)[:2] for r in retained}
    # Recover older collector periods only if absent in published master.
    recovered=[r for r in collected if period(r)[:2]!=new_period[:2] and period(r)[:2] not in retained_keys]
    merged=retained+recovered+fresh
    check_records(merged,'merged historical master')
    # Standardize the published master to ISO after validation, for all readers.
    for r in merged:
        a, b = canonical_ddc_period(r)
        r['week_start'] = a.isoformat()
        r['week_end'] = b.isoformat()
    merged.sort(key=lambda r:(r['week_start'],int(r['health_region']),r['province_th']))
    collector_regional_path = SRC / REGIONAL_NAME
    collector_regionals = (_read_csv_validated(collector_regional_path, REGIONAL_FIELDS,
                          'collector regional master') if collector_regional_path.exists() else [])
    regional_history = merge_regional_history(fresh_regionals, collector_regionals,
        {period(r)[:2] for r in merged})

    DST.mkdir(parents=True,exist_ok=True)
    output=DST / NAME
    temp=output.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        w.writeheader();w.writerows([{c:r.get(c,'') for c in FIELDS} for r in merged])
    os.replace(temp,output)
    shutil.copy2(weekly,DST / weekly.name)
    publish_national_week(national_row, national_path)
    publish_regional_history(regional_history, regional_path)
    print(f'VALIDATED new collection: {new_period}, {len(fresh)} rows / 13 regions')
    print(f'PUBLISHED cumulative master: {len(merged)} rows, {len({period(r)[:2] for r in merged})} weeks')
    print('Old weeks (including any newer provisional week) preserved unless explicitly re-collected.')


if __name__=='__main__':
    main()
