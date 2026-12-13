import os
from selenium.webdriver.chrome.service import Service
import csv
import json
import re
import shutil
import time
from datetime import date, timedelta, datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from selenium import webdriver
from selenium.common.exceptions import (WebDriverException, TimeoutException,
                                        ElementClickInterceptedException,
                                        StaleElementReferenceException, NoSuchWindowException)
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait

URL = ('https://dvis3.ddc.moph.go.th/t/DDC_CENTER_DOE/views/'
       'DDS_Public_Weekly_Situation/sheet3?:showVizHome=no&:toolbar=yes&:embed=no')
ROOT = Path(__file__).resolve().parent / 'ddc_selenium_output'
RECORDS = ROOT / 'click_recordings'
DOWNLOADS = ROOT / 'downloads'
ARCHIVE = ROOT / 'raw_summary'
DEBUG = ROOT / 'debug'
for p in (ROOT, DOWNLOADS, ARCHIVE, RECORDS, DEBUG):
    p.mkdir(parents=True, exist_ok=True)
REGIONS = list(range(1, 14))
FIELDS = ['year', 'week', 'week_start', 'week_end', 'health_region',
          'province_th', 'dengue_cases', 'source_status']
REGION_FIELDS = ['year', 'week', 'week_start', 'week_end', 'health_region',
                 'regional_total_cases', 'total_source']
NATIONAL_FIELDS = ['year','week','week_start','week_end','weekly_new_cases','source_url','recorded_at']
MONTHS = {'มกราคม': 1, 'กุมภาพันธ์': 2, 'มีนาคม': 3, 'เมษายน': 4,
          'พฤษภาคม': 5, 'มิถุนายน': 6, 'กรกฎาคม': 7, 'สิงหาคม': 8,
          'กันยายน': 9, 'ตุลาคม': 10, 'พฤศจิกายน': 11, 'ธันวาคม': 12}



def driver_start():
    opts = Options()

    opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--window-size=1920,1080")
    opts.add_argument("--force-device-scale-factor=1")

    opts.add_experimental_option("prefs", {
        "download.default_directory": str(DOWNLOADS.resolve()),
        "download.prompt_for_download": False,
        "download.directory_upgrade": True,
        "safebrowsing.enabled": True,
    })

    chrome_binary = os.environ.get("CHROME_BINARY")
    driver_binary = os.environ.get("CHROMEDRIVER_BINARY")

    if chrome_binary:
        opts.binary_location = chrome_binary

    if driver_binary:
        driver = webdriver.Chrome(
            service=Service(executable_path=driver_binary),
            options=opts
        )
    else:
        driver = webdriver.Chrome(options=opts)

    driver.execute_cdp_cmd(
        "Page.setDownloadBehavior",
        {
            "behavior": "allow",
            "downloadPath": str(DOWNLOADS.resolve())
        }
    )
    return driver


def filter_value(d, zone):
    """Read filter from a fresh DOM element; tolerate a short Tableau redraw."""
    from selenium.common.exceptions import StaleElementReferenceException
    last = None
    for _ in range(5):
        try:
            return d.find_element(By.CSS_SELECTOR, f'#{zone} .tabComboBoxName').text.strip()
        except (StaleElementReferenceException, WebDriverException) as exc:
            last = exc
            time.sleep(0.25)
    raise last


def parse_week(label):
    """Accept same-month or cross-month Thai week labels, including Buddhist year."""
    # Example: 42 : 11 - 17 ตุลาคม 2569
    # Example: 1 : 28 ธันวาคม 2568 - 3 มกราคม 2569
    week_match = re.match(r'\s*(\d+)\s*:', label)
    if not week_match:
        raise ValueError(f'Cannot read week number from {label!r}')
    week = int(week_match.group(1))
    text = label.split(':', 1)[1].strip()
    mm = '|'.join(MONTHS)
    same = re.fullmatch(rf'(\d{{1,2}})\s*[-–]\s*(\d{{1,2}})\s+({mm})\s+(\d{{4}})', text)
    if same:
        d1, d2, month, byear = same.groups()
        start = date(int(byear)-543, MONTHS[month], int(d1))
        end = date(int(byear)-543, MONTHS[month], int(d2))
    else:
        mixed = re.fullmatch(
            rf'(\d{{1,2}})\s+({mm})(?:\s+(\d{{4}}))?\s*[-–]\s*'
            rf'(\d{{1,2}})\s+({mm})\s+(\d{{4}})', text)
        if not mixed:
            raise ValueError(f'Unrecognized Thai reporting period: {label!r}')
        sd, sm, sy, ed, em, ey = mixed.groups()
        end = date(int(ey)-543, MONTHS[em], int(ed))
        start_year = int(sy)-543 if sy else end.year - (1 if MONTHS[sm] > end.month else 0)
        start = date(start_year, MONTHS[sm], int(sd))
    duration = (end - start).days + 1
    if not 1 <= duration <= 7 or (start.year != end.year):
        raise ValueError(f'DDC reporting period not 1..7 days within a year: {start} to {end}')
    if duration < 7 and not (start.month == 1 and start.day == 1 or
                             end.month == 12 and end.day == 31):
        raise ValueError(f'Short period is not a year-boundary DDC week: {start} to {end}')
    return week, start, end



def reporting_cutoff():
    """The most recent Saturday whose full week has had Sunday morning to publish.

    DDC daily updates are reportedly available the following morning. Use a
    conservative 10:00 Thailand-time publication cutoff; schedule at 11:00.
    This is a safeguard, NOT proof that DDC has finished publishing.
    """
    now = datetime.now(ZoneInfo('Asia/Bangkok'))
    effective_day = now.date() if now.hour >= 10 else now.date() - timedelta(days=1)
    # Last Saturday strictly before effective_day, i.e. only finished weeks.
    days_since_saturday = (effective_day.weekday() - 5) % 7
    if days_since_saturday == 0:
        days_since_saturday = 7
    cutoff = effective_day - timedelta(days=days_since_saturday)
    # A Dec 31 DDC period is complete on Jan 1 even if Dec 31 was not Saturday.
    # Accept it as an eligible completed report, without accepting any future week.
    prior_dec31 = date(effective_day.year-1, 12, 31)
    if effective_day > prior_dec31 and cutoff < prior_dec31:
        cutoff = prior_dec31
    return now, cutoff


def activate_custom_week_mode(d):
    """Open the recorded Tableau parameter control (role=button, NOT combobox)."""
    control_css = '#tableau_base_widget_ParameterControl_0 [role="button"].tabComboBox'
    control = WebDriverWait(d, 30).until(lambda drv: next(
        (el for el in drv.find_elements(By.CSS_SELECTOR, control_css) if el.is_displayed()), None))
    if 'เลือกสัปดาห์เอง' in (control.get_attribute('aria-label') or ''):
        print('Custom week mode already selected')
        return
    control.click()
    menu_xpath = ('//*[@role="menu" and @aria-label="เลือกช่วงสัปดาห์"]'
                  '//*[@role="menuitem"][.//*[normalize-space(text())="เลือกสัปดาห์เอง"]]')
    option = WebDriverWait(d, 15).until(lambda drv: next(
        (el for el in drv.find_elements(By.XPATH, menu_xpath) if el.is_displayed()), None))
    try:
        option.click()
    except WebDriverException:
        d.execute_script('arguments[0].click()', option)
    WebDriverWait(d, 20).until(lambda drv: any(
        'เลือกสัปดาห์เอง' in (el.get_attribute('aria-label') or '')
        for el in drv.find_elements(By.CSS_SELECTOR, control_css) if el.is_displayed()))
    time.sleep(1.5)
    print('Week selection mode verified: เลือกสัปดาห์เอง')


def select_latest_completed_week(d):
    """Always choose an explicitly listed, *completed* Tableau week.

    Never trust the dashboard's default current week, even if parseable.
    Optional DDC_TARGET_WEEK_END=YYYY-MM-DD is for controlled manual backfills.
    """
    zone = 'tabZoneId7'
    now, cutoff = reporting_cutoff()
    override = os.environ.get('DDC_TARGET_WEEK_END','').strip()
    if override:
        target = date.fromisoformat(override)
        if target.weekday() != 5 and (target.month, target.day) != (12,31):
            raise ValueError('DDC_TARGET_WEEK_END must be a Saturday or Dec 31 partial-week end')
        if target > cutoff:
            raise ValueError(f'Target {target} not safe to collect yet; cutoff {cutoff}')
        cutoff = target
    print(f'Thailand local time {now.isoformat()}, most recent allowed Saturday {cutoff}')
    combo = WebDriverWait(d, 15).until(
        lambda drv: next((e for e in drv.find_elements(
            By.CSS_SELECTOR, f'#{zone} [role="combobox"]') if e.is_displayed()), None))
    combo.click()
    time.sleep(1)
    found = []
    for css in ('[role="listbox"] [role="option"] a[title]',):
        for el in d.find_elements(By.CSS_SELECTOR, css):
            try:
                if not el.is_displayed():continue
                label = ' '.join((el.get_attribute('title') or el.text).split())
                if not re.match(r'^\d{1,2}\s*:', label):continue
                week,start,end = parse_week(label)
                found.append((end,start,week,label,el))
            except (ValueError,WebDriverException):
                continue
    choices = [{'label':r[3],'start':r[1].isoformat(),'end':r[0].isoformat()} for r in found]
    (RECORDS / 'week_dropdown_options.json').write_text(
        json.dumps(choices,ensure_ascii=False,indent=2),encoding='utf-8')
    eligible=[r for r in found if (r[0] == cutoff if override else r[0] <= cutoff)]
    if not eligible:
        d.save_screenshot(str(ROOT / 'debug_no_completed_week.png'))
        raise RuntimeError(f'No eligible completed week found through {cutoff}; check dashboard dropdown')
    # Avoid skipping a year-end short week when the next January week is
    # already available. Choose the oldest uncollected period AFTER the last
    # published date. The cloud scheduler remains external.
    history_path = ROOT / 'thailand_ddc_weekly_master.csv'
    last_published_end = None
    if history_path.is_file() and not override:
        with history_path.open(encoding='utf-8-sig', newline='') as f:
            history = list(csv.DictReader(f))
        if history:
            last_published_end = max(date.fromisoformat(r['week_end']) for r in history)
    eligible_after = [r for r in eligible if last_published_end is not None and r[1] == last_published_end+timedelta(days=1)]
    newest_end = min(r[0] for r in eligible_after) if eligible_after else max(r[0] for r in eligible)
    chosen=[r for r in eligible if r[0]==newest_end]
    chosen.sort(key=lambda r:len(r[4].text))
    end,start,week,label,element=chosen[0]
    print(f'Selecting DDC completed week {label!r}: {start} to {end}')
    try:
        element.click()
    except WebDriverException:
        d.execute_script('arguments[0].click()',element)
    WebDriverWait(d, 25).until(
        lambda drv: safe_week_matches(drv,zone,week,start,end))
    time.sleep(2)
    return filter_value(d,zone),week,start,end


def safe_week_matches(d,zone,week,start,end):
    try:
        return parse_week(filter_value(d,zone))==(week,start,end)
    except (ValueError,WebDriverException):
        return False


def choose_all_regions(d):
    """Choose the actual nationwide selection in the Tableau Health Region filter.

    Do not assume 13 regional KPI values sum to the verified national KPI.
    The selector label may differ across Tableau deployments; reject unknown labels.
    """
    zone = 'tabZoneId31'
    patterns = (
        r'^(?:all(?: regions?| health regions?)?|all values|\(all\))$',
        r'^(?:ทั้งหมด|ทุกเขตสุขภาพ|ทุกเขต|ทุกภูมิภาค|รวมทุกเขตสุขภาพ|เขตสุขภาพทั้งหมด)$',
    )
    def national_label(value):
        compact = re.sub(r'\s+', ' ', value or '').strip().casefold()
        return any(re.fullmatch(pat, compact, flags=re.I) for pat in patterns)

    if national_label(filter_value(d, zone)):
        print('  National region filter already selected:', filter_value(d, zone))
        return
    d.find_element(By.CSS_SELECTOR, f'#{zone} [role="combobox"]').click()
    time.sleep(.7)
    options = [el for el in d.find_elements(By.CSS_SELECTOR, '[role="listbox"] *')
               if el.is_displayed() and national_label(el.text)]
    options.sort(key=lambda e: len(e.text.strip()))
    if not options:
        # Save evidence rather than guessing a menu item and publishing wrong figures.
        observed = [e.text.strip() for e in d.find_elements(By.CSS_SELECTOR, '[role="listbox"] *')
                    if e.is_displayed() and e.text.strip()]
        d.save_screenshot(str(DEBUG / 'missing_all_regions_selector.png'))
        raise RuntimeError('Unable to identify All Regions Tableau option. '
                           f'Visible dropdown labels: {observed[:50]!r}')
    opt = options[0]
    try:
        opt.click()
    except WebDriverException:
        d.execute_script('arguments[0].click()', opt)
    WebDriverWait(d, 25).until(lambda drv: national_label(filter_value(drv, zone)))
    time.sleep(2.5)
    print('  National region filter VERIFIED:', filter_value(d, zone))


def national_total_from_dashboard(d, main_handle, year, week):
    """Obtain official nationwide new-case KPI under an authenticated ALL selection."""
    before = {(q.name, q.stat().st_size, q.stat().st_mtime_ns)
              for q in DOWNLOADS.glob('*.csv')}
    canvas = 'div[id^="view2933910580923611970_4304838864410209590"] canvas.tabCanvas'
    try:
        open_view_data(d, main_handle, expected_names=None, region=0,
                       canvas_selector=canvas, click_fraction=(0.81, 0.50),
                       expected_rows=1)
        download_summary(d)
        exported = wait_new_csv(before)
        count = parse_regional_total_csv(exported)   # strict one-row count_report validator
        shutil.copy2(exported, ARCHIVE / f'{year}_W{week:02d}_national_new_cases.csv')
        return count
    finally:
        _close_unverified_popup(d, main_handle)
        dismiss_overlay(d)


def save_national_csv(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=NATIONAL_FIELDS)
        writer.writeheader()
        writer.writerows([{k:r.get(k,'') for k in NATIONAL_FIELDS} for r in rows])
    temp.replace(path)


def write_national_master(rows, year, week):
    path = ROOT / 'thailand_ddc_national_weekly_master.csv'
    old = []
    if path.exists():
        with path.open(encoding='utf-8-sig', newline='') as f:
            old = list(csv.DictReader(f))
    old = [r for r in old if (str(r['year']), str(r['week'])) != (str(year), str(week))]
    old.extend(rows)
    old.sort(key=lambda r:(int(r['year']), int(r['week'])))
    save_national_csv(path, old)
    print('NATIONAL MASTER updated:', path)


def choose_region(d, number):
    target = f'เขตสุขภาพ{number}'
    if filter_value(d, 'tabZoneId31') == target:
        return
    d.find_element(By.CSS_SELECTOR, '#tabZoneId31 [role="combobox"]').click()
    time.sleep(.5)
    # Target the dropdown's listbox, not matching text in filter header.
    option_xpath = ('//*[@role="listbox"]//*[normalize-space(text())="' + target + '"]')
    options = [el for el in d.find_elements(By.XPATH, option_xpath) if el.is_displayed()]
    if len(options) != 1:
        # Many Tableau quick filters expose a visible search input.
        candidates = []
        for el in d.find_elements(By.CSS_SELECTOR, 'input'):
            try:
                r = el.rect
                if el.is_displayed() and r['x'] > 800 and r['y'] < 180:
                    candidates.append(el)
            except WebDriverException:
                pass
        if len(candidates) == 1:
            candidates[0].clear()
            candidates[0].send_keys(target)
            time.sleep(.5)
            options = [el for el in d.find_elements(By.XPATH, option_xpath) if el.is_displayed()]
    if len(options) == 1:
        try:
            options[0].click()
        except WebDriverException:
            d.execute_script('arguments[0].click()', options[0])
    else:
        raise RuntimeError(f'Cannot automatically select {target}; manual fallback disabled.')
    WebDriverWait(d, 15).until(lambda drv: filter_value(drv, 'tabZoneId31') == target)
    time.sleep(2.5)
    print('  Verified:', target)


def chart_provinces(d):
    """Read actual displayed Top-5 labels, not expected hardcoded numbers."""
    lines = [x.strip() for x in d.find_element(By.TAG_NAME, 'body').text.splitlines()
             if x.strip()]
    try:
        first = lines.index('ไข้เลือดออก(รวม)') + 1
    except ValueError:
        raise RuntimeError('Cannot find selected dengue label in chart text')
    stops = {'0-4', 'Mark selected.', 'Mark unselected.', 'Undo', 'Redo', 'Revert'}
    last = next((i for i in range(first, len(lines)) if lines[i] in stops), len(lines))
    names = list(dict.fromkeys(x for x in lines[first:last]
                               if x not in stops and not x.startswith('Mark ')))
    if not 1 <= len(names) <= 5:
        raise RuntimeError(f'Could not identify actual chart province labels: {names!r}')
    return names


def parse_regional_total_csv(csv_path):
    """Parse the recorded Tableau WK_New_Case_Count_data.csv export.

    The official KPI export contains exactly one `count_report` integer row.
    Never infer the value from top-five counts or accept a multirow export.
    """
    with Path(csv_path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or [x.strip() for x in reader.fieldnames] != ['count_report']:
            raise ValueError(f'Wrong regional KPI CSV columns: {reader.fieldnames}')
        rows = list(reader)
    if len(rows) != 1:
        raise ValueError(f'Expected exactly one regional KPI row, got {len(rows)}')
    value = str(rows[0]['count_report']).strip().replace(',', '')
    if not value.isdecimal():
        raise ValueError(f'Invalid regional new-case total: {value!r}')
    return int(value)


def regional_total_from_dashboard(d, main_handle, region, year, week):
    """Download the *recorded* regional-new-cases Tableau worksheet CSV.

    This KPI canvas/relative click is grounded in the user's Selenium recording.
    Uses the same Tableau Download -> Data -> Summary workflow as the Top-5.
    """
    canvas = 'div[id^="view2933910580923611970_4304838864410209590"] canvas.tabCanvas'
    before = {(q.name, q.stat().st_size, q.stat().st_mtime_ns)
              for q in DOWNLOADS.glob('*.csv')}
    try:
        popup = open_view_data(
            d, main_handle, expected_names=None, region=region,
            canvas_selector=canvas, click_fraction=(0.81, 0.50), expected_rows=1,
        )
        download_summary(d)
        exported = wait_new_csv(before)
        total = parse_regional_total_csv(exported)
        archive_name = f'{year}_W{week:02d}_region_{region:02d}_new_cases.csv'
        shutil.copy2(exported, ARCHIVE / archive_name)
        return total
    finally:
        _close_unverified_popup(d, main_handle)
        dismiss_overlay(d)


def save_regional_csv(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=REGION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_regional_master(rows, year, week):
    path = ROOT / 'thailand_ddc_regional_totals_master.csv'
    old = []
    if path.exists():
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != REGION_FIELDS:
                raise ValueError(
                    f'Invalid regional master header: {reader.fieldnames!r}. '
                    'Check for unresolved Git merge conflict markers (<<<<<<<, =======, >>>>>>>). '
                    'Regional master was not overwritten.'
                )
            old = list(reader)
        for line_no, record in enumerate(old, 2):
            if None in record or any(not str(record.get(k) or '').strip() for k in REGION_FIELDS):
                raise ValueError(f'Malformed regional master row {line_no}: {record!r}')
    old = [r for r in old if (str(r['year']), str(r['week'])) != (str(year), str(week))]
    old.extend(rows)
    old.sort(key=lambda r: (int(r['year']), int(r['week']), int(r['health_region'])))
    save_regional_csv(path, old)
    print('REGIONAL MASTER updated:', path)


def dismiss_overlay(d):
    """Close transient Tableau overlay, re-locating elements after DOM redraws.

    Tableau destroys/recreates popup elements after a Summary download. Never
    retain an element across refresh or allow stale references to abort a
    verified extraction unless the overlay remains genuinely blocking.
    """
    selector = '[data-tb-test-id="Dialog-Provider-Dialog-Glass"]'

    def overlays_present(driver):
        # Fetch a FRESH element list on every poll. Stale elements mean a redraw,
        # not necessarily an overlay that is still present.
        from selenium.common.exceptions import StaleElementReferenceException
        try:
            return any(el.is_displayed() for el in driver.find_elements(By.CSS_SELECTOR, selector))
        except StaleElementReferenceException:
            return True  # retry on next poll

    if not overlays_present(d):
        return
    ActionChains(d).send_keys(Keys.ESCAPE).perform()
    try:
        WebDriverWait(d, 4, poll_frequency=0.2).until(
            lambda driver: not overlays_present(driver))
        return
    except TimeoutException:
        pass
    for _ in range(4):
        try:
            # Re-fetch from live DOM immediately before interacting.
            live = [e for e in d.find_elements(By.CSS_SELECTOR, selector) if e.is_displayed()]
            if not live:
                return
            live[0].click()
        except WebDriverException:
            pass  # DOM redraw: re-find, do not reuse the prior element
        try:
            WebDriverWait(d, 2, poll_frequency=0.2).until(
                lambda driver: not overlays_present(driver))
            return
        except TimeoutException:
            pass
    if overlays_present(d):
        raise RuntimeError('Tableau overlay remained visible after cleanup attempts')


def _click_visible(d, selectors, timeout=4):
    """Find an actual clickable ancestor rather than Tableau's inner text span."""
    finish = time.time() + timeout
    while time.time() < finish:
        for how, selector in selectors:
            for el in d.find_elements(how, selector):
                try:
                    if not el.is_displayed():
                        continue
                    target = d.execute_script('''
                        let e=arguments[0];
                        return e.closest('button,[role="button"],[role="menuitem"],a') || e;
                    ''', el)
                    if not target.is_enabled():
                        continue
                    try:
                        target.click()
                    except ElementClickInterceptedException:
                        d.execute_script('arguments[0].click()', target)
                    return True
                except WebDriverException:
                    continue
        time.sleep(.2)
    return False


def _diagnose_popup(d, region, attempt, reason):
    """Keep a snapshot for GitHub Actions debugging; no data is accepted here."""
    label = f'region_{region:02d}_attempt_{attempt}'
    try:
        d.save_screenshot(str(DEBUG / f'{label}.png'))
    except WebDriverException as exc:
        print(f'  Debug screenshot unavailable: {exc}', flush=True)
    try:
        (DEBUG / f'{label}.html').write_text(d.page_source, encoding='utf-8')
        (DEBUG / f'{label}.txt').write_text(reason, encoding='utf-8')
    except (WebDriverException, OSError) as exc:
        print(f'  Debug HTML unavailable: {exc}', flush=True)


def _wait_for_complete_summary_grid(d, expected_count, timeout=90):
    """Wait for real Tableau rows, not merely the visible but empty grid shell.

    Require two consecutive polls with an exact row count. Any other count is
    a retry/timeout, NEVER a valid export. CSV province names are checked later.
    """
    selector = '[data-tb-test-id="dataPreviewArea-data-grid"]'
    last_count = None
    last_logged = None
    consecutive = 0
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            grids = [el for el in d.find_elements(By.CSS_SELECTOR, selector)
                     if el.is_displayed()]
            if grids:
                attr = grids[0].get_attribute('aria-rowcount')
                rowcount = int(attr) if attr is not None else None
                count = max(0, rowcount - 1) if rowcount is not None else None
                if count != last_logged:
                    print(f'  Tableau Summary loading: {count} / {expected_count} provinces',
                          flush=True)
                    last_logged = count
                if count == expected_count:
                    consecutive += 1
                    if consecutive >= 2:
                        return
                else:
                    consecutive = 0
                last_count = count
            else:
                consecutive = 0
        except (WebDriverException, ValueError, TypeError):
            # The grid is often discarded and recreated during an asynchronous redraw.
            consecutive = 0
        time.sleep(1)
    raise TimeoutException(
        f'Tableau Summary remained incomplete for {timeout}s: '
        f'{last_count} provinces in grid; chart expects {expected_count}. '
        'No data accepted.')


def _close_unverified_popup(d, main_handle):
    """Close only secondary windows; keep the original Tableau tab alive."""
    for handle in list(d.window_handles):
        if handle == main_handle:
            continue
        try:
            d.switch_to.window(handle)
            d.close()
        except (WebDriverException, NoSuchWindowException):
            pass
    d.switch_to.window(main_handle)


def open_view_data(d, main_handle, expected_names, region=None, attempts=3,
                   canvas_selector=None, click_fraction=(0.93, 0.42), expected_rows=None):
    """Open Tableau View Data and wait for its actual Summary rows.

    Retries redraw / slow popup loading without weakening downstream CSV checks.
    """
    if region is None:
        region = 0
    last_error = None
    for attempt in range(1, attempts + 1):
        print(f'  View Data attempt {attempt}/{attempts}', flush=True)
        try:
            return _open_view_data_once(d, main_handle, expected_names,
                canvas_selector=canvas_selector, click_fraction=click_fraction,
                expected_rows=expected_rows)
        except (WebDriverException, RuntimeError, ValueError) as exc:
            last_error = exc
            print(f'  View Data attempt {attempt} failed: {exc}', flush=True)
            _diagnose_popup(d, region, attempt, str(exc))
            _close_unverified_popup(d, main_handle)
            if attempt < attempts:
                time.sleep(min(2 * attempt, 6))
    raise RuntimeError(
        f'View Data could not load verified Summary rows after {attempts} '
        f'attempts (region {region}): {last_error}. No data accepted.')


def _open_view_data_once(d, main_handle, expected_names,
                         canvas_selector=None, click_fraction=(0.93, 0.42), expected_rows=None):
    d.switch_to.window(main_handle)
    dismiss_overlay(d)
    existing = set(d.window_handles)

    # These worksheet and button identifiers came from the user's successful
    # click recording, NOT from guessed page coordinates.
    if canvas_selector is None:
        canvas_selector = (
            'div[id^="view2933910580923611970_2773759141178081259"] '
            'canvas.tabCanvas'
        )
    canvas = WebDriverWait(d, 15).until(
        lambda drv: next((x for x in drv.find_elements(By.CSS_SELECTOR, canvas_selector)
                          if x.is_displayed()), None)
    )

    # Two independently successful MANUAL Region 7 recordings:
    # (0.9228, 0.3349), (0.9396, 0.5000) relative to worksheet.
    # Aim between them, at x=93%, y=42%.
    # IMPORTANT: getBoundingClientRect gives viewport coordinates for CDP.
    # Selenium WebElement.rect can use page coordinates and is less appropriate here.
    rect = d.execute_script("""
        const r = arguments[0].getBoundingClientRect();
        return {x:r.x, y:r.y, width:r.width, height:r.height};
    """, canvas)
    x = round(rect['x'] + rect['width'] * click_fraction[0])
    y = round(rect['y'] + rect['height'] * click_fraction[1])
    print(f'  Clicking Tableau worksheet at ({x}, {y}), '
          f'fraction={click_fraction}', flush=True)
    for kind, extra in [
        ('mouseMoved', {}),
        ('mousePressed', {'button': 'left', 'clickCount': 1}),
        ('mouseReleased', {'button': 'left', 'clickCount': 1}),
    ]:
        d.execute_cdp_cmd('Input.dispatchMouseEvent',
                          {'type': kind, 'x': x, 'y': y, **extra})
        time.sleep(.12)
    time.sleep(1.3)

    # Recorded exact Tableau toolbar and menu data-test IDs.
    toolbar = (By.CSS_SELECTOR,
               'button[data-tb-test-id="viz-viewer-toolbar-button-download"]')
    if not _click_visible(d, [toolbar], timeout=10):
        d.save_screenshot(str(ROOT / 'debug_no_tableau_download.png'))
        raise RuntimeError('Unable to click the recorded Tableau toolbar Download button.')
    print('  Tableau Download menu opened.')

    item = (By.CSS_SELECTOR,
            '[data-tb-test-id="download-flyout-download-data-MenuItem"]')
    if not _click_visible(d, [item], timeout=10):
        d.save_screenshot(str(ROOT / 'debug_download_menu.png'))
        raise RuntimeError('Unable to choose Data from the Tableau Download menu.')
    print('  Data menu item clicked; waiting for View Data popup...')

    WebDriverWait(d, 60).until(
        lambda drv: bool(set(drv.window_handles) - existing))
    new_handles = set(d.window_handles) - existing
    if len(new_handles) != 1:
        raise RuntimeError(f'Expected one Tableau View Data popup, found {len(new_handles)}')
    popup = next(iter(new_handles))
    d.switch_to.window(popup)
    print('  View Data popup opened; waiting for Summary rows...', flush=True)
    row_count = expected_rows if expected_rows is not None else len(expected_names)
    _wait_for_complete_summary_grid(d, row_count, timeout=90)
    print(f'  Summary grid VERIFIED: {row_count} rows.', flush=True)
    return popup


def download_summary(d):
    # Verify Summary is selected; click its sidebar entry when available.
    summary = [el for el in d.find_elements(By.XPATH,
               '//*[normalize-space(text())="Summary"]') if el.is_displayed()]
    if summary:
        try:
            summary[-1].click()
        except WebDriverException:
            pass
    time.sleep(.5)
    # The View Data window's top-right Download control.
    buttons = d.find_elements(By.CSS_SELECTOR, 'button[data-tb-test-id="download-data-Button"]')
    buttons = [b for b in buttons if b.is_displayed()]
    if not buttons:
        raise RuntimeError('Summary Download button not found')
    try:
        buttons[0].click()
    except WebDriverException:
        d.execute_script('arguments[0].click()', buttons[0])
    print('  Summary CSV download requested.')


def wait_new_csv(before, timeout=90):
    end = time.time() + timeout
    while time.time() < end:
        downloads = list(DOWNLOADS.glob('*.crdownload'))
        candidates = [p for p in DOWNLOADS.glob('*.csv')
                      if (p.name, p.stat().st_size, p.stat().st_mtime_ns) not in before]
        if candidates and not downloads:
            p = max(candidates, key=lambda v: v.stat().st_mtime_ns)
            size = p.stat().st_size
            time.sleep(.5)
            if p.stat().st_size == size:
                return p
        time.sleep(.5)
    raise RuntimeError(f'Summary CSV did not finish downloading within {timeout} seconds')


def parse_summary(csv_path, year, week, start, end, region):
    with csv_path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        headers = set(reader.fieldnames or [])
        if not {'chw', 'count_report'}.issubset(headers):
            raise ValueError(f'Not a Summary export: columns={reader.fieldnames}')
        rows = []
        for rec in reader:
            province = (rec.get('chw') or '').strip()
            number = (rec.get('count_report') or '').strip().replace(',', '')
            if not province or province.lower() in {'total', 'grand total', 'รวม'}:
                continue
            if not number.isdigit():
                raise ValueError(f'Invalid count for {province}: {number!r}')
            rows.append({'year': year, 'week': week, 'week_start': start.isoformat(),
                         'week_end': end.isoformat(), 'health_region': region,
                         'province_th': province, 'dengue_cases': int(number),
                         'source_status': 'tableau_summary'})
    if not 1 <= len(rows) <= 5 or len({r['province_th'] for r in rows}) != len(rows):
        raise ValueError(f'Unexpected Summary rows for region {region}: {rows}')
    return rows


def save_csv(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_master(rows, year, week):
    path = ROOT / 'thailand_ddc_weekly_master.csv'
    old = []
    if path.exists():
        with path.open(encoding='utf-8-sig', newline='') as f:
            old = list(csv.DictReader(f))
    old = [r for r in old if (str(r['year']), str(r['week'])) != (str(year), str(week))]
    old.extend(rows)
    old.sort(key=lambda r: (int(r['year']), int(r['week']), int(r['health_region']), r['province_th']))
    save_csv(path, old)
    print('MASTER updated:', path)


# ============================================================
# FULLY AUTOMATIC FILTER SELECTION (HEADLESS)
# ============================================================
def choose_disease(d):
    """Select the exact Dengue combined filter without user interaction."""
    target = 'ไข้เลือดออก(รวม)'
    zone = 'tabZoneId30'
    if filter_value(d, zone) == target:
        print('Disease already selected:', target)
        return
    combobox = WebDriverWait(d, 30).until(
        lambda drv: next((e for e in drv.find_elements(
            By.CSS_SELECTOR, f'#{zone} [role="combobox"]') if e.is_displayed()), None)
    )
    combobox.click()
    time.sleep(0.8)
    xpath = '//*[@role="listbox"]//*[normalize-space(.)="ไข้เลือดออก(รวม)"]'
    options = [el for el in d.find_elements(By.XPATH, xpath) if el.is_displayed()]
    # Prefer the smallest visible DOM element with the exact text.
    options.sort(key=lambda el: len(el.text))
    if not options:
        d.save_screenshot(str(ROOT / 'debug_disease_dropdown.png'))
        raise RuntimeError('Dengue (combined) option not found; see debug_disease_dropdown.png')
    clicked = False
    for opt in options:
        try:
            opt.click()
            clicked = True
            break
        except WebDriverException:
            try:
                d.execute_script('arguments[0].click()', opt)
                clicked = True
                break
            except WebDriverException:
                continue
    if not clicked:
        raise RuntimeError('Cannot click Dengue (combined) option')
    WebDriverWait(d, 25).until(lambda drv: filter_value(drv, zone) == target)
    time.sleep(2)
    print('Disease verified:', target)


def set_filters_automatically(d):
    """Switch to custom period, select completed week, then disease."""
    initial_week = filter_value(d,'tabZoneId7')
    activate_custom_week_mode(d)
    week_label,week,start,end=select_latest_completed_week(d)
    choose_disease(d)
    if not safe_week_matches(d,'tabZoneId7',week,start,end):
        raise RuntimeError('Disease selection changed chosen reporting week')
    now,_=reporting_cutoff()
    manifest={
        'run_at_thailand':now.isoformat(timespec='seconds'),
        'headless':True,'disease':filter_value(d,'tabZoneId30'),
        'initial_week_label':initial_week,'selected_week_label':week_label,
        'week_selection_method':'custom_latest_completed_week',
        'year':start.year,'week':week,
        'week_start':start.isoformat(),'week_end':end.isoformat(),
        'health_regions_requested':REGIONS,
    }
    with (RECORDS / f'automatic_selection_{datetime.now():%Y%m%d_%H%M%S}.json').open('w',encoding='utf-8') as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2)
    print('Auto-selected filters:',manifest)
    return week,start,end


def main():
    driver = driver_start()
    results = []
    successful = []
    regional_results = []
    weekly_path = None
    main_handle = None
    try:
        driver.get(URL)
        WebDriverWait(driver, 45).until(
            lambda d: bool(d.find_elements(By.CSS_SELECTOR, '#tabZoneId30 .tabComboBoxName'))
        )
        week, start, end = set_filters_automatically(driver)
        year = start.year
        print(f'\nConfirmed Week {week}, {start} to {end} (Year {year}).')
        print('Automatic filter choices have been logged.')
        weekly_path = ROOT / f'thailand_ddc_summary_{year}_W{week:02d}.csv'
        regional_weekly_path = ROOT / f'thailand_ddc_regional_{year}_W{week:02d}.csv'
        main_handle = driver.current_window_handle
        # Read a separate DDC nationwide KPI with the filter set to All Regions.
        # The 13 region KPIs and Top-5 records are still collected unchanged below.
        national_weekly_path = ROOT / f'thailand_ddc_national_{year}_W{week:02d}.csv'
        choose_all_regions(driver)
        if not safe_week_matches(driver, 'tabZoneId7', week, start, end):
            raise RuntimeError('Reporting week changed while selecting All Regions')
        if filter_value(driver, 'tabZoneId30') != 'ไข้เลือดออก(รวม)':
            raise RuntimeError('Disease selection changed while selecting All Regions')
        national_cases = national_total_from_dashboard(driver, main_handle, year, week)
        national_rows = [{
            'year':year, 'week':week,
            'week_start':start.isoformat(), 'week_end':end.isoformat(),
            'weekly_new_cases':national_cases,
            'source_url':URL,
            'recorded_at':datetime.now(ZoneInfo('Asia/Bangkok')).isoformat(timespec='seconds')
        }]
        save_national_csv(national_weekly_path, national_rows)
        print(f'OFFICIAL NATIONAL WEEKLY TOTAL: {national_cases:,} cases')
        for region in REGIONS:
            print(f'\n=== HEALTH REGION {region} ===')
            try:
                driver.switch_to.window(main_handle)
                dismiss_overlay(driver)
                # Confirm week/disease remain unchanged for ALL region exports.
                current_week = filter_value(driver, 'tabZoneId7')
                parsed = parse_week(current_week)
                if parsed != (week, start, end):
                    raise RuntimeError(f'Week changed during collection: {current_week}')
                if filter_value(driver, 'tabZoneId30') != 'ไข้เลือดออก(รวม)':
                    raise RuntimeError('Disease filter changed during collection')
                choose_region(driver, region)
                total = regional_total_from_dashboard(driver, main_handle, region, year, week)
                print('  Regional total new cases:', total)
                expected_names = chart_provinces(driver)
                print('  Chart provinces:', expected_names)
                before = {(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                          for p in DOWNLOADS.glob('*.csv')}
                popup = open_view_data(driver, main_handle, expected_names, region=region)
                download_summary(driver)
                exported = wait_new_csv(before)
                rows = parse_summary(exported, year, week, start, end, region)
                actual_names = [r['province_th'] for r in rows]
                if set(actual_names) != set(expected_names) or len(actual_names) != len(expected_names):
                    raise RuntimeError(f'CSV does not match chart: '
                                       f'Missing={set(expected_names)-set(actual_names)}; '
                                       f'Extra={set(actual_names)-set(expected_names)}')
                if sum(r['dengue_cases'] for r in rows) > total:
                    raise RuntimeError('Top-5 case sum exceeds official region total')
                print(f'  VERIFIED {len(rows)}/{len(expected_names)} provinces')
                shutil.copy2(exported, ARCHIVE / f'{year}_W{week:02d}_region_{region:02d}.csv')
                driver.close()
                driver.switch_to.window(main_handle)
                # Tableau may redraw the filter DOM when the View Data popup closes.
                dismiss_overlay(driver)
                WebDriverWait(driver, 15).until(
                    lambda d: filter_value(d, 'tabZoneId31') == f'เขตสุขภาพ{region}')
                if filter_value(driver, 'tabZoneId31') != f'เขตสุขภาพ{region}':
                    raise RuntimeError('Region filter changed during export.')
                print('  Extracted:', [(r['province_th'], r['dengue_cases']) for r in rows])
                results.extend(rows)
                regional_results.append({'year': year, 'week': week,
                    'week_start': start.isoformat(), 'week_end': end.isoformat(),
                    'health_region': region, 'regional_total_cases': total,
                    'total_source': 'ddc_kpi_tableau_csv'})
                successful.append(region)
                save_regional_csv(regional_weekly_path, regional_results)
                save_csv(weekly_path, results)
                print(f'  Weekly CSV saved: {len(results)} rows')
            except Exception as e:
                print('  STOPPED:', e, flush=True)
                _diagnose_popup(driver, region, 'final', str(e))
                print('  Previous verified regions remain saved in the weekly CSV.')
                try:
                    driver.save_screenshot(str(DEBUG / f'debug_region_{region:02d}.png'))
                except WebDriverException:
                    pass
                break
        if successful == list(range(1, 14)) and REGIONS == list(range(1, 14)):
            write_master(results, year, week)
            write_regional_master(regional_results, year, week)
            write_national_master(national_rows, year, week)
            region_sum = sum(int(r['regional_total_cases']) for r in regional_results)
            if region_sum != national_cases:
                print(f'NOTE: Nationwide DDC KPI {national_cases} differs from 13-region '
                      f'KPI sum {region_sum} by {national_cases-region_sum}; '
                      'national KPI preserved as independently reported.')
        else:
            print('MASTER NOT UPDATED: all 13 regions were not verified.')
        print('Saved week:', weekly_path if weekly_path and weekly_path.exists() else 'none')
        print('Successful regions:', successful)
        print('Headless Chrome will close automatically.')
        if successful != list(range(1, 14)):
            raise RuntimeError(f'INCOMPLETE COLLECTION: only {successful} succeeded. Master was not updated.')
    finally:
        driver.quit()


if __name__ == '__main__':
    main()
