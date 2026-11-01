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
from selenium.common.exceptions import WebDriverException, TimeoutException, ElementClickInterceptedException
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
for p in (ROOT, DOWNLOADS, ARCHIVE, RECORDS):
    p.mkdir(parents=True, exist_ok=True)
REGIONS = list(range(1, 14))  # First verify Region 7. Then [7, 8, 9], then list(range(1, 14))
FIELDS = ['year', 'week', 'week_start', 'week_end', 'health_region',
          'province_th', 'dengue_cases', 'source_status']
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
    if end-start != timedelta(days=6):
        raise ValueError(f'Week dates do not cover 7 days: {start} to {end}')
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
        if target.weekday() != 5:
            raise ValueError('DDC_TARGET_WEEK_END must be a Saturday')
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
    newest_end=max(r[0] for r in eligible)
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


def open_view_data(d, main_handle, expected_names):
    """Recorded Tableau flow: activate Top-5 CANVAS -> toolbar Download -> Data."""
    d.switch_to.window(main_handle)
    dismiss_overlay(d)
    existing = set(d.window_handles)

    # These worksheet and button identifiers came from the user's successful
    # click recording, NOT from guessed page coordinates.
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
    x = round(rect['x'] + rect['width'] * 0.93)
    y = round(rect['y'] + rect['height'] * 0.42)
    print(f'  Clicking Top 5 chart at ({x}, {y}), 93% width / 42% height')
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

    WebDriverWait(d, 25).until(lambda drv: len(set(drv.window_handles) - existing) > 0)
    popup = next(iter(set(d.window_handles) - existing))
    d.switch_to.window(popup)
    WebDriverWait(d, 25).until(lambda drv: bool([
        el for el in drv.find_elements(By.CSS_SELECTOR,
                                       '[data-tb-test-id="dataPreviewArea-data-grid"]')
        if el.is_displayed()
    ]))
    grid = d.find_element(By.CSS_SELECTOR,
                          '[data-tb-test-id="dataPreviewArea-data-grid"]')
    # Wait for the data grid to settle; compare chart with popup before downloading.
    time.sleep(1.0)
    rowcount = int(grid.get_attribute('aria-rowcount'))
    actual_count = rowcount - 1  # header is one row
    print(f'  Summary grid: {actual_count} provinces (chart: {len(expected_names)})')
    if actual_count != len(expected_names):
        raise RuntimeError(f'Wrong Summary selection: chart has {len(expected_names)} '
                           f'provinces but popup has {actual_count}. No data accepted.')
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


def wait_new_csv(before, timeout=45):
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
    raise RuntimeError('Summary CSV did not finish downloading within 45 seconds')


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
        main_handle = driver.current_window_handle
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
                expected_names = chart_provinces(driver)
                print('  Chart provinces:', expected_names)
                before = {(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                          for p in DOWNLOADS.glob('*.csv')}
                popup = open_view_data(driver, main_handle, expected_names)
                download_summary(driver)
                exported = wait_new_csv(before)
                rows = parse_summary(exported, year, week, start, end, region)
                actual_names = [r['province_th'] for r in rows]
                if set(actual_names) != set(expected_names) or len(actual_names) != len(expected_names):
                    raise RuntimeError(f'CSV does not match chart: '
                                       f'Missing={set(expected_names)-set(actual_names)}; '
                                       f'Extra={set(actual_names)-set(expected_names)}')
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
                successful.append(region)
                save_csv(weekly_path, results)
                print(f'  Weekly CSV saved: {len(results)} rows')
            except Exception as e:
                print('  STOPPED:', e)
                print('  Previous verified regions remain saved in the weekly CSV.')
                try:
                    driver.save_screenshot(str(ROOT / f'debug_region_{region:02d}.png'))
                except WebDriverException:
                    pass
                break
        if successful == list(range(1, 14)) and REGIONS == list(range(1, 14)):
            write_master(results, year, week)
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
