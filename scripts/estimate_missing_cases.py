"""DDC regional-total reconciliation; NO imputation ML model is loaded.

The official new-case KPI must be collected independently of the Top-5 chart.
Zero residuals determine zeros. When a complete Top-5 chart ends in zero,
all unlisted provinces are assigned ASSUMED zero, even if the regional KPI
exceeds chart total. That discrepancy is recorded as an UNALLOCATED residual.
Other positive residuals prefer prior-year seasonal statistical allocation.
If valid historical weights are unavailable, deterministic bounded-midpoint values
are used as a fallback; any unassigned cases remain in the audit.
Original DDC records remain unchanged and provenance is retained.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT / 'data/thailand_dengue_nasa_features_FULL.csv'
MERGED = ROOT / 'data/processed/thailand_merged_raw.csv'
OUTPUT = ROOT / 'data/processed/thailand_cases_estimated.csv'
AUDIT = ROOT / 'data/reports/regional_reconciliation.csv'


def normalize(v):
    return ''.join(c for c in str(v).casefold() if c.isalnum())


def seasonal_shares(historical, region_rows, target_year, target_week, missing_provinces):
    """Historical prior-year province share, 4-week calendar neighbourhood.

    Uses only full provincial historical records for the named health region;
    historical 0 totals produce no evidence. Never uses target/future years.
    """
    need = {'province','health_region','dengue_cases'}
    if need - set(historical.columns):
        raise ValueError(f'Historical allocation dataset missing: {sorted(need-set(historical.columns))}')
    h = historical.copy()
    # Existing historical FYP files sometimes store week_start rather than week.
    # Use DDC's Jan-1/first-Saturday calendar, NOT ISO week numbering.
    if 'week_start' in h.columns:
        starts = pd.to_datetime(h['week_start'], errors='raise').dt.normalize()
        inferred_year = starts.dt.year.astype(int)
        jan1 = pd.to_datetime(inferred_year.astype(str) + '-01-01')
        first_saturday = jan1 + pd.to_timedelta(
            (5 - jan1.dt.dayofweek) % 7, unit='D')
        inferred_week = pd.Series(
            np.where(starts <= first_saturday, 1,
                     ((starts - first_saturday).dt.days - 1) // 7 + 2),
            index=h.index, dtype='int64')
        if 'year' in h.columns:
            years = pd.to_numeric(h['year'], errors='raise').astype(int)
            if not years.eq(inferred_year).all():
                raise ValueError('Historical year differs from week_start calendar year')
        else:
            h['year'] = inferred_year
        # If supplied historical week numbering exists, check it is consistent.
        # Use reporting-date-derived DDC weeks for comparisons with current DDC.
        if 'week' in h.columns:
            given_week = pd.to_numeric(h['week'], errors='coerce')
            mismatch = given_week.notna() & given_week.ne(inferred_week)
            if mismatch.any():
                print('WARNING: Historical week labels differ from DDC Jan-1 reporting weeks; '
                      'using dates to align seasonal weights')
        h['week'] = inferred_week
    elif 'week' not in h.columns or 'year' not in h.columns:
        raise ValueError('Historical data must include week_start or both year and week')
    h['province_key'] = h['province'].map(normalize)
    h['year'] = pd.to_numeric(h['year'], errors='raise')
    h['week'] = pd.to_numeric(h['week'], errors='raise')
    h['health_region'] = pd.to_numeric(h['health_region'], errors='raise')
    h['dengue_cases'] = pd.to_numeric(h['dengue_cases'], errors='raise')
    region = int(region_rows['health_region'].iloc[0])
    h = h[(h['health_region'] == region) & (h['year'] < target_year) &
          ((h['week'] - target_week).abs() <= 4)].copy()
    expected = set(region_rows['province_key'])
    if h.empty or (h['dengue_cases'] < 0).any() or h['dengue_cases'].isna().any():
        raise ValueError(f'No valid historical same-season data for region {region}, week {target_week}')
    if h.duplicated(['province_key','year','week']).any():
        raise ValueError('Duplicate historical province/year/week for allocation')
    # Demand complete coverage of this health region for every historical period used.
    complete = h.groupby(['year','week'])['province_key'].agg(lambda s: set(s) == expected)
    dates = set(complete[complete].index.tolist())
    if not dates:
        raise ValueError(f'No complete historical weeks for region {region}')
    h = h[h[['year','week']].apply(tuple, axis=1).isin(dates)]
    # Fraction of regional cases assigned to each province, averaged by week.
    totals = h.groupby(['year','week'])['dengue_cases'].transform('sum')
    h = h[totals > 0].copy()
    if h.empty:
        raise ValueError(f'No positive regional historical total in region {region}')
    totals = h.groupby(['year','week'])['dengue_cases'].transform('sum')
    h['fraction'] = h['dengue_cases'] / totals
    shares = h.groupby('province_key')['fraction'].mean()
    weights = np.array([shares.get(p,0.) for p in missing_provinces], dtype=float)
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError(f'No nonzero historical weight for missing provinces in region {region}')
    return weights / weights.sum()


def allocate_integer_residual(residual, weights, cap):
    """Hamilton-style weighted integer allocation respecting Top-5 bound."""
    weights = np.asarray(weights, dtype=float)
    n = len(weights)
    if residual < 0 or (cap is not None and residual > cap*n):
        raise ValueError('Residual cannot fit the unlisted province count and Top-5 cap')
    if n == 0:
        if residual: raise ValueError('Positive residual but no unlisted provinces')
        return np.empty(0,dtype=int)
    result = np.zeros(n, dtype=int)
    capacity = np.full(n, residual if cap is None else int(cap), dtype=int)
    remaining = int(residual)
    while remaining:
        eligible = np.flatnonzero(result < capacity)
        if not len(eligible):
            raise ValueError('No feasible residual allocation')
        w = weights[eligible]
        if w.sum() <= 0: w = np.ones(len(eligible))
        quota = remaining * w / w.sum()
        floor = np.minimum(np.floor(quota).astype(int), capacity[eligible]-result[eligible])
        result[eligible] += floor
        remaining -= int(floor.sum())
        if remaining:
            eligible = np.flatnonzero(result < capacity)
            # Prioritize highest fractional remainder; stable deterministic ties.
            original_quota = remaining * weights[eligible] / (weights[eligible].sum() or 1)
            best = eligible[int(np.argmax(original_quota))]
            result[best] += 1
            remaining -= 1
    assert result.sum() == residual
    return result



def bounded_midpoint_fallback(residual, n, cap):
    """Simple reproducible fallback, not a regional-total reconstruction.

    Each unlisted province receives at most half of the fifth-ranked count
    (round-half-up), provided sufficient regional residual remains. When the
    combined midpoint guesses exceed the residual, distribute that residual
    evenly without exceeding individual midpoint values.
    """
    if cap is None or cap <= 0 or n <= 0 or residual < 0:
        raise ValueError('Midpoint fallback requires five reported provinces, a positive fifth-place count, and nonnegative residual')
    per_province = (int(cap) + 1) // 2  # deterministic round-half-up for cap/2
    target = min(int(residual), n * per_province)
    if target == n * per_province:
        return np.full(n, per_province, dtype=int)
    # Distribute limited residual deterministically, equally across provinces.
    base, extra = divmod(target, n)
    values = np.full(n, base, dtype=int)
    values[:extra] += 1
    assert (values <= cap).all() and values.sum() <= residual
    return values


def historical_weights_or_none(historical, group, year, week, names):
    """Fallback only for absence of usable historical allocation evidence.

    Structural corruption, duplicate records, and other unexpected issues
    still raise rather than being concealed by a fallback.
    """
    if historical is None:
        return None
    try:
        return seasonal_shares(historical, group, year, week, names)
    except ValueError as exc:
        message = str(exc)
        acceptable = (
            'No valid historical same-season data',
            'No complete historical weeks',
            'No positive regional historical total',
            'No nonzero historical weight',
        )
        if not message.startswith(acceptable):
            raise
        print('WARNING: Historical shares unavailable; using bounded midpoint:', message)
        return None

def reconcile(merged, historical=None, allow_statistical=True):
    required = {'year','week','week_start','health_region','province_id','province_en',
                'case_status','dengue_cases','regional_total_cases'}
    if required-set(merged.columns):
        raise ValueError(f'Missing required input columns: {sorted(required-set(merged.columns))}')
    df=merged.copy()
    df['province_key']=df['province_en'].map(normalize)
    df['dengue_cases']=pd.to_numeric(df['dengue_cases'],errors='coerce')
    df['regional_total_cases']=pd.to_numeric(df['regional_total_cases'],errors='coerce')
    if df['regional_total_cases'].isna().any() or df['dengue_cases'].dropna().lt(0).any():
        raise ValueError('Missing official totals or negative reported cases')
    if not df['case_status'].isin(['observed','unobserved_top5']).all():
        raise ValueError('Invalid case_status')
    if df.duplicated(['week_start','province_id']).any():
        raise ValueError('Duplicate province/week')
    df['cases_for_forecasting']=df['dengue_cases'].astype(float)
    df['estimated_dengue_cases']=np.nan
    df['case_origin']=np.where(df['case_status']=='observed','observed','estimated')
    df['case_provenance']=np.where(df['case_status']=='observed','ddc_direct','unresolved')
    df['ddc_directly_reported']=df['case_status'].eq('observed')
    df['estimation_model']=''
    df['allocation_method']=''
    df['regional_top5_sum']=np.nan
    df['regional_remaining_cases']=np.nan
    df['unallocated_regional_cases']=0
    audits=[]
    keys=['year','week','week_start','health_region']
    for key, group in df.groupby(keys,sort=True):
        observed=group[group['case_status']=='observed']
        missing=group[group['case_status']=='unobserved_top5']
        if observed.empty or len(observed)>5:
            raise ValueError(f'Invalid Top-5 observations for {key}')
        if observed['dengue_cases'].isna().any():
            raise ValueError(f'Observed dengue value missing {key}')
        totals=group['regional_total_cases'].unique()
        if len(totals)!=1 or totals[0]%1:
            raise ValueError(f'Inconsistent official regional total: {key}')
        total=int(totals[0]); top=int(observed['dengue_cases'].sum()); residual=total-top
        # Different DDC Tableau snapshots may have a Top-5 sum ABOVE the KPI.
        # This cannot be reconciled by allocating a nonnegative residual.
        # Preserve all DDC direct counts; unlisted provinces are assumed zero
        # by the user-selected operational rule. Audit the SIGNED discrepancy.
        if residual < 0:
            print(f'WARNING: DDC KPI conflict {key}: Top-5={top} > KPI={total}; '
                  'retaining direct reports; unlisted provinces assumed zero.')
        cap=int(observed['dengue_cases'].min()) if len(observed)==5 else None
        # DDC KPI and Top-5 chart can disagree even with matching filters.
        # Never silently violate a Top-5 ceiling: excess stays unallocated.
        if residual > 0 and missing.empty:
            # No province to receive a positive excess. Document it in audit.
            print(f'WARNING: DDC KPI exceeds full displayed province count in {key}; '
                  'positive difference remains unallocated.')
        df.loc[group.index,'regional_top5_sum']=top
        df.loc[group.index,'regional_remaining_cases']=residual
        method='none_needed'
        unallocated=0
        if len(missing):
            if residual < 0:
                # User-selected operational fallback: do not add more provincial
                # cases when the observed Top-5 already exceeds the regional KPI.
                # These are ASSUMED zeros, not DDC-reported or verified zeros.
                values=np.zeros(len(missing),dtype=int)
                method='kpi_conflict_assumed_zero'
                df.loc[missing.index,'case_provenance']='assumed_zero_kpi_conflict'
                df.loc[missing.index,'estimation_model']='zero_kpi_conflict_fallback'
                df.loc[missing.index,'estimated_dengue_cases']=values
            elif residual==0:
                values=np.zeros(len(missing),dtype=int)
                df.loc[missing.index,'case_status']='observed'
                df.loc[missing.index,'case_origin']='observed'
                df.loc[missing.index,'dengue_cases']=0
                df.loc[missing.index,'case_provenance']='inferred_zero_regional_total'
                method='regional_total_zero'
            elif cap == 0:
                # User-selected research assumption, NOT a confirmed DDC zero.
                # The positive KPI residual is NOT assigned to provinces.
                values=np.zeros(len(missing),dtype=int)
                unallocated=residual
                # Keep original dengue_cases as NaN and case_origin=estimated.
                # Only the operational cases_for_forecasting receives assumed zero.
                df.loc[missing.index,'case_provenance']='assumed_zero_top5'
                method='assumed_zero_top5_unallocated'
            else:
                if not allow_statistical:
                    raise ValueError(f'Positive residual {residual} in {key}, but statistical handling disabled')
                weights=historical_weights_or_none(
                    historical, group, int(key[0]), int(key[1]),
                    missing['province_key'].tolist())
                if weights is not None:
                    capacity = cap * len(missing) if cap is not None else residual
                    assignable = min(residual, capacity)
                    values=allocate_integer_residual(assignable,weights,cap)
                    unallocated = residual - int(values.sum())
                    df.loc[missing.index,'case_provenance']='statistically_estimated'
                    df.loc[missing.index,'estimation_model']='historical_weekly_share'
                    method=('historical_weekly_share_rank_conflict'
                            if unallocated else 'historical_weekly_share')
                else:
                    values=bounded_midpoint_fallback(residual,len(missing),cap)
                    unallocated=residual-int(values.sum())
                    df.loc[missing.index,'case_provenance']='statistically_estimated'
                    df.loc[missing.index,'estimation_model']='bounded_midpoint_fallback'
                    method=('bounded_midpoint_fallback_unallocated' if unallocated
                            else 'bounded_midpoint_fallback')
                df.loc[missing.index,'estimated_dengue_cases']=values
            df.loc[missing.index,'cases_for_forecasting']=values
            df.loc[missing.index,'allocation_method']=method
        allocated=int(df.loc[group.index,'cases_for_forecasting'].sum())
        # Signed difference is positive when KPI exceeds assigned provincial data,
        # and negative when provincial data exceed KPI. Never hide it.
        if residual < 0 or (residual > 0 and missing.empty):
            unallocated = total - allocated
            if residual < 0 and missing.empty:
                method = 'kpi_conflict_direct_only'
            elif residual > 0 and missing.empty:
                method = 'kpi_positive_gap_no_unlisted'
        if allocated + unallocated != total:
            raise ValueError(f'Regional accounting mismatch: {key}, {allocated}+{unallocated} != {total}')
        df.loc[group.index,'unallocated_regional_cases']=unallocated
        audits.append(dict(zip(keys,key),regional_total_cases=total,top5_sum=top,
                           residual_cases=residual,observed_provinces=len(observed),
                           unlisted_provinces=len(missing),method=method,assigned_total=allocated,
                           unallocated_regional_cases=unallocated,
                           kpi_conflict=bool(top > total),
                           fully_reconciled=bool(unallocated==0)))
    if df['cases_for_forecasting'].isna().any() or (df['cases_for_forecasting']<0).any():
        raise ValueError('Incomplete/negative reconstructed counts')
    return df, pd.DataFrame(audits)



def reconcile_transition(merged, historical, legacy_archive=None, allow_statistical=True):
    """Keep documented old ML estimates; reconcile W48+ from real KPI totals.

    Never derive old-region total from the Top-5 sum or silently impute old weeks.
    Archived records must contain exactly one complete province-week panel.
    """
    d = merged.copy()
    current = (pd.to_numeric(d['year']).gt(2026) | (
        pd.to_numeric(d['year']).eq(2026) & pd.to_numeric(d['week']).ge(48)))
    recent = d.loc[current].copy()
    older = d.loc[~current].copy()
    if recent.empty:
        raise ValueError('No current DDC reporting periods (2026 W48 onward)')
    if recent['regional_total_cases'].isna().any():
        raise ValueError('New statistical weeks must have independently collected regional totals')
    new_rows, audit = reconcile(recent, historical, allow_statistical)
    if older.empty:
        return new_rows, audit
    if legacy_archive is None:
        raise FileNotFoundError(
            'Old weeks need their EXISTING 77-province ML estimates. '
            'Place the previous data/processed/thailand_cases_estimated.csv in the repository '
            'BEFORE switching to statistical mode. Do not use Top-5 sums as totals.')
    old = legacy_archive.copy()
    required = {'province_id','week_start','cases_for_forecasting'}
    if required - set(old):
        raise ValueError('Saved legacy estimated CSV is missing: '+str(sorted(required-set(old))))
    old['province_id'] = old['province_id'].astype(str)
    old['week_start'] = pd.to_datetime(old['week_start']).dt.strftime('%Y-%m-%d')
    older['province_id'] = older['province_id'].astype(str)
    older['week_start'] = pd.to_datetime(older['week_start']).dt.strftime('%Y-%m-%d')
    old = old.loc[old['week_start'].isin(older['week_start'])].copy()
    if old.duplicated(['province_id','week_start']).any():
        raise ValueError('Duplicate historical archive province-week values')
    old['cases_for_forecasting'] = pd.to_numeric(old['cases_for_forecasting'], errors='coerce')
    if old['cases_for_forecasting'].isna().any() or old['cases_for_forecasting'].lt(0).any() or old['cases_for_forecasting'].mod(1).ne(0).any():
        raise ValueError('Legacy ML archive has invalid saved case estimates')
    legacy_cols = ['province_id','week_start','cases_for_forecasting']
    for optional in ('case_provenance','case_origin','estimated_dengue_cases','estimation_model'):
        if optional in old: legacy_cols.append(optional)
    # Use suffixes so the genuine current DDC records remain authoritative.
    older = older.merge(old[legacy_cols], on=['province_id','week_start'],
                        how='left', validate='one_to_one', suffixes=('','_archive'))
    if older['cases_for_forecasting'].isna().any():
        examples = older.loc[older['cases_for_forecasting'].isna(), ['week_start','province_id']].head(10).values.tolist()
        raise ValueError('Missing saved legacy province estimates: '+str(examples))
    observed = older['case_status'].eq('observed')
    observed_count = pd.to_numeric(older.loc[observed,'dengue_cases'])
    archived_count = older.loc[observed,'cases_for_forecasting'].astype(float)
    if not np.array_equal(observed_count.to_numpy(dtype=float),archived_count.to_numpy(dtype=float)):
        raise ValueError('Legacy archive conflicts with actual DDC observed case counts')
    older['case_origin'] = np.where(observed,'observed','estimated')
    older['case_provenance'] = np.where(observed,'ddc_direct','legacy_ml_estimate_preserved')
    older['ddc_directly_reported'] = observed
    older['estimated_dengue_cases'] = np.where(observed,np.nan,older['cases_for_forecasting'])
    older['estimation_model'] = np.where(observed,'','legacy_saved_ml')
    older['allocation_method'] = 'legacy_ml_preserved'
    older['regional_top5_sum'] = np.nan
    older['regional_remaining_cases'] = np.nan
    older['unallocated_regional_cases'] = np.nan
    older['case_status'] = np.where(observed,'observed','unobserved_top5')
    keep = sorted(set(older.columns) | set(new_rows.columns))
    all_rows = pd.concat([older.reindex(columns=keep),new_rows.reindex(columns=keep)],ignore_index=True)
    if all_rows.duplicated(['week_start','province_id']).any():
        raise ValueError('Duplicate province-week after legacy/current combination')
    print(f'TRANSITION: preserved {len(older)} archived legacy province-weeks; '
          f'used official KPI for {len(new_rows)} statistical province-weeks')
    return all_rows.sort_values(['week_start','province_id']).reset_index(drop=True), audit

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('command',nargs='?',choices=['estimate'],default='estimate')
    ap.add_argument('--input',default=str(MERGED))
    ap.add_argument('--historical',default=str(HISTORICAL))
    ap.add_argument('--output',default=str(OUTPUT))
    ap.add_argument('--audit',default=str(AUDIT))
    ap.add_argument('--zero-only',action='store_true',help='Fail rather than allocating positive residuals')
    ap.add_argument('--legacy-archive',default='data/processed/legacy_case_archive.csv', help='Previously saved ML-imputed 77-province case rows for pre-W48 dates')
    a=ap.parse_args()
    merged=pd.read_csv(a.input,encoding='utf-8-sig',dtype={'province_id':str})
    historical=(None if a.zero_only or not Path(a.historical).is_file()
                else pd.read_csv(a.historical,encoding='utf-8-sig',low_memory=False))
    if historical is None and not a.zero_only:
        print('WARNING: Historical CSV unavailable; midpoint fallback will be used where needed')
    legacy_file=Path(a.legacy_archive)
    legacy=pd.read_csv(legacy_file,encoding='utf-8-sig',dtype={'province_id':str},low_memory=False) if legacy_file.exists() else None
    result,audit=reconcile_transition(merged,historical,legacy,not a.zero_only)
    for name,frame in [(a.output,result),(a.audit,audit)]:
        target=Path(name);target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_suffix('.tmp');frame.to_csv(tmp,index=False,encoding='utf-8-sig');tmp.replace(target)
        print('Saved',len(frame),'rows ->',target)
    print('Case provenance:\n',result['case_provenance'].value_counts().to_string())
    print('Regional accounting validated:',len(audit),'region-weeks')
    print('Region-weeks with assumed zeros:',int((audit['method']=='assumed_zero_top5_unallocated').sum()))
    print('Unallocated regional cases:',int(audit['unallocated_regional_cases'].sum()))
    if audit['unallocated_regional_cases'].gt(0).any():
        print('WARNING: Province case totals deliberately differ from regional KPI in these weeks; see audit CSV.')

if __name__=='__main__': main()
