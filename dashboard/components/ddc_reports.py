"""DDC observed weekly surveillance only, never interpret unlisted Top-5 provinces as zero."""
from __future__ import annotations
import numpy as np
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from .surveillance import all_history, population_for_year, checked_scope, chart_theme, metric_card, key



from pathlib import Path
from github_data import resolve as github_resolve, snapshot as github_snapshot, mode as github_mode
import api_client

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_SUMMARY = ROOT / "data" / "recent" / "thailand_ddc_official_summary.csv"


def official_summary_frame():
    """Optional verified national totals, never synthesized from provincial top-five."""
    if os.getenv("THAILAND_USE_FASTAPI_ALL", "0") == "1":
        try:
            revision = github_snapshot()[0] if github_mode() == "github" else "local"
            return api_client.artifact_csv("official_ddc_summary", revision=revision)
        except api_client.BackendError:
            pass
    path = github_resolve(OFFICIAL_SUMMARY, ROOT, required=False)
    if path.is_file():
        return pd.read_csv(path, encoding="utf-8-sig")
    return None


def _official_summary(year, week):
    """Use only explicitly recorded, attributed national DDC headline figures."""
    try:
        df = official_summary_frame()
        if df is None:
            return None, "Official national totals not supplied; add the verified DDC summary CSV."
        need = {"year", "week", "weekly_new_cases", "source_url"}
        missing = need - set(df.columns)
        if missing:
            return None, "Official summary file missing: " + ", ".join(sorted(missing))
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        df["week"] = pd.to_numeric(df["week"], errors="coerce")
        selected = df.loc[df.year.eq(year) & df.week.eq(week)]
        if len(selected) != 1:
            return None, f"No unique official DDC national summary for {year} week {week}."
        rec = selected.iloc[0]
        if not isinstance(rec.source_url, str) or not rec.source_url.strip():
            return None, "Official summary lacks a source URL."
        result = {}
        value = pd.to_numeric(rec["weekly_new_cases"], errors="coerce")
        if pd.isna(value) or value < 0:
            return None, "Invalid official summary weekly case value."
        result["weekly_new_cases"] = int(value)
        # The weekly DDC KPI does NOT verify year-to-date cases.
        result["ytd_cases"] = None
        if "ytd_cases" in rec.index:
            ytd = pd.to_numeric(rec["ytd_cases"], errors="coerce")
            if pd.notna(ytd) and ytd >= 0:
                result["ytd_cases"] = int(ytd)
        result["source_url"] = rec.source_url.strip()
        result["recorded_at"] = str(rec.get("recorded_at", "")).strip()
        return result, None
    except Exception as exc:
        return None, f"Could not load official summary CSV: {exc}"


def _num_label(value):
    return f"{int(value):,}" if pd.notna(value) else "—"


def _numeric_region_sort(value):
    try:
        return (0, int(float(value)))
    except (ValueError, TypeError):
        return (1, str(value))


def apply_top5_zero_rule(history):
    """Treat logically confirmed zero cases as observed for reporting.

    Preserve provenance so inferred zeros are distinguishable
    from provinces directly listed in the DDC Top-5 chart.
    """
    df = history.copy()

    df["dengue_cases"] = pd.to_numeric(
        df["dengue_cases"], errors="coerce"
    )

    # Only use direct DDC observations from 2026 onwards.
    direct = df.loc[
        (df["year"] >= 2026)
        & df["case_status"].eq("observed")
        & df["dengue_cases"].notna()
    ].copy()

    # Require exactly five unique reported provinces
    # for a health region and reporting week.
    regional = direct.groupby(
        ["week_start", "health_region"]
    ).agg(
        top5_count=("province_id", "nunique"),
        top5_min=("dengue_cases", "min"),
        top5_max=("dengue_cases", "max"),
    ).reset_index()

    regional["confirmed_zero"] = (
        regional["top5_count"].eq(5)
        & regional["top5_min"].eq(0)
        & regional["top5_max"].ge(0)
    )

    df = df.merge(
        regional[
            ["week_start", "health_region", "confirmed_zero"]
        ],
        on=["week_start", "health_region"],
        how="left",
        validate="many_to_one",
    )

    inferred_zero = (
        (df["year"] >= 2026)
        & df["case_status"].eq("unobserved_top5")
        & df["dengue_cases"].isna()
        & df["confirmed_zero"].fillna(False)
    )

    df["case_provenance"] = np.where(
        inferred_zero,
        "inferred_zero_top5",
        "ddc_direct_or_original",
    )

    df.loc[inferred_zero, "dengue_cases"] = 0
    df.loc[inferred_zero, "case_status"] = "observed"
    df.loc[inferred_zero, "source"] = (
        "DDC Top-5 ranking: logically inferred zero"
    )

    print(
        f"DDC Top-5 zero rule: {inferred_zero.sum()} "
        "additional province-week records confirmed as zero."
    )

    return df


def page_ddc_reports():
    # Keep all six dashboard pages; modify only the DDC Reports page.
    st.title('Latest Weekly DDC Reports')
    st.caption('Explore the latest Thailand DDC weekly provincial reports. Select a year, week, health region or province to inspect reported cases; provinces absent from the Top-5 extraction are not verified zero cases.')
    try:
        history, populations, refs = all_history()
        history = apply_top5_zero_rule(history)
    except Exception as exc:
        st.error(f'Unable to read surveillance data: {exc}')
        return
    years = sorted(history.year.dropna().astype(int).unique().tolist())
    if not years:
        st.info('No reporting years are available.')
        return

    # National DDC headline figures now appear on the Overview page.
    st.markdown('#### Reporting selection')
    st.caption('Choose the reporting period and geographic scope, then adjust the history length used by the charts below.')
    a, b, c, d, e = st.columns([.8, .8, 1.1, 1.35, .9], gap='small')
    with a:
        year = st.selectbox('Reporting year', years, index=len(years)-1, key='ddc_year')
    weeks = (history.loc[history.year.eq(year), ['week_start','reporting_week','week_end']]
             .drop_duplicates().sort_values('week_start'))
    weeks = weeks.dropna(subset=['reporting_week'])
    week_ids = weeks.reporting_week.astype(int).tolist()
    if not week_ids:
        st.info('There are no reporting weeks for the selected year.')
        return
    with b:
        week = st.selectbox('Epi week', week_ids, index=len(week_ids)-1, key='ddc_week')
    regions = sorted(refs.health_region.dropna().astype(str).unique().tolist(), key=_numeric_region_sort)
    with c:
        region = st.selectbox('Health region', ['All Regions'] + regions, key='ddc_region')
    valid_refs = refs if region == 'All Regions' else refs.loc[refs.health_region.astype(str).eq(str(region))]
    with d:
        provinces = ['All Provinces'] + sorted(valid_refs.province_en.dropna().unique().tolist())
        if st.session_state.get('ddc_province', 'All Provinces') not in provinces:
            st.session_state['ddc_province'] = 'All Provinces'
        province = st.selectbox('Province', provinces, key='ddc_province')
    with e:
        span = st.selectbox('Period', ['12 weeks','26 weeks','52 weeks','All'],index=1,key='ddc_span')

    week_start = weeks.loc[weeks.reporting_week.eq(week), 'week_start'].iloc[0]
    pop = population_for_year(populations, refs, year)
    scoped = checked_scope(history, pop, year, region, province)
    current = scoped.loc[scoped.week_start.eq(week_start)].copy()
    expected = 1 if province != 'All Provinces' else len(valid_refs)
    observed = current.loc[current.available].copy()
    coverage = len(observed)
    case_sum = observed.dengue_cases.sum(min_count=1)

    # Selected week: observed values only; preserve missingness.
    st.markdown(f'#### Province reporting table · {year} week {week}')
    st.caption(f'Observed provinces: {coverage}/{expected} in selected geography. ' +
               f'Visible reported subset: {_num_label(case_sum)} cases. ' +
               'Unlisted provinces are unknown, not zero.')
    view = current[['province_en', 'health_region', 'dengue_cases', 'incidence']].copy()
    view.columns = ['Province', 'Health region', 'Observed cases', 'Incidence /100k']
    if view.empty:
        st.info('No province records for the selected filters.')
    else:
        view = view.sort_values(['Health region','Province'], kind='stable')
        st.dataframe(view, hide_index=True, use_container_width=True, height=min(520, 85+35*len(view)))
        st.download_button('Download selected DDC records (CSV)',
                           view.to_csv(index=False).encode('utf-8-sig'),
                           file_name=f'ddc_observed_{year}_week_{week}.csv', mime='text/csv')

    st.markdown('#### Provincial reporting insights')
    st.caption('Compare provinces by reported cases or incidence, and review how observed dengue activity changes across reporting weeks.')
    # Responsive Streamlit columns; no extra two coverage/heatmap plots.
    left_chart, right_chart = st.columns([1, 1.15], gap='medium')
    with left_chart, st.container(border=True):
        st.markdown('##### Top reporting provinces')
        st.caption('Switch between reported case counts and incidence per 100,000 to rank provinces using different measures of dengue burden.')
        metric = st.radio('Ranking metric',['Cases','Incidence /100k'],horizontal=True,key='ddc_ranking')
        field = 'dengue_cases' if metric == 'Cases' else 'incidence'
        ranked = observed.loc[observed[field].notna()].nlargest(10, field).sort_values(field)
        if ranked.empty:
            st.info('No observed province records for ranking.')
        else:
            fig = px.bar(ranked, x=field, y='province_en', orientation='h',
                         color_discrete_sequence=['#22d3ee'], text=field,
                         custom_data=['dengue_cases','incidence','health_region'])
            fig.update_traces(texttemplate='%{text:.2f}' if field == 'incidence' else '%{text:.0f}',
                              textposition='outside', cliponaxis=False,
                              hovertemplate='<b>%{y}</b><br>Cases: %{customdata[0]:,.0f}'
                              '<br>Incidence /100k: %{customdata[1]:.2f}'
                              '<br>Health region: %{customdata[2]}<extra></extra>')
            fig.update_layout(xaxis_title=metric, yaxis_title='', showlegend=False,
                              margin=dict(l=5,r=45,t=15,b=10))
            st.plotly_chart(chart_theme(fig,465), use_container_width=True)
    with right_chart, st.container(border=True):
        st.markdown('##### Weekly reported dengue cases')
        st.caption('Track observed dengue reports over time. Amber markers show incomplete provincial coverage and must not be interpreted as full national totals.')
        trend = (scoped.loc[scoped.week_start.le(week_start)]
                 .groupby(['week_start','week_end'],as_index=False).agg(
                     observed=('available','sum'),
                     cases=('dengue_cases',lambda x:x.sum(min_count=1)),
                     nprovinces=('province_id','nunique')))
        trend['complete'] = trend.observed.eq(expected) & trend.nprovinces.eq(expected)
        if span != 'All':
            trend = trend.tail(int(span.split()[0]))
        fig = go.Figure()
        ordered = trend.sort_values('week_start').copy()
        ordered['complete_cases'] = ordered.cases.where(ordered.complete)
        partial = ordered.loc[~ordered.complete]
        fig.add_trace(go.Scatter(x=ordered.week_start, y=ordered.complete_cases,
                                 name='Complete reporting', mode='lines+markers',
                                 line=dict(color='#22d3ee',width=2.5),
                                 marker=dict(size=6),connectgaps=False))
        fig.add_trace(go.Scatter(x=partial.week_start, y=partial.cases,
                                 name='Observed subset only', mode='markers',
                                 marker=dict(color='#f1be69', size=9,symbol='x')))
        fig.update_layout(xaxis_title='Reporting week', yaxis_title='Reported cases',
                          legend=dict(orientation='h',y=-.23,x=0))
        st.plotly_chart(chart_theme(fig,465),use_container_width=True)
        if len(partial):
            st.caption('Amber × = incomplete provincial reporting; not a full national or regional total.')

    st.caption('Source: Thailand DDC provincial Top-5 extraction for 2026; ' +
               'TRENDS-Thai historical observations for 2016–2025. ' +
               'Official headline figures, if supplied, are separate national summaries.')
