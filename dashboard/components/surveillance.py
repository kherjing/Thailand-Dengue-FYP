"""Observational DDC Overview. Never reports estimated provincial values as DDC observations.

Uses the project's recorded week_start/week_end, not ISO epidemiological weeks.
Province boundaries are required for a choropleth; no fabricated shapes.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from github_data import resolve as github_resolve, snapshot as github_snapshot, mode as github_mode
import api_client

BASE = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parents[1] / 'assets'
HIST = BASE / 'data/thailand_dengue_nasa_features_FULL.csv'
DDC = BASE / 'data/processed/thailand_merged_raw.csv'
DDC_RAW = BASE / 'data/raw/thailand_ddc_weekly_master.csv'
EST = BASE / 'data/processed/thailand_cases_estimated.csv'
REFERENCE = BASE / 'data/reference/thailand_provinces.csv'
BUNDLED = ASSETS / 'thailand_provinces.csv'
GEO = ASSETS / 'thailand_adm1.geojson'
PALETTE = ['#72d6b1','#b5e5a4','#f7d16b','#fb985b','#f06373']
DARK = '#0b1120'

ALIASES = {
    'bangkokmetropolis':'bangkok', 'krungthepmahanakhon':'bangkok',
    'bungkan':'buengkan','loburi':'lopburi',
    'nongbualumphu':'nongbualamphu',
    'ayutthaya':'phranakhonsiayutthaya',
}
def key(v):
    name = re.sub(r'[^a-z0-9]', '', str(v).lower())
    return ALIASES.get(name, name)

@st.cache_data(show_spinner=False)
def cached_csv(path: str, stamp: int):
    return pd.read_csv(path, low_memory=False, encoding='utf-8-sig')

def csv(path):
    if os.getenv("THAILAND_USE_FASTAPI_ALL", "0") == "1":
        artifact = api_client.artifact_key(path, BASE)
        if artifact:
            try:
                revision = github_snapshot()[0] if github_mode() == "github" else "local"
                return api_client.artifact_csv(artifact, revision=revision)
            except api_client.BackendError as exc:
                st.warning(f"FastAPI surveillance source unavailable: {exc}. Using GitHub source.")
    path=github_resolve(path,BASE,required=(path in (DDC, REFERENCE, EST)))
    return cached_csv(str(path),path.stat().st_mtime_ns).copy() if path.exists() else None

@st.cache_data(show_spinner=False)
def geojson(path: str, stamp: int):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def ref_data():
    r=csv(REFERENCE)
    if r is None: r=csv(BUNDLED)
    if r is None:raise ValueError('Missing province reference file.')
    r.columns=r.columns.str.strip()
    return r

@st.cache_data(show_spinner=False)
def historical_population(path: str, stamp: int):
    # Load only needed fields: 2016-2025 verified historical population source.
    return validate_historical_frame(pd.read_csv(path, usecols=['province','year','population','dengue_cases','week_start','week_end','epi_week','health_region'], low_memory=False))


def validate_historical_frame(h):
    h['year']=pd.to_numeric(h.year,errors='coerce')
    h['population']=pd.to_numeric(h.population,errors='coerce')
    h['dengue_cases']=pd.to_numeric(h.dengue_cases,errors='coerce')
    h['week_start']=pd.to_datetime(h.week_start,errors='coerce')
    h['week_end']=pd.to_datetime(h.week_end,errors='coerce')
    h['province_key']=h.province.map(key)
    # Population should be constant per province per year. Don't invent a denominator.
    valid=h.loc[h.population.gt(0)].copy()
    invalid=valid.groupby(['province_key','year']).population.nunique()
    if (invalid>1).any():raise ValueError('Historical population differs within a province/year.')
    p=valid.drop_duplicates(['province_key','year'])[['province_key','year','population']]
    return h,p

def all_history():
    """Reuse the same prepared historical surveillance dataset across page reruns.

    Commit SHA guarantees that a newly published GitHub snapshot receives
    a different cache key; the short TTL bounds local-mode staleness.
    """
    revision = github_snapshot()[0] if github_mode() == "github" else "local"
    return _all_history_cached(
        revision,
        os.getenv("THAILAND_USE_FASTAPI_ALL", "0"),
        api_client.api_base_url(),
    )


@st.cache_data(ttl=300, max_entries=4, show_spinner=False)
def _all_history_cached(revision, api_switch, api_url):
    # Historical 2016-2025 data are also exposed by the backend for complete
    # incidence/coverage charts; retain original population validation.
    if os.getenv("THAILAND_USE_FASTAPI_ALL", "0") == "1":
        try:
            revision = github_snapshot()[0] if github_mode() == "github" else "local"
            history_api = api_client.artifact_csv("historical", revision=revision)
            required_hist = ['province','year','population','dengue_cases','week_start','week_end','epi_week','health_region']
            if set(required_hist) - set(history_api.columns):
                raise ValueError("Historical API data lacks required population columns")
            # Reuse the same historical validation logic as the original dashboard.
            hist,pop = validate_historical_frame(history_api[required_hist].copy())
        except Exception as exc:
            st.warning(f"FastAPI historical data unavailable: {exc}. Using GitHub source.")
            historical_path = github_resolve(HIST, BASE, required=True)
            hist,pop=historical_population(str(historical_path),historical_path.stat().st_mtime_ns)
    else:
        historical_path = github_resolve(HIST, BASE, required=True)
        hist,pop=historical_population(str(historical_path),historical_path.stat().st_mtime_ns)
    r=ref_data()
    if r.province_id.duplicated().any():raise ValueError('Duplicate province IDs in reference.')
    keys=r[['province_id','province_en','health_region']].copy()
    keys['province_key']=keys.province_en.map(key)
    base=hist.loc[hist.year.le(2025),['year','epi_week','week_start','week_end','province_key','dengue_cases']].copy()
    base=base.merge(keys,on='province_key',how='left',validate='many_to_one')
    if base.province_id.isna().any():
        raise ValueError('Historical province names cannot be matched to provincial reference. Check spelling.')
    base['case_status']='observed_historical'
    base['source']='TRENDS-Thai historical dataset (DDC-derived)'
    base['reporting_week']=pd.to_numeric(base.epi_week,errors='coerce')
    base=base.drop(columns=['epi_week','province_key'])
    d=csv(DDC)
    if d is not None:
        needed={'province_id','week_start','week_end','dengue_cases','case_status'}
        if needed-set(d.columns):raise ValueError(f'DDC merge missing columns: {sorted(needed-set(d.columns))}')
        d=d.copy();d['week_start']=pd.to_datetime(d.week_start,errors='coerce');d['week_end']=pd.to_datetime(d.week_end,errors='coerce')
        d['year']=d.week_start.dt.year
        d=d.loc[d.year.gt(2025)].copy()
        if 'province_en' not in d: d=d.merge(keys[['province_id','province_en']],on='province_id',how='left',validate='many_to_one')
        if 'health_region' not in d:d=d.merge(keys[['province_id','health_region']],on='province_id',how='left',validate='many_to_one')
        if 'week' in d:d['reporting_week']=pd.to_numeric(d.week,errors='coerce')
        elif 'epi_week' in d:d['reporting_week']=pd.to_numeric(d.epi_week,errors='coerce')
        else:
            # Derive sequential ordinal from unique DDC reporting starts (not ISO weeks).
            d['reporting_week']=d.week_start.map({v:i+1 for i,v in enumerate(sorted(d.week_start.unique()))})
        d['dengue_cases']=pd.to_numeric(d.dengue_cases,errors='coerce')
        d.loc[d.case_status.ne('observed'),'dengue_cases']=np.nan
        d['source']='DDC observed Top-5 provincial extraction'
        d=d[['year','reporting_week','week_start','week_end','province_id','province_en','health_region','dengue_cases','case_status','source']]
        base=pd.concat([base,d],ignore_index=True)
    base['year']=pd.to_numeric(base.year,errors='coerce').astype('Int64')
    base['reporting_week']=pd.to_numeric(base.reporting_week,errors='coerce').astype('Int64')
    base['week_start']=pd.to_datetime(base.week_start,errors='coerce')
    base['week_end']=pd.to_datetime(base.week_end,errors='coerce')
    if base.duplicated(['province_id','week_start']).any():
        raise ValueError('Duplicate province-week in surveillance input; no aggregation performed.')
    if base.week_start.isna().any() or base.week_end.isna().any():raise ValueError('Invalid source week dates.')
    return base,pop,keys

def population_for_year(pop,keys,year):
    latest=pop.loc[pop.year.le(year)].sort_values('year').drop_duplicates('province_key',keep='last')
    out=keys[['province_id','province_en']].copy();out['province_key']=out.province_en.map(key)
    out=out.merge(latest,on='province_key',how='left',validate='one_to_one')
    out=out.rename(columns={'year':'population_year','population':'population'})
    out['population_proxy']=out.population_year.ne(year)
    return out[['province_id','population','population_year','population_proxy']]

def chart_theme(fig,height=340):
    fig.update_layout(template='plotly_dark',height=height,paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=5,r=5,t=24,b=15),font=dict(family='Inter, Arial, sans-serif',color='#dbe9fb'),
        hoverlabel=dict(bgcolor='#182940',font_color='#edf8ff'))
    fig.update_xaxes(gridcolor='#283750',zeroline=False)
    fig.update_yaxes(gridcolor='#283750',zeroline=False)
    return fig

def incidence_color(v):
    if pd.isna(v):return '#637287'
    return '#72d6b1' if v==0 else '#b5e5a4' if v<=1 else '#f7d16b' if v<=5 else '#fb985b' if v<=10 else '#f06373'

def check_polygon_geometry(g):
    """Validate geographic coordinates before passing polygons to Plotly.

    Refuses malformed / world-spanning polygons rather than drawing a huge blue box.
    Geographic boundary data must be EPSG:4326 lon/lat.
    """
    issues=[]
    for i,feature in enumerate(g.get('features',[])):
        shape=feature.get('geometry') or {}
        typ=shape.get('type')
        if typ not in ('Polygon','MultiPolygon'):
            issues.append(f'Feature {i+1}: unexpected geometry type {typ}')
            continue
        coords=shape.get('coordinates',[])
        points=[]
        def visit(obj):
            if isinstance(obj,(list,tuple)) and len(obj)>=2 and all(isinstance(t,(int,float)) for t in obj[:2]):
                points.append((float(obj[0]),float(obj[1])))
            elif isinstance(obj,(list,tuple)):
                for child in obj:visit(child)
        visit(coords)
        name=feature.get('properties',{}).get('ADM1_EN') or str(i+1)
        if len(points)<4:
            issues.append(f'{name}: fewer than four geometry points')
            continue
        xs=[p[0] for p in points]; ys=[p[1] for p in points]
        if not (96.5<=min(xs)<=max(xs)<=106.7 and 4.5<=min(ys)<=max(ys)<=21.7):
            issues.append(f'{name}: outside Thailand lon/lat range; bounds {min(xs):.3f},{min(ys):.3f}–{max(xs):.3f},{max(ys):.3f}')
        elif max(xs)-min(xs)>4.5 or max(ys)-min(ys)>5.0:
            issues.append(f'{name}: province polygon spans an implausibly large area')
    return issues


@st.cache_data(ttl=300, max_entries=2, show_spinner=False)
def map_geometry():
    if not GEO.exists():return None,'Missing province boundaries (`dashboard/assets/thailand_adm1.geojson`). See `dashboard/assets/GEOJSON_SETUP.md`.'
    g=geojson(str(GEO),GEO.stat().st_mtime_ns)
    features=g.get('features',[])
    if len(features)!=77:return None,f'Boundary file contains {len(features)} features; expected exactly 77.'
    errors=check_polygon_geometry(g)
    if errors:return None,'Invalid province geometry: ' + '; '.join(errors[:4]) + '. Replace this GeoJSON with a valid WGS84 Thailand ADM1 file.'
    keys=['ADM1_EN','shapeName','NAME_1','name_en_canonical','name_en','name','province_en','province','NAME','NAME_EN']
    candidates=[]
    for prop in keys:
        names=[key(f.get('properties',{}).get(prop,'')) for f in features]
        if len(set(names))==77 and all(names):candidates.append((prop,names))
    if not candidates:return None,'GeoJSON names could not be identified uniquely for 77 provinces.'
    return (g,candidates),None

@st.cache_data(ttl=300, max_entries=4, show_spinner=False)
def bound_geo(keys):
    bundle,err=map_geometry()
    if err:return None,None,err
    gj,candidates=bundle
    for field,names in candidates:
        lookup=dict(zip(names,range(77)))
        matched=keys.province_en.map(key).map(lookup)
        if matched.notna().all() and len(set(matched))==77:
            # Feature IDs are from verified unique names; Bangkok included.
            gj=json.loads(json.dumps(gj))
            for i,f in enumerate(gj['features']):f['id']=str(i)
            return gj,dict(zip(keys.province_id,matched.astype(int).astype(str))),None
    field,names=candidates[0]
    geo_names=set(names)
    reference_names=set(keys.province_en.map(key))
    missing=sorted(reference_names-geo_names)
    extra=sorted(geo_names-reference_names)
    return None,None,f'Province name mismatch in {field}. Reference-only normalized names: {missing[:12]}; GeoJSON-only: {extra[:12]}. Please reconcile spelling instead of miscoloring provinces.'

def checked_scope(df,pop,year,region,province):
    t=df.loc[df.year.eq(year)].copy()
    if region!='All Regions':t=t.loc[t.health_region.astype(str).eq(str(region))]
    if province!='All Provinces':t=t.loc[t.province_en.eq(province)]
    t=t.merge(pop,on='province_id',how='left',validate='many_to_one')
    t['incidence']=np.where(t.population.gt(0)&t.dengue_cases.notna(),t.dengue_cases/t.population*100000,np.nan)
    t['available']=t.case_status.isin(['observed','observed_historical'])&t.dengue_cases.notna()
    t.loc[~t.available,['dengue_cases','incidence']]=np.nan
    t=t.sort_values(['province_id','week_start'])
    t['prev_cases']=t.groupby('province_id').dengue_cases.shift(1)
    t['prev_week_end']=t.groupby('province_id').week_end.shift(1)
    t.loc[t.prev_week_end.add(pd.Timedelta(days=1)).ne(t.week_start),'prev_cases']=np.nan
    t['delta']=np.where(t.prev_cases.gt(0),(t.dengue_cases-t.prev_cases)/t.prev_cases*100,np.nan)
    # YTD is unavailable once any unobserved province-week is encountered; never treat missing as zero.
    t['cumulative_cases']=t.groupby(['province_id','year'],dropna=False).dengue_cases.cumsum()
    t['complete_ytd']=t.groupby(['province_id','year'],dropna=False).available.cummin()
    t.loc[~t.complete_ytd,'cumulative_cases']=np.nan
    t['ytd_incidence']=np.where(t.population.gt(0),t.cumulative_cases/t.population*100000,np.nan)
    return t

def metric_card(title,value,small='',kind=''):
    icon={'cases':'activity','population':'users','change':'trending-up','coverage':'map-pin'}.get(kind,'')
    st.markdown(f'''<div class="surv-kpi"><div class="surv-kpi-label">{title}</div>
        <div class="surv-kpi-value">{value}</div><div class="surv-kpi-foot">{small}</div></div>''',unsafe_allow_html=True)

def format_cases(n):return f'{int(n):,}' if pd.notna(n) else '—'

BLUE_SCALE=[[0,'#d8edf5'],[.18,'#b2d8e9'],[.40,'#75b2d2'],[.64,'#397eaf'],[.84,'#15478b'],[1,'#101b71']]

def thailand_view(fig,height=570):
    """Geo axes clipped to Thailand; do NOT use fitbounds or mapbox tiles."""
    fig.update_geos(
        projection_type='mercator',
        lonaxis_range=[96.7,106.5],
        lataxis_range=[4.6,21.4],
        visible=False,showframe=False,showcoastlines=False,
        showcountries=False,showland=False,showocean=False,showlakes=False,
        bgcolor='rgba(0,0,0,0)')
    fig.update_layout(
        geo=dict(bgcolor='rgba(0,0,0,0)'),height=height,
        paper_bgcolor='#f8fbff',plot_bgcolor='#f8fbff',
        margin=dict(l=0,r=28,t=6,b=6),
        font=dict(family='Inter, Segoe UI, sans-serif',color='#17345c'),
        dragmode='pan',
        annotations=[dict(x=.04,y=.98,xref='paper',yref='paper',
            text='N ↑',showarrow=False,font=dict(color='#263f5b',size=13))])
    return fig

def render_map(selected, metric, details, all_refs, geo, feature_lookup, choose):
    """Background-free, province-level geographic choropleth (not map tiles)."""
    area=all_refs[['province_id','province_en','health_region']].copy().merge(
        selected,on='province_id',how='left',suffixes=('','_data'))
    area['polygon_id']=area.province_id.map(feature_lookup)
    val={'Weekly incidence':'incidence','Weekly cases':'dengue_cases','YTD incidence':'ytd_incidence'}[metric]
    area['value']=pd.to_numeric(area[val],errors='coerce')
    fig=go.Figure()
    unknown=area.loc[area.value.isna()].copy()
    if len(unknown):
        fig.add_trace(go.Choropleth(geojson=geo,locations=unknown.polygon_id,
            featureidkey='id',z=[0]*len(unknown),zmin=0,zmax=1,
            colorscale=[[0,'#b6becb'],[1,'#b6becb']],showscale=False,
            marker=dict(line=dict(color='#6d809a',width=.5)),
            customdata=unknown[['province_en']].to_numpy(),
            hovertemplate='<b>%{customdata[0]}</b><br>No verified DDC record<extra></extra>'))
    valid=area.loc[area.value.notna()].copy()
    if len(valid):
        valid['hover_cases']=valid.dengue_cases.map(lambda v:f'{v:,.0f}' if pd.notna(v) else 'N/A')
        valid['hover_inc']=valid.incidence.map(lambda v:f'{v:.2f}' if pd.notna(v) else 'N/A')
        valid['hover_status']=valid.case_status.fillna('unknown')
        fig.add_trace(go.Choropleth(geojson=geo,locations=valid.polygon_id,
            featureidkey='id',z=valid.value.astype(float),zmin=0,
            zmax=max(float(valid.value.max()),1e-8),colorscale=BLUE_SCALE,
            showscale=True,colorbar=dict(title=dict(text=metric,side='top'),
                thickness=13,len=.65,x=1.00,outlinewidth=0,tickfont=dict(color='#3f536b')),
            marker=dict(line=dict(color='#617c99',width=.55)),
            customdata=valid[['province_en','health_region','hover_cases','hover_inc','hover_status']].to_numpy(dtype=object),
            hovertemplate='<b>%{customdata[0]}</b> · Region %{customdata[1]}<br>Reported cases: %{customdata[2]}<br>Weekly incidence /100k: %{customdata[3]}<br>Source: %{customdata[4]}<extra></extra>'))
    highlight=area.loc[area.province_en.eq(choose)]
    if not highlight.empty:
        fig.add_trace(go.Choropleth(geojson=geo,locations=highlight.polygon_id,
            featureidkey='id',z=[0],showscale=False,
            colorscale=[[0,'rgba(255,255,255,0)'],[1,'rgba(255,255,255,0)']],
            marker=dict(line=dict(color='#22d3ee',width=2.3)),hoverinfo='skip'))
    thailand_view(fig,height=560)
    try:
        event=st.plotly_chart(fig,use_container_width=True,key='surveillance_choropleth',on_select='rerun',selection_mode='points')
    except TypeError:
        event=st.plotly_chart(fig,use_container_width=True,key='surveillance_choropleth')
    if event and getattr(event,'selection',None):
        points=event.selection.get('points',[]) if hasattr(event.selection,'get') else []
        if points:
            inv={v:k for k,v in feature_lookup.items()}
            province_id=inv.get(str(points[0].get('location')))
            match=all_refs.loc[all_refs.province_id.eq(province_id),'province_en']
            if not match.empty and match.iloc[0]!=st.session_state.get('surv_selected_province'):
                st.session_state['surv_selected_province']=match.iloc[0]
                st.rerun()
    st.caption('Blue intensity represents incidence or cases, not official risk labels. Grey provinces have no verified DDC observation.')


def _current_thailand_reporting_week():
    """DDC calendar: January 1 through first Saturday is week 1."""
    from datetime import datetime, timedelta, date
    from zoneinfo import ZoneInfo
    today = datetime.now(ZoneInfo('Asia/Bangkok')).date()
    jan1 = date(today.year, 1, 1)
    first_saturday = jan1 + timedelta(days=(5 - jan1.weekday()) % 7)
    if today <= first_saturday:
        return today.year, 1, jan1, first_saturday
    days_after = (today - (first_saturday + timedelta(days=1))).days
    week_number = 2 + days_after // 7
    week_begin = first_saturday + timedelta(days=1 + (week_number-2)*7)
    week_finish = min(week_begin + timedelta(days=6), date(today.year, 12, 31))
    return today.year, week_number, week_begin, week_finish


def page_overview():
    """Reference-inspired compact national overview, using only real project outputs.

    Top-line national case counts are taken ONLY from attributed official DDC
    summaries; provincial Top-5 subsets never substitute for national counts.
    """
    from html import escape

    st.markdown("""<style>
    /* Scoped to the new Overview components; other five pages are unchanged. */
    .ov-top {display:flex;align-items:center;justify-content:space-between;
        gap:12px;flex-wrap:wrap;margin:0 0 16px}
    .ov-title {font-size:29px;font-weight:780;letter-spacing:-.6px;color:#e9f2ff}
    .ov-week {font-size:12px;color:#bcd5ef;border:1px solid #293851;
        background:#141e32;border-radius:8px;padding:9px 12px}
    .ov-kpi {background:#141e32;border:1px solid #293851;border-radius:12px;
        padding:16px 14px;min-height:113px;height:100%}
    .ov-kpi-label {font-size:12px;color:#a4b4cd;margin-bottom:6px}
    .ov-kpi-num {font-size:27px;color:#f0f5ff;font-weight:750;line-height:1.25}
    .ov-kpi-foot {font-size:11px;color:#8196b5;margin-top:7px}
    .ov-card-title {font-size:23px;color:#e9f2ff;font-weight:750;
        margin:2px 0 12px}
    .ov-substat {color:#92a7c4;font-size:12px;line-height:1.55}
    .ov-monitor {display:flex;align-items:center;justify-content:space-between;
        gap:12px;font-size:13px;padding:8px 0;border-bottom:1px solid #283750}
    .ov-monitor-name {color:#e4eefc;font-weight:600;white-space:nowrap}
    .ov-monitor-value {font-size:11px;color:#b5c8e5;white-space:nowrap}
    .ov-monitor-bar {background:#24324c;height:6px;border-radius:10px;
        overflow:hidden;margin-top:6px}
    .ov-monitor-fill {background:linear-gradient(90deg,#317eb0,#22d3ee);height:100%}
    .ov-weather-grid {display:grid;grid-template-columns:1fr 1fr;gap:16px}
    .ov-weather-num {font-size:23px;font-weight:700;color:#e9f2ff}
    .ov-weather-label {font-size:11px;color:#95a8c6}
    .ov-summary {background:#141e32;border:1px solid #293851;border-radius:12px;
        padding:18px 20px;margin-top:15px}
    .ov-summary h4 {margin:0 0 8px;font-size:19px;color:#e9f2ff}
    .ov-summary p {margin:0;color:#b7c9e2;font-size:13px;line-height:1.7}
    @media(max-width:760px){.ov-title{font-size:24px}.ov-kpi-num{font-size:23px}}
    </style>""", unsafe_allow_html=True)

    current_year, current_week, current_begin, current_end = _current_thailand_reporting_week()
    st.markdown(
        '<div class="ov-top"><div class="ov-title">Thailand Dengue Weekly Overview</div>'
        f'<div class="ov-week">Week {current_week} · {current_begin:%d %b}–'
        f'{current_end:%d %b %Y}</div></div>', unsafe_allow_html=True)

    try:
        history, _, refs = all_history()
    except Exception as exc:
        st.error(f'Cannot read DDC history: {exc}')
        return

    reporting = (history.loc[history.year.le(current_year),
                             ['year','reporting_week','week_start','week_end']]
                 .dropna(subset=['year','reporting_week','week_start'])
                 .drop_duplicates().sort_values(['week_start','week_end']))
    if reporting.empty:
        st.info('No historical reporting weeks are available.')
        return
    latest = reporting.iloc[-1]
    year, week = int(latest.year), int(latest.reporting_week)
    latest_start = pd.Timestamp(latest.week_start)
    latest_end = pd.Timestamp(latest.week_end)

    from .ddc_reports import _official_summary, OFFICIAL_SUMMARY, official_summary_frame
    official, _ = _official_summary(year, week)
    previous_official = None
    if official:
        try:
            summaries = official_summary_frame()
            if summaries is None:
                raise ValueError("Optional national DDC totals unavailable")
            summaries['year'] = pd.to_numeric(summaries.year, errors='coerce')
            summaries['week'] = pd.to_numeric(summaries.week, errors='coerce')
            prior = summaries.loc[(summaries.year == year) & (summaries.week == week - 1)]
            if len(prior) == 1:
                previous_official, _ = _official_summary(year, week - 1)
        except (ValueError, OSError, KeyError):
            pass

    risk_path = BASE / 'data/processed/thailand_next_week_risk.csv'
    risk = csv(risk_path)
    if risk is not None and not risk.empty and 'predicted_cases' in risk.columns:
        risk = risk.copy()
        risk['predicted_cases'] = pd.to_numeric(risk.predicted_cases, errors='coerce')
        if risk.predicted_cases.isna().any() or risk.predicted_cases.lt(0).any():
            risk = None
        elif 'forecast_week_start' in risk.columns:
            risk['forecast_week_start'] = pd.to_datetime(risk.forecast_week_start, errors='coerce')
            valid_dates = risk.forecast_week_start.dropna().unique()
            if len(valid_dates) != 1:
                risk = None
    else:
        risk = None
    if risk is not None and 'province_en' in risk.columns and risk.province_en.nunique() != 77:
        # Do not label a subset as a national forecast.
        risk = None

    next_forecast = int(risk.predicted_cases.sum()) if risk is not None else None
    week_new = int(official['weekly_new_cases']) if official else None
    ytd = int(official['ytd_cases']) if official else None
    delta = None
    if (week_new is not None and previous_official is not None
            and previous_official['weekly_new_cases'] > 0):
        delta = (week_new / previous_official['weekly_new_cases'] - 1) * 100

    def kpi(label, value, note):
        st.markdown(
            '<div class="ov-kpi">'
            f'<div class="ov-kpi-label">{escape(label)}</div>'
            f'<div class="ov-kpi-num">{escape(str(value))}</div>'
            f'<div class="ov-kpi-foot">{escape(note)}</div>'
            '</div>', unsafe_allow_html=True)

    # 4 KPI cards from the provided design, without substituting partial counts.
    columns = st.columns(4, gap='small')
    cards = [
        ('Cumulative Cases', f'{ytd:,}' if ytd is not None else '—',
         f'{year} · official DDC YTD' if ytd is not None else 'Official national total unavailable'),
        ('Weekly New Cases', f'{week_new:,}' if week_new is not None else '—',
         f'DDC week {week} · reported' if week_new is not None else 'Official weekly total unavailable'),
        ('Week-over-Week', f'{delta:+.1f}%' if delta is not None else '—',
         'Official national week-to-week change' if delta is not None else 'Comparable national totals unavailable'),
        ('Next Week Forecast', f'{next_forecast:,}' if next_forecast is not None else '—',
         'LightGBM · 77 provinces' if next_forecast is not None else 'Forecast not available'),
    ]
    for col, (label, value, note) in zip(columns, cards):
        with col:
            kpi(label, value, note)

    with st.container(border=True):
        st.markdown('<div class="ov-card-title">National Dengue Cases: Historical Trends & Current-Week Forecast</div>',
                    unsafe_allow_html=True)
        st.caption(
            "Explore historical dengue case trends across Thailand's 77 provinces "
            "and predicted cases for the current reporting week."
        )
        # Prefer exact national weekly totals when available; otherwise label the
        # provincial Top-5 subset explicitly, and never connect it to the forecast.
        records = (history.loc[(history.year == year) & (history.week_start <= latest_start)]
                   .groupby('week_start', as_index=False)
                   .agg(cases=('dengue_cases', lambda v: v.sum(min_count=1)),
                        observed=('case_status', lambda v: v.isin(['observed','observed_historical']).sum()),
                        provinces=('province_id','nunique'))
                   .sort_values('week_start').tail(12))
        fig = go.Figure()
        used_official_series = False
        try:
            raw = official_summary_frame()
            if raw is not None:
                raw['year'] = pd.to_numeric(raw.year, errors='coerce')
                raw['week'] = pd.to_numeric(raw.week, errors='coerce')
                raw['weekly_new_cases'] = pd.to_numeric(raw.weekly_new_cases, errors='coerce')
                weeks = reporting.loc[reporting.year.eq(year), ['reporting_week','week_start']].copy()
                weeks['week'] = pd.to_numeric(weeks.reporting_week, errors='coerce')
                nat = raw.loc[raw.year.eq(year)].merge(weeks, on='week', how='inner')
                nat = nat.loc[nat.weekly_new_cases.notna() & nat.weekly_new_cases.ge(0)
                              & nat.source_url.fillna('').astype(str).str.strip().ne('')]
                nat = nat.drop_duplicates('week_start').sort_values('week_start').tail(12)
                if not nat.empty:
                    fig.add_trace(go.Scatter(x=nat.week_start, y=nat.weekly_new_cases,
                        mode='lines+markers', name='Reported cases · official national',
                        line=dict(color='#3f91ce',width=3),marker=dict(size=7),
                        hovertemplate='Week of %{x|%d %b %Y}<br>National cases: %{y:,.0f}<extra></extra>'))
                    used_official_series = True
        except (KeyError, ValueError, OSError):
            pass
        if not used_official_series:
            fig.add_trace(go.Scatter(x=records.week_start, y=records.cases,
                mode='lines+markers', name='Observed provincial subset · incomplete',
                line=dict(color='#e7b663',width=2,dash='dot'),
                marker=dict(size=8,symbol='x'),
                customdata=records[['observed','provinces']].to_numpy(),
                hovertemplate='Week of %{x|%d %b %Y}<br>Visible Top-5 cases: %{y:,.0f}'
                              '<br>Observed provinces: %{customdata[0]:.0f}/77'
                              '<extra></extra>'))
        if risk is not None:
            forecast_date = (pd.to_datetime(risk.forecast_week_start.iloc[0])
                             if 'forecast_week_start' in risk else latest_end + pd.Timedelta(days=1))
            fig.add_trace(go.Scatter(x=[forecast_date],y=[next_forecast],
                mode='markers',name='LightGBM forecast',
                marker=dict(size=14,color='#45d2a4',symbol='diamond',line=dict(color='#aaf6dc',width=1.5)),
                hovertemplate='Forecast week of %{x|%d %b %Y}<br>Predicted cases: %{y:,.0f}<extra></extra>'))
        fig.update_layout(template='plotly_dark',height=345,
            paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#c7d6ed',family='Inter,Arial'),
            margin=dict(l=8,r=14,t=8,b=18),xaxis_title=None,yaxis_title='Dengue cases',
            legend=dict(orientation='h',y=-.25,x=.02),hovermode='x unified')
        fig.update_xaxes(showgrid=False, tickformat='%b %d')
        fig.update_yaxes(gridcolor='#26334b',zeroline=False)
        st.plotly_chart(fig,use_container_width=True)

    bottom_left, bottom_right = st.columns([1,1], gap='medium')
    with bottom_left, st.container(border=True):
        st.markdown('<div class="ov-card-title">Weather Conditions</div>',
                    unsafe_allow_html=True)
        weather = csv(BASE / 'data/interim/thailand_weather_weekly.csv')
        weather_ok = False
        if weather is not None and {'week_start','province_id'}.issubset(weather.columns):
            weather = weather.copy()
            weather['week_start'] = pd.to_datetime(weather.week_start, errors='coerce')
            w = weather.loc[weather.week_start.eq(latest_start)]
            if 'complete_weather_week' in w:
                w = w.loc[pd.to_numeric(w.complete_weather_week,errors='coerce').eq(1)]
            weather_ok = w.province_id.nunique() == 77
            def weather_mean(field):
                return pd.to_numeric(w[field],errors='coerce').mean() if field in w else np.nan
            def weather_total_avg(field):
                return pd.to_numeric(w[field],errors='coerce').mean() if field in w else np.nan
        if weather_ok:
            temp = weather_mean('temp_mean')
            rh = weather_mean('rh_mean')
            rain = weather_total_avg('rainfall_total')
            st.markdown('<div class="ov-weather-grid">'
                f'<div><div class="ov-weather-num">{temp:.1f}°C</div>'
                '<div class="ov-weather-label">Mean temperature</div></div>'
                f'<div><div class="ov-weather-num">{rh:.1f}%</div>'
                '<div class="ov-weather-label">Mean relative humidity</div></div>'
                f'<div><div class="ov-weather-num">{rain:.1f} mm</div>'
                '<div class="ov-weather-label">Mean provincial weekly rainfall</div></div>'
                '<div><div class="ov-weather-num">77 / 77</div>'
                '<div class="ov-weather-label">Provinces with complete weather</div></div>'
                '</div>',unsafe_allow_html=True)
        else:
            st.info('Complete 77-province weather data are not available for the latest DDC week.')

    with bottom_right, st.container(border=True):
        st.markdown('<div class="ov-card-title">Provinces to Monitor</div>',
                    unsafe_allow_html=True)
        if risk is None or not {'province_en','predicted_weekly_incidence_per_100k'}.issubset(risk.columns):
            st.info('Province forecasts are not available.')
        else:
            risk['predicted_weekly_incidence_per_100k'] = pd.to_numeric(
                risk.predicted_weekly_incidence_per_100k,errors='coerce')
            top = risk.dropna(subset=['predicted_weekly_incidence_per_100k']).nlargest(
                3,'predicted_weekly_incidence_per_100k')
            maximum = max(float(top.predicted_weekly_incidence_per_100k.max()),1e-9) if len(top) else 1
            for _, r in top.iterrows():
                rate = float(r.predicted_weekly_incidence_per_100k)
                pct = min(100,max(0,rate/maximum*100))
                name = escape(str(r.province_en))
                st.markdown('<div class="ov-monitor"><div style="width:100%">'
                    '<div style="display:flex;justify-content:space-between;gap:8px">'
                    f'<span class="ov-monitor-name">{name}</span>'
                    f'<span class="ov-monitor-value">{rate:.2f} per 100k</span>'
                    '</div><div class="ov-monitor-bar">'
                    f'<div class="ov-monitor-fill" style="width:{pct:.1f}%"></div>'
                    '</div></div></div>',unsafe_allow_html=True)
            if top.empty:
                st.info('No valid provincial incidence forecasts are available.')

    # Data-grounded summary, deliberately compact and distinct from official alerts.
    notes = []
    if risk is not None and {'risk_level','province_en'}.issubset(risk.columns):
        high = int(risk.risk_level.eq('High').sum())
        notes.append(f'{high} provinces are in the study-defined High relative-risk category.')
    if not used_official_series:
        notes.append('Recent DDC provincial reporting is incomplete; charted observations are not national totals.')
    if next_forecast is not None:
        notes.append(f'LightGBM forecasts {next_forecast:,} cases for the next available reporting week.')
    st.markdown('<div class="ov-summary"><h4>Surveillance Summary</h4><p>'
                +escape(' '.join(notes) or 'Data will appear when records are available.')
                +'</p></div>',unsafe_allow_html=True)
    with st.expander('Data sources and limitations',expanded=False):
        st.write('Official national totals are shown only if the separately verified DDC summary is available. '
                 'DDC Top-5 province observations must not be treated as a complete national total. '
                 'Risk levels use study-defined historical incidence percentiles; estimated cases and '
                 'weather-source differences introduce additional uncertainty.')


# Page 2: wireframe-aligned forecast panel and transparent polygon heatmap.
# This intentionally avoids Plotly's geographic projection, which caused the
# rectangular viewport / tiny Thailand rendering in the earlier releases.

def _outer_rings(geometry):
    typ = (geometry or {}).get('type')
    coords = (geometry or {}).get('coordinates', [])
    if typ == 'Polygon':
        polygons = [coords]
    elif typ == 'MultiPolygon':
        polygons = coords
    else:
        return []
    return [poly[0] for poly in polygons if poly and poly[0]]


def _ring_area(ring):
    return abs(sum(float(a[0]) * float(b[1]) - float(b[0]) * float(a[1])
                   for a, b in zip(ring, ring[1:] + ring[:1]))) / 2


def _validated_map_polygons(refs):
    """Return data-keyed province features after strict, independent checks."""
    if not GEO.exists():
        return None, ("Missing `dashboard/assets/thailand_adm1.geojson`. "
                      "Run `python dashboard/repair_thailand_map.py --replace`.")
    try:
        g = geojson(str(GEO), GEO.stat().st_mtime_ns)
        features = g['features']
    except (ValueError, KeyError, TypeError) as e:
        return None, f'Unable to parse Thailand boundary GeoJSON: {e}'
    if len(features) != 77:
        return None, f'Expected exactly 77 province boundaries, found {len(features)}.'
    source_fields = ('ADM1_EN', 'name_en_canonical', 'shapeName', 'NAME_1', 'name_en',
                     'province_en', 'name', 'NAME_EN')
    ref_names = {key(n): n for n in refs.province_en}
    winner = None
    for field in source_fields:
        mapped = {}
        for f in features:
            props = f.get('properties') or {}
            nm = key(props.get(field, ''))
            if nm in mapped:
                break
            mapped[nm] = f
        if len(mapped) == 77 and set(mapped) == set(ref_names):
            winner = mapped
            break
    if winner is None:
        example = (features[0].get('properties') or {}) if features else {}
        return None, ('The 77 province names do not match the project reference. '
                      f'Available GeoJSON properties: {list(example)[:12]}. '
                      'Try `python dashboard/repair_thailand_map.py --replace`.')

    result = {}
    for normalized_name, feature in winner.items():
        display_name = ref_names[normalized_name]
        rings = _outer_rings(feature.get('geometry'))
        if not rings:
            return None, f'{display_name} has no Polygon or MultiPolygon coordinates.'
        checked = []
        for ring in rings:
            try:
                pairs = [(float(p[0]), float(p[1])) for p in ring]
            except (TypeError, ValueError, IndexError):
                return None, f'{display_name} contains invalid polygon coordinates.'
            if len(pairs) < 4:
                return None, f'{display_name} has an incomplete polygon ring.'
            lon = [p[0] for p in pairs]
            lat = [p[1] for p in pairs]
            if not (96.0 <= min(lon) <= max(lon) <= 107.0
                    and 4.0 <= min(lat) <= max(lat) <= 22.0):
                return None, f'{display_name} has coordinates outside Thailand.'
            # A single Thai province cannot cover a giant rectangle / the entire country.
            if max(lon)-min(lon) > 4.5 or max(lat)-min(lat) > 5.5 or _ring_area(pairs) > 5:
                return None, (f'{display_name} has implausibly large polygon bounds. '
                              'The old GeoJSON may be corrupt; run the boundary repair command.')
            if pairs[0] != pairs[-1]:
                pairs.append(pairs[0])
            checked.append(pairs)
        result[display_name] = checked
    return result, None


def _blue_for_value(value, vmax):
    if pd.isna(value):
        return '#637287'
    if vmax <= 0:
        fraction = 0.0
    else:
        fraction = min(max(float(value) / vmax, 0.0), 1.0)
    from plotly.colors import sample_colorscale
    return sample_colorscale(BLUE_SCALE, fraction)[0]


def _polygon_plot(provinces, all_risk, filtered, selected_name):
    """Transparent, province-filled map with pan, scroll zoom and toolbar.

    Axis ranges come from the verified province geometry, so northern/southern
    provinces cannot be cut off by a stale hardcoded viewport.
    """
    fig = go.Figure()
    by_name = {r.province_en: r for r in all_risk.itertuples(index=False)}
    in_scope = set(filtered.province_en)
    valid = filtered.predicted_weekly_incidence_per_100k.dropna()
    vmax = float(valid.max()) if len(valid) else 0.0
    ordered = sorted(provinces.items(), key=lambda kv: -sum(_ring_area(r) for r in kv[1]))
    min_x, max_x, min_y, max_y = 180.0, -180.0, 90.0, -90.0
    for name, rings in ordered:
        record = by_name.get(name)
        present = record is not None and name in in_scope
        rate = getattr(record, 'predicted_weekly_incidence_per_100k', np.nan) if present else np.nan
        predicted_cases = getattr(record, 'predicted_cases', np.nan) if present else np.nan
        category = getattr(record, 'risk_level', 'Missing') if present else 'Outside filters'
        fill = _blue_for_value(rate, vmax)
        border = '#22d3ee' if name == selected_name else '#7188a3'
        border_width = 2.6 if name == selected_name else .65
        
        # Province tooltip displayed when hovering over the map
        if present and pd.notna(rate):
            detail = (
                f"<b>{name}</b>"
                f"<br>Predicted dengue cases: {int(predicted_cases):,}"
                f"<br>Weekly incidence rate: {float(rate):.2f} per 100,000"
                f"<br>Risk level: {category}"
            )
        else:
            detail = (
                f"<b>{name}</b>"
                "<br>No forecast available for selected geography"
            )

        for ring in rings:
            xs = [float(lon) for lon, _ in ring]
            ys = [float(lat) for _, lat in ring]
            min_x, max_x = min(min_x, min(xs)), max(max_x, max(xs))
            min_y, max_y = min(min_y, min(ys)), max(max_y, max(ys))
            # The original fill-only hover sometimes displayed only Plotly's
            # trace name. Supply explicit per-vertex hover text AND allow point
            # hover, so province information is available at boundaries too.
            # These markers are invisible and do not change the map appearance.
            fig.add_trace(go.Scatter(
                x=xs, y=ys,
                mode='lines+markers',
                fill='toself',
                fillcolor=fill,
                line=dict(color=border, width=border_width),
                marker=dict(size=7, opacity=0),
                text=[detail] * len(xs),
                hovertext=[detail] * len(xs),
                hoveron='points+fills',
                hoverinfo='text',
                hovertemplate='%{hovertext}<extra></extra>',
                name=name,
                showlegend=False,
            ))
    padx = max(.3, (max_x-min_x)*.045)
    pady = max(.4, (max_y-min_y)*.035)
    fig.update_layout(
        autosize=True, height=690, margin=dict(l=2, r=2, t=12, b=8),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter, Segoe UI, sans-serif', color='#dbe9fb'),
        hoverlabel=dict(bgcolor='#10182a', font_color='#e9f2ff'),
        showlegend=False, dragmode='pan',
        xaxis=dict(visible=False, range=[min_x-padx,max_x+padx],
                   fixedrange=False, showgrid=False, zeroline=False),
        yaxis=dict(visible=False, range=[min_y-pady,max_y+pady],
                   fixedrange=False, scaleanchor='x', scaleratio=1,
                   showgrid=False, zeroline=False),
    )
    return fig, vmax

def _metric_strip(df):
    if df.empty:
        return [('Forecast dengue cases','—','Filtered geography · next week'),
                ('Predicted incidence /100k','—','Population-weighted · filtered geography'),
                ('Highest-incidence province','—','Ranked by forecast rate'),
                ('High-risk provinces','0','Study-defined P50/P75 risk')]
    cases = int(pd.to_numeric(df.predicted_cases, errors='coerce').sum())
    if ('population_denominator' in df and df.population_denominator.notna().all()
            and df.population_denominator.gt(0).all()):
        rate = cases / df.population_denominator.sum() * 100000
        rate_str = f'{rate:.2f}'
    else:
        rate_str = '—'
    ranked = df.sort_values('predicted_weekly_incidence_per_100k', ascending=False)
    return [('Forecast dengue cases',f'{cases:,}','Filtered geography · next week'),
            ('Predicted incidence /100k',rate_str,'Population-weighted · filtered geography'),
            ('Highest-incidence province',str(ranked.province_en.iloc[0]),'Ranked by forecast rate'),
            ('High-risk provinces',str(int(df.risk_level.eq('High').sum())),'Study-defined P50/P75 risk')]


def _top_forecast_cards(region_data):
    """Top 3 by next-week predicted incidence, plus largest absolute case burden.

    Ranking follows the selected health region, not the selected province, so
    selecting a province does not make all ranking cards show the same place.
    """
    ranked = region_data.dropna(subset=['predicted_weekly_incidence_per_100k']).sort_values(
        ['predicted_weekly_incidence_per_100k', 'province_en'],
        ascending=[False, True], kind='stable')
    cards = []
    for i in range(3):
        if i < len(ranked):
            row = ranked.iloc[i]
            cards.append((f'#{i + 1} · Highest incidence',
                          str(row.province_en),
                          f'{float(row.predicted_weekly_incidence_per_100k):.2f} per 100,000 · {int(row.predicted_cases):,} cases'))
        else:
            cards.append((f'#{i + 1} · Highest incidence', '—', 'No additional province in this region'))
    cases = region_data.dropna(subset=['predicted_cases']).sort_values(
        ['predicted_cases', 'province_en'], ascending=[False, True], kind='stable')
    if not cases.empty:
        row = cases.iloc[0]
        cards.append(('Highest predicted case count', str(row.province_en),
                      f'{int(row.predicted_cases):,} predicted cases · {float(row.predicted_weekly_incidence_per_100k):.2f} per 100,000'))
    else:
        cards.append(('Highest predicted case count', '—', 'No available province'))
    return cards


def _forecast_province_history(name, risk):
    hist = csv(EST)
    if hist is None or not {'province_en', 'week_start', 'cases_for_forecasting'}.issubset(hist.columns):
        st.info('Historical case data are unavailable.')
        return

    hist = hist.loc[hist.province_en.map(key).eq(key(name))].copy()
    hist['week_start'] = pd.to_datetime(hist.week_start, errors='coerce')
    hist['cases_for_forecasting'] = pd.to_numeric(hist.cases_for_forecasting, errors='coerce')
    hist = hist.dropna(subset=['week_start', 'cases_for_forecasting']).sort_values('week_start').tail(12)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist.week_start, y=hist.cases_for_forecasting,
        mode='lines+markers', line=dict(color='#22d3ee', width=2),
        marker=dict(size=5), name='History',
        hovertemplate='%{x|%d %b %Y}<br>%{y:,.0f} cases<extra>History</extra>'
    ))
    selected = risk.loc[risk.province_en.eq(name)]
    if not selected.empty:
        r = selected.iloc[0]
        fig.add_trace(go.Scatter(
            x=[pd.to_datetime(r.forecast_week_start)], y=[r.predicted_cases],
            mode='markers', marker=dict(color='#9b84ff', size=12, symbol='diamond'),
            name='Forecast',
            hovertemplate='%{x|%d %b %Y}<br>%{y:,.0f} predicted cases<extra>Forecast</extra>'
        ))

    chart_theme(fig, 305)
    fig.update_layout(
        margin=dict(l=8, r=8, t=12, b=58),
        legend=dict(orientation='h', x=0, xanchor='left', y=-0.29,
                    yanchor='top', font=dict(size=10), bgcolor='rgba(0,0,0,0)'),
        showlegend=True,
    )
    fig.update_xaxes(tickformat='%b %d', nticks=4, tickangle=0,
                     tickfont=dict(size=10), automargin=True, title=None)
    fig.update_yaxes(title=None, nticks=5, tickfont=dict(size=10),
                     rangemode='tozero', automargin=True)
    st.plotly_chart(fig, use_container_width=True,
                    config={'displayModeBar': False, 'responsive': True})


def _render_national_forecast_trend(risk):
    """Show real national weekly history plus next-week nationwide forecast.

    Priority: verified official DDC national weekly totals. DDC Top-5 province
    extracts are never treated as complete national case counts. Partial
    observations are clearly distinguished and never joined to the forecast.
    """
    from .ddc_reports import official_summary_frame

    if risk is None or risk.empty:
        st.info('No current dengue forecast is available.')
        return
    risk = risk.copy()
    risk['forecast_week_start'] = pd.to_datetime(risk['forecast_week_start'], errors='coerce')
    starts = risk['forecast_week_start'].dropna().unique()
    if len(starts) != 1:
        st.warning('Forecast dates are missing or inconsistent across provinces.')
        return
    forecast_start = pd.Timestamp(starts[0]).normalize()
    fig = go.Figure()
    national = pd.DataFrame(columns=['week_start', 'cases'])
    try:
        raw = official_summary_frame()
        needed = {'year', 'week', 'weekly_new_cases', 'source_url'}
        if raw is not None and needed.issubset(raw.columns):
            raw = raw.copy()
            for col in ['year', 'week', 'weekly_new_cases']:
                raw[col] = pd.to_numeric(raw[col], errors='coerce')
            raw = raw.loc[
                raw['year'].notna() & raw['week'].notna()
                & raw['weekly_new_cases'].notna()
                & raw['weekly_new_cases'].ge(0)
                & raw['source_url'].fillna('').astype(str).str.strip().ne('')
            ]
            # The source stores DDC epidemiological week starts; do not
            # reinterpret them as ISO week numbers.
            if 'week_start' in raw.columns:
                raw['week_start'] = pd.to_datetime(raw['week_start'], errors='coerce')
            else:
                raw['week_start'] = pd.NaT
            raw = raw.loc[raw['week_start'].notna()
                          & raw['week_start'].lt(forecast_start)]
            # If duplicates exist, a later publication supersedes an older one.
            if 'recorded_at' in raw.columns:
                raw = raw.sort_values('recorded_at')
            raw = raw.drop_duplicates('week_start', keep='last')
            national = (raw[['week_start', 'weekly_new_cases']]
                        .rename(columns={'weekly_new_cases': 'cases'})
                        .sort_values('week_start').tail(12).reset_index(drop=True))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        st.warning(f'Unable to read official national weekly history: {exc}')

    # If official totals are entirely unavailable, show only provincially
    # OBSERVED partial totals and identify them as incomplete.
    partial = pd.DataFrame(columns=['week_start', 'cases', 'observed'])
    if national.empty:
        try:
            history, _, _ = all_history()
            h = history.copy()
            h['week_start'] = pd.to_datetime(h['week_start'], errors='coerce')
            h['dengue_cases'] = pd.to_numeric(h['dengue_cases'], errors='coerce')
            h = h.loc[h['week_start'].lt(forecast_start)
                      & h['case_status'].isin(['observed', 'observed_historical'])
                      & h['dengue_cases'].notna()]
            weeks = (h.groupby('week_start', as_index=False)
                     .agg(cases=('dengue_cases', 'sum'),
                          observed=('province_id', 'nunique'))
                     .sort_values('week_start').tail(12))
            complete = weeks.loc[weeks['observed'].eq(77)]
            if not complete.empty:
                national = complete[['week_start', 'cases']].copy()
            partial = weeks.loc[weeks['observed'].lt(77)].copy()
        except (ValueError, KeyError, TypeError, OSError) as exc:
            st.warning(f'Historical provincial series unavailable: {exc}')

    # Time spacing is always weekly. Never imply an unobserved weekly total is 0.
    if not national.empty:
        national = national.sort_values('week_start')
        # Split observed periods at gaps, so lines do not cross missing weeks.
        segment = (national['week_start'].diff().dt.days.ne(7)).cumsum()
        for i, (_, part) in enumerate(national.groupby(segment)):
            fig.add_trace(go.Scatter(
                x=part['week_start'], y=part['cases'], mode='lines+markers',
                name='Historical Dengue Cases (official DDC)' if i == 0 else None,
                showlegend=(i == 0),
                line=dict(color='#f2b84b', width=2.5),
                marker=dict(color='#f2b84b', size=8),
                hovertemplate='Week starting %{x|%d %b %Y}<br>Official DDC cases: %{y:,.0f}<extra></extra>'))
    elif not partial.empty:
        fig.add_trace(go.Scatter(
            x=partial['week_start'], y=partial['cases'], mode='markers',
            name='Observed provinces only (not national)',
            marker=dict(color='#f2b84b', size=10, symbol='x'),
            customdata=partial[['observed']].to_numpy(),
            hovertemplate='Week starting %{x|%d %b %Y}<br>Observed subset: %{y:,.0f}'
                          '<br>Observed provinces: %{customdata[0]}/77<extra></extra>'))

    if (len(risk) == 77 and 'province_id' in risk.columns
            and risk['province_id'].nunique() == 77):
        values = pd.to_numeric(risk['predicted_cases'], errors='coerce')
        if values.notna().all() and values.ge(0).all():
            total = int(values.sum())
            fig.add_trace(go.Scatter(
                x=[forecast_start], y=[total], mode='markers',
                name='LightGBM Forecast (77 Provinces)',
                marker=dict(size=15, symbol='diamond', color='#4ad5a2',
                            line=dict(width=1, color='#defbf2')),
                hovertemplate='Forecast week %{x|%d %b %Y}<br>Predicted cases: %{y:,.0f}<extra></extra>'))
        else:
            st.warning('Forecast contains missing or negative provincial predictions.')
    else:
        st.warning('National forecast requires 77 unique provincial predictions.')

    # Plotly otherwise makes daily ticks from two timestamps seven days apart.
    # Using explicit weekly tick positions produces a sensible weekly chart.
    dates = ([pd.Timestamp(v) for v in national['week_start']]
             if not national.empty else [pd.Timestamp(v) for v in partial['week_start']])
    dates.append(forecast_start)
    dates = sorted(set(dates))
    if len(dates) > 12:
        dates = dates[-12:]
    fig.update_layout(
        xaxis_title='', yaxis_title='Dengue cases',
        legend=dict(orientation='h', y=-.28),
        margin=dict(l=10, r=15, t=20, b=75),
        hovermode='x unified',
    )
    fig.update_xaxes(tickmode='array', tickvals=dates,
                     ticktext=[d.strftime('%d %b') for d in dates],
                     tickangle=0, showgrid=False)
    st.plotly_chart(chart_theme(fig, 380), use_container_width=True)
    if len(national) < 2:
        st.info('A historical trend line requires at least two verified weekly national totals. '
                'Only the available official weeks are shown; earlier weeks must be backfilled '
                'from DDC before a longer 2026 trend can be drawn.')
    elif national['week_start'].diff().dt.days.ne(7).sum() > 1:
        st.caption('Gaps in the official weekly series are intentionally left unconnected.')
    if not partial.empty and national.empty:
        st.caption('Amber x-markers are observed provincial subsets, NOT national totals. '
                   'Unreported provinces have not been treated as zero.')

def page_forecast_map(risk):
    """Restore the previous wireframe layout: filters, KPIs, map + right details."""
    st.title('Dengue Risk Map')
    risk=risk.copy()
    risk['predicted_weekly_incidence_per_100k']=pd.to_numeric(
        risk.predicted_weekly_incidence_per_100k,errors='coerce')
    risk['predicted_cases']=pd.to_numeric(risk.predicted_cases,errors='coerce')
    start=str(risk.forecast_week_start.iloc[0])
    end=str(risk.forecast_week_end.iloc[0])
    st.markdown('<div class="wire-page-desc">Explore province-level forecast dengue incidence, risk patterns, and hotspots.</div>',unsafe_allow_html=True)

    # Previous order restored: filters above KPI cards.
    region_opts=['All Regions']+(sorted(risk.health_region.dropna().astype(str).unique().tolist(), key=lambda v:(0,int(float(v))) if v.replace('.','',1).isdigit() else (1,v))
                                if 'health_region' in risk else [])
    f1,f2,f3,f4=st.columns([1.15,.9,1.1,1.15],gap='small')
    with f1: st.selectbox('Forecast week',[start],disabled=True,key='risk_issue_week')
    with f2: st.selectbox('Horizon',['1 week'],disabled=True,key='risk_horizon')
    with f3: region=st.selectbox('Health Region',region_opts,key='risk_region')
    active=risk if region=='All Regions' else risk.loc[risk.health_region.astype(str).eq(region)]
    with f4:
        provinces=['All Provinces']+sorted(active.province_en.dropna().unique().tolist())
        if st.session_state.get('risk_map_province','All Provinces') not in provinces:
            st.session_state.risk_map_province='All Provinces'
        province=st.selectbox('Province',provinces,key='risk_map_province')
    filtered=active if province=='All Provinces' else active.loc[active.province_en.eq(province)]
    focus=None if province=='All Provinces' else province
    if filtered.empty:
        st.info('No province data match the selected filters.')
        return

    st.markdown('<div class="wire-subheading">Geographical Forecast · Province Risk Map</div>',
                unsafe_allow_html=True)
    left,right=st.columns([1.45,1.05],gap='medium',vertical_alignment='top')
    with left:
        with st.container(border=True):
            st.markdown('#### Forecast Risk Choropleth')
            st.caption('77-province predicted weekly incidence · pale blue = lower · dark blue = higher')
            refs=ref_data()
            polygons,error=_validated_map_polygons(refs)
            if error:
                st.error(error)
                st.caption('If necessary, run: `python dashboard/repair_thailand_map.py --replace`')
            else:
                fig,vmax=_polygon_plot(polygons,risk,filtered,focus)
                st.markdown("""<div class="wire-blue-legend"><span>Lower · 0</span>
                    <div class="wire-blue-gradient"></div><span>Higher</span></div>""",unsafe_allow_html=True)
                st.plotly_chart(fig,use_container_width=True,
                    config={'displayModeBar':True,'displaylogo':False,
                            'scrollZoom':True,'responsive':True,
                            'modeBarButtonsToRemove':['lasso2d','select2d']})
                st.caption(f'Incidence scale: 0–{vmax:.2f} per 100,000. Hover over a province or its border to see its cases, incidence rate and risk; use the toolbar to zoom and pan.')
    with right:
        # Restored: selected-province summary always stays above the hotspot list.
        with st.container(border=True):
            st.markdown('#### Selected Province Forecast')
            if focus is None:
                st.caption('Select a province to view the individual next-week forecast.')
                selected_stats = [
                    ('Provinces in view', f'{len(filtered)} / 77'),
                    ('Predicted dengue cases', f'{int(filtered.predicted_cases.sum()):,}'),
                    ('Predicted incidence /100k', _metric_strip(filtered)[1][1]),
                    ('High-risk provinces', str(int(filtered.risk_level.eq('High').sum()))),
                ]
            else:
                one = filtered.iloc[0]
                st.caption(f'{focus} · Health region {getattr(one, "health_region", "—")}')
                selected_stats = [
                    ('Provinces in view', '1 / 77'),
                    ('Predicted dengue cases', f'{int(one.predicted_cases):,}'),
                    ('Predicted incidence /100k', f'{float(one.predicted_weekly_incidence_per_100k):.2f}'),
                    ('Relative risk', str(one.risk_level)),
                ]
            for name, value in selected_stats:
                st.markdown(
                    '<div style="display:flex;justify-content:space-between;gap:10px;'
                    'padding:11px 0;border-bottom:1px solid #293851;color:#95a8c6">'
                    f'<span>{name}</span><b style="color:#e9f2ff">{value}</b></div>',
                    unsafe_allow_html=True,
                )
            if focus:
                st.markdown('##### Historical → predicted')
                _forecast_province_history(focus, risk)

        # Display Top 10 hotspots only in the All Provinces view.
        # For a selected province, keep its Historical → Predicted chart and
        # hide the hotspot panel to avoid a tall right column and blank map space.
        if focus is None:
            with st.container(border=True):
                st.markdown('#### Forecast Hotspots · Highest Predicted Incidence')
                top = (active.dropna(subset=['predicted_weekly_incidence_per_100k'])
                       .sort_values('predicted_weekly_incidence_per_100k', ascending=False)
                       .head(10).reset_index(drop=True))
                if top.empty:
                    st.info('No hotspots available for the selected region.')
                else:
                    for rank, rec in enumerate(top.itertuples(index=False), 1):
                        rate = float(rec.predicted_weekly_incidence_per_100k)
                        cases = int(rec.predicted_cases)
                        selected_style = ('background:rgba(34,211,238,.08);border-radius:6px;'
                                          if focus == rec.province_en else '')
                        st.markdown(
                            f'<div style="display:flex;justify-content:space-between;gap:8px;'
                            f'align-items:center;padding:12px 8px;border-bottom:1px solid #25354c;'
                            f'{selected_style}">'
                            f'<span style="font-size:13px;color:#b9c9df">#{rank} · {rec.province_en}</span>'
                            f'<strong style="font-size:13px;color:#edf4ff;white-space:nowrap">'
                            f'{rate:.2f}/100k · {cases:,} cases</strong></div>',
                            unsafe_allow_html=True,
                        )
                    if len(top) < 10:
                        st.caption(f'Only {len(top)} provinces available in this region.')

    # National observed-subset + forecast chart, replacing old ranking bar chart.
    with st.container(border=True):
        st.markdown('#### National Dengue Cases: Historical Trends & Current-Week Forecast')
        st.caption(
            "Explore historical dengue case trends across Thailand's 77 provinces "
            "and predicted cases for the current reporting week."
        )
        _render_national_forecast_trend(risk)
