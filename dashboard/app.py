"""Thailand Dengue Intelligence — six-page production-data wireframe implementation.
Run from FYP_Code: python -m streamlit run dashboard/app.py
Only loads existing outputs. It never retrains or regenerates predictions.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import os
import api_client
from github_data import resolve as github_resolve, snapshot as github_snapshot, mode as github_mode, repository as github_repository, refresh_revision as refresh_github_revision, begin_render as begin_github_render
from components.surveillance import page_overview, page_forecast_map
from components.ddc_reports import page_ddc_reports

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RISK = ROOT / 'data/processed/thailand_next_week_risk.csv'
FORECAST = ROOT / 'data/processed/thailand_next_week_forecast.csv'
CASES = ROOT / 'data/processed/thailand_cases_estimated.csv'
META = ROOT / 'artifacts_fyp/five_ml_model_training/selected_model_metadata.json'
MODEL = ROOT / 'artifacts_fyp/five_ml_model_training/selected_model.joblib'
WEATHER = ROOT / 'data/interim/thailand_weather_weekly.csv'
REF = ROOT / 'data/reference/thailand_provinces.csv'
BUNDLED_REF = HERE / 'assets/thailand_provinces.csv'
TEST = ROOT / 'artifacts_fyp/five_ml_model_training/test_2025_results.csv'
TEST_OLD = ROOT / 'artifacts_fyp/five_ml_model_training/independent_2025_results.csv'
CV = ROOT / 'artifacts_fyp/five_ml_model_training/selected_by_cv.csv'
PRED_2025 = ROOT / 'artifacts_fyp/five_ml_model_training/predictions_2025.csv'
RISK_METRICS = ROOT / 'data/reports/risk_evaluation_2025/risk_metrics_2025.json'
CONFUSION = ROOT / 'data/reports/risk_evaluation_2025/confusion_matrix_2025.csv'
HIST_RISK = ROOT / 'data/reports/risk_evaluation_2025/risk_predictions_2025.csv'
GEOJSON = HERE / 'assets/thailand_adm1.geojson'  # Optional 77 province polygons
COLORS = {'Low':'#2fc99a', 'Moderate':'#f2b84b', 'High':'#fc647b'}
STEPS = ['Dengue Risk Map','Latest Weekly DDC Reports','Province Analytics','Environmental Insights','Model Performance']

@st.cache_resource(show_spinner=False, max_entries=2)
def _trusted_lightgbm_model(model_path: str, modified_ns: int):
    """Load the local trusted LightGBM pipeline once per model-file revision."""
    import joblib
    return joblib.load(model_path)


st.set_page_config(page_title='Thailand Dengue Risk | Forecast Analytics',page_icon='🦟',layout='wide',initial_sidebar_state='expanded')
try:
    begin_github_render()
except Exception as exc:
    st.error(f"Cannot access configured GitHub data source: {exc}")
    st.info("Check THAILAND_GITHUB_REPO, branch, and GITHUB_TOKEN (for private repositories).")
    st.stop()
# Wireframe-only additions: a compact horizontal selected-province strip and map legend.
st.html("""<style>
.wire-subheading {font-size:15px;font-weight:650;color:#e9f2ff;margin:19px 0 6px;}
.wire-blue-legend {display:flex;align-items:center;gap:13px;color:#95a8c6;
  font-size:12px;margin:6px 0 6px;}
.wire-blue-gradient {flex:1;max-width:340px;min-width:90px;height:12px;border-radius:6px;
  background:linear-gradient(90deg,#d8edf5,#b2d8e9,#75b2d2,#397eaf,#15478b,#101b71);}
/* Transparent Plotly figure, matching the dark wireframe panel background. */
div[data-testid="stPlotlyChart"] {background:transparent;}
</style>""")

st.html(r'''<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--bg:#090f1e;--panel:#141e32;--panel2:#19263d;--border:#293851;--txt:#e9f2ff;--muted:#95a8c6;--cyan:#22d3ee;--purple:#9b84ff;--red:#fb7285;--green:#4ad5a2;--gold:#f1be69}
html,body,[data-testid="stAppViewContainer"],.stApp{font-family:Inter,Segoe UI,Arial,sans-serif;background:#090f1e!important;color:#e9f2ff!important}
header[data-testid="stHeader"]{background:transparent!important}
section[data-testid="stSidebar"]{background:#10182a!important;border-right:1px solid #293851!important;min-width:235px!important;max-width:235px!important}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding-top:18px!important}
section[data-testid="stSidebar"] [role="radiogroup"] label{border:1px solid transparent; padding:10px 10px!important;border-radius:9px;transition:background .12s ease;}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#1a2940}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#1e314c;border-color:#35547a;box-shadow:inset 3px 0 #22d3ee}
section[data-testid="stSidebar"] [role="radiogroup"] label p{font-size:.82rem;color:#c8d8eb}
section[data-testid="stSidebar"] div[data-testid="stRadio"] input{display:none}
.block-container{max-width:1700px!important;padding:16px 30px 45px!important}
[data-testid="stVerticalBlockBorderWrapper"]{background:#141e32!important;border:1px solid #293851!important;border-radius:13px!important}
[data-testid="stVerticalBlockBorderWrapper"] > div{padding:4px}
[data-testid="stMetric"]{background:#141e32!important;border:1px solid #293851!important;border-radius:13px!important;padding:18px!important;min-height:118px}
[data-testid="stMetricValue"]{font-size:1.6rem!important;font-weight:750;color:#e9f2ff}
[data-testid="stMetricLabel"] p{font-size:.78rem;color:#95a8c6}
[data-testid="stDataFrame"],[data-testid="stPlotlyChart"]{border-radius:10px;overflow:hidden}
.stSelectbox [data-baseweb="select"]>div,.stMultiSelect [data-baseweb="select"]>div{background:#141e32!important;border:1px solid #293851!important;border-radius:8px!important}
.stButton button[kind="secondary"]{background:#1a304a;border-color:#2c4a68;border-radius:8px;color:#cce4ee}
hr{border-color:#293851!important}
h1{font-size:30px!important;font-weight:750!important;letter-spacing:-.6px;color:#e9f2ff}
h2{font-size:23px!important;font-weight:750!important;letter-spacing:-.3px}
h3{font-size:23px!important;font-weight:750!important;color:#e9f2ff}
p,small{line-height:1.5}
.wire-header{padding:16px 22px;background:#10192a;border:1px solid #293851;border-radius:12px;display:flex;justify-content:space-between;align-items:center;gap:10px;margin:2px 0 22px}
.wire-header strong{display:block;font-size:19px;font-weight:750;letter-spacing:-.4px;color:#e9f2ff}
.wire-header small{font-size:12px;color:#95a8c6}
.wire-chip{border:1px solid #31445f;border-radius:7px;padding:7px 11px;font-size:11px;color:#bbd0e8;white-space:nowrap}
.wire-brand{display:flex;align-items:center;gap:8px;margin:6px 0 20px}.wire-brand b{white-space:nowrap;font-size:10.5px!important}.wire-brand small{white-space:nowrap;font-size:10px!important}.wire-brand .wire-logo{min-width:30px!important;width:30px!important;height:30px!important;font-size:18px!important}

.wire-logo{width:37px;height:37px;border-radius:11px;display:grid;place-items:center;background:linear-gradient(145deg,#1aa4cc,#8661db);font-size:22px;color:white}
.wire-brand b{font-size:13px;color:white;line-height:1.1}.wire-brand small{display:block;color:#95a8c6;font-size:11px}
.wire-navtitle{color:#7086a8;font-size:10px;letter-spacing:2px;margin:12px 0}
.wire-page-desc{margin:-4px 0 18px;color:#95a8c6;font-size:13px}
.wire-kpi{background:#141e32;border:1px solid #293851;border-radius:13px;padding:18px;min-height:120px}
.wire-kpi-label{color:#96a9c8;font-size:12px}.wire-kpi-value{font-size:26px;color:#e9f2ff;font-weight:750;letter-spacing:-.5px;margin:7px 0 3px}
.wire-kpi-foot{font-size:11px;color:#95a8c6}
.dashboard-eyebrow{font-size:11px;color:#22d3ee;letter-spacing:2px;font-weight:700}.dashboard-sub{color:#95a8c6;font-size:12px;margin-bottom:19px}.surv-eyebrow{font-size:11px;color:#22d3ee;letter-spacing:2px;font-weight:700}
.surv-kpi{background:#141e32;border:1px solid #293851;border-radius:13px;min-height:120px;padding:18px}
.surv-kpi-label{color:#96a9c8;font-size:12px}.surv-kpi-value{font-size:26px;color:#e9f2ff;font-weight:750;line-height:1.15;letter-spacing:-.5px;margin:7px 0 3px}
.surv-kpi-foot{font-size:11px;color:#95a8c6;margin-top:4px}
.surv-group-label{color:#a5bad4;font-size:11px;font-weight:700;letter-spacing:1.5px;margin:20px 0 10px}
.risk-pill{display:inline-block;border:1px solid;border-radius:50px;padding:5px 10px;font-size:12px;font-weight:700}
.note{font-size:12px;background:#1a2940;border-left:3px solid #22d3ee;border-radius:7px;padding:12px;color:#b9cde7}
[data-testid="stAlert"]{border-radius:10px}
@media(max-width:900px){.block-container{padding:12px 16px 32px!important}.wire-header strong{font-size:15px}.wire-chip{display:none}}

/* Wireframe-faithful sizing; sidebar is 235px and cards preserve original values. */
[data-testid="stAppViewContainer"] > .main{background:#090f1e!important}
section[data-testid="stSidebar"]{width:235px!important;min-width:235px!important;max-width:235px!important}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding:8px 14px 24px!important}
.wire-sidebar-foot{border-top:1px solid #293851;padding-top:16px;margin-top:30px;color:#95a8c6;font-size:11px}
.wire-header{margin:-16px -30px 24px!important;border-radius:0!important;padding:22px 30px!important;border-left:0!important;border-right:0!important}
.block-container{padding:16px 30px 45px!important;max-width:1700px!important}
.stPlotlyChart{border:0!important}
[data-testid="stVerticalBlockBorderWrapper"]{background:#141e32!important}
@media(max-width:1100px){
  .block-container{padding:16px!important}
  .wire-header{margin:-16px -16px 22px!important;padding:17px 16px!important}
}

/* Clean six-page system: consistent major headings, no repetitive descriptions. */
[data-testid="stHeading"] h1{font-size:30px!important;font-weight:750!important}
[data-testid="stHeading"] h2,[data-testid="stHeading"] h3,
[data-testid="stHeading"] h4,[data-testid="stHeading"] h5{
  font-size:23px!important;font-weight:750!important;letter-spacing:-.35px!important;
  color:#e9f2ff!important;margin-top:7px!important;margin-bottom:12px!important;
}
.surv-kpi-foot,.wire-kpi-foot,.wire-header small{display:none!important}
.wire-page-desc,.dashboard-sub{display:block!important;color:#95a8c6!important;font-size:13px!important;line-height:1.6!important;margin:2px 0 15px!important}
[data-testid="stCaptionContainer"]{display:block!important;color:#95a8c6!important;font-size:12px!important;line-height:1.55!important}
[data-testid="stCaptionContainer"] p{color:#9caec8!important;font-size:12px!important;line-height:1.55!important;margin-top:0!important}
.current-week-card{display:flex;align-items:center;justify-content:space-between;gap:14px;
 background:#141e32;border:1px solid #293851;border-radius:13px;padding:18px 22px;
 margin:8px 0 23px;flex-wrap:wrap}
.current-week-label{font-size:11px;letter-spacing:1.4px;font-weight:700;color:#22d3ee}
.current-week-number{font-size:22px;font-weight:750;color:#e9f2ff}
.current-week-dates{font-size:15px;color:#c1d1e8}
.national-ddc-card{background:#141e32;border:1px solid #293851;border-radius:13px;
 padding:22px;min-height:170px;margin-bottom:14px}
.national-ddc-label{color:#95a8c6;font-size:14px}
.national-ddc-value{font-size:42px;line-height:1.25;color:#e9f2ff;font-weight:750;margin:13px 0}
.national-ddc-type{font-size:12px;color:#a8bfd8}
@media(max-width:750px){.current-week-card{display:block}.current-week-number{margin:7px 0}}
</style>''')

# Sidebar toggle uses Streamlit native controls, not custom buttons.
st.html("""<style>
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 5px !important;
}
.wire-brand {margin: 0 30px 10px 0 !important; min-height: 40px; align-items:center !important;}
/* Move the native close button into the logo row area. */
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {
    position: absolute !important; right: 10px !important; top: 8px !important;
    z-index: 1000 !important;
}
/* Built-in reopen button must not be hidden or obstructed. */
[data-testid="stSidebarCollapsedControl"] {
    position: fixed !important; top: 8px !important; left: 8px !important;
    z-index: 10000 !important;
    background: #10182a !important; border: 1px solid #35547a !important;
    border-radius: 8px !important;
}
[data-testid="stSidebarCollapsedControl"] button {color:#22d3ee !important;}
</style>""")

# Align the SINGLE Streamlit-native sidebar toggle beside the project brand.
# Sidebar content is shifted upward; the toggle remains accessible after collapse.
st.html("""<style>
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding-top: 0 !important;
    margin-top: -34px !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 0 !important;
}
/* No artificial top offsets: the navbar participates in normal document flow. */
[data-testid="stAppViewContainer"] .block-container {
    padding-top: 0 !important;
}
section[data-testid="stSidebar"] .wire-brand {
    margin: 0 30px 14px 0 !important;
    min-height: 37px;
}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {
    position: absolute !important;
    top: 34px !important;
    right: 9px !important;
    z-index: 2001 !important;
}
[data-testid="stSidebarCollapsedControl"] {
    position: fixed !important;
    top: 12px !important;
    left: 10px !important;
    z-index: 2001 !important;
}
/* Remove room above the first sidebar element but keep Streamlit's native toggle. */
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] .stVerticalBlock {
    gap: .45rem !important;
}
@media (max-width: 800px) {
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        margin-top: -10px !important;
    }
}
</style>""")

@st.cache_data(show_spinner=False)
def read_csv_at(path_string,mtime):
    return pd.read_csv(path_string,encoding='utf-8-sig',low_memory=False)

@st.cache_data(show_spinner=False)
def read_json_at(path_string,mtime):
    return json.loads(Path(path_string).read_text(encoding='utf-8'))


def _dashboard_api_all():
    return os.getenv("THAILAND_USE_FASTAPI_ALL", "0") == "1"


def _api_snapshot_sha():
    # Streamlit pinned this SHA for the current render in begin_github_render().
    if github_mode() == "github":
        return github_snapshot()[0]
    return "local"


def _dashboard_data_note(message):
    # Repeated load_csv calls must not produce duplicate page warnings.
    key = "_fyp_warned_source_" + message
    if not st.session_state.get(key):
        st.session_state[key] = True
        st.warning(message)


def load_csv(path):
    """
    Load dashboard data using the existing local/GitHub resolver.

    Optional FastAPI integration is initially limited to the
    dengue risk dataset. A stale API forecast will not replace
    a newer validated dashboard forecast.
    """

    path = Path(path)

    # Full integration: API is primary, source-commit-pinned. Existing charts
    # receive identical CSV column layouts, so their implementation is unchanged.
    if _dashboard_api_all():
        key = api_client.artifact_key(path, ROOT)
        if key is not None and key not in {"manifest", "model_metadata", "risk_metrics"}:
            try:
                return api_client.artifact_csv(key, revision=_api_snapshot_sha())
            except Exception as exc:
                _dashboard_data_note(
                    f"FastAPI dataset '{key}' unavailable: {exc}. "
                    "Using the existing commit-pinned GitHub source."
                )

    # Preserve the existing data-loading behaviour by default.
    resolved = github_resolve(
        path,
        ROOT,
        required=(path in (RISK, CASES, WEATHER, REF, FORECAST))
    )

    existing = None
    if resolved.is_file():
        existing = read_csv_at(
            str(resolved),
            resolved.stat().st_mtime_ns
        ).copy()

    use_api = (
        os.getenv("THAILAND_USE_FASTAPI_RISK", "0") == "1"
        and path == RISK
    )

    if not use_api:
        return existing

    try:
        _, api_risk = api_client.risk_map()

        required = {
            "province_id",
            "province_en",
            "forecast_week_start",
            "forecast_week_end",
            "predicted_cases",
            "predicted_weekly_incidence_per_100k",
            "risk_level",
        }

        missing = required - set(api_risk.columns)

        if missing:
            raise api_client.BackendError(
                f"Risk API missing columns: {sorted(missing)}"
            )

        if (
            len(api_risk) != 77
            or api_risk["province_id"].nunique() != 77
            or api_risk["forecast_week_start"].nunique() != 1
            or api_risk["forecast_week_end"].nunique() != 1
        ):
            raise api_client.BackendError(
                "Risk API must contain 77 unique provinces "
                "and exactly one forecast week."
            )

        numeric_columns = [
            "predicted_cases",
            "predicted_weekly_incidence_per_100k",
        ]

        for column in numeric_columns:
            values = pd.to_numeric(
                api_risk[column], errors="coerce"
            )
            if (
                values.isna().any()
                or not np.isfinite(values.to_numpy()).all()
                or (values < 0).any()
            ):
                raise api_client.BackendError(
                    f"Invalid API values in {column}"
                )

        if not api_risk["risk_level"].isin(
            ["Low", "Moderate", "High"]
        ).all():
            raise api_client.BackendError(
                "Invalid API risk categories"
            )

        api_date = pd.to_datetime(
            api_risk["forecast_week_start"].iloc[0],
            errors="raise"
        )

        api_end = pd.to_datetime(
            api_risk["forecast_week_end"].iloc[0],
            errors="raise"
        )

        if pd.isna(api_date) or pd.isna(api_end) or api_end < api_date:
            raise api_client.BackendError(
                "Invalid API forecast dates"
            )

        # Don't overwrite a newer existing published forecast.
        if existing is not None:
            if "forecast_week_start" in existing.columns:
                existing_dates = pd.to_datetime(
                    existing["forecast_week_start"],
                    errors="coerce"
                ).dropna()

                if not existing_dates.empty:
                    existing_date = existing_dates.max()

                    if existing_date > api_date:
                        st.warning(
                            "FastAPI has an older forecast than "
                            "the existing dashboard source. "
                            "Keeping the newer dashboard data."
                        )
                        return existing

        st.session_state["risk_data_source"] = "FastAPI"
        return api_risk.copy()

    except Exception as exc:
        if existing is not None:
            st.warning(
                f"FastAPI risk data unavailable: {exc}. "
                "Using the existing dashboard data."
            )
            st.session_state["risk_data_source"] = "Existing"
            return existing

        st.error(
            f"No usable dengue risk data available: {exc}"
        )
        return None


def load_json(path):
    if _dashboard_api_all():
        key = api_client.artifact_key(path, ROOT)
        if key in {"manifest", "model_metadata", "risk_metrics"}:
            try:
                return api_client.artifact_json(key, revision=_api_snapshot_sha())
            except Exception as exc:
                _dashboard_data_note(
                    f"FastAPI metadata '{key}' unavailable: {exc}. "
                    "Using the existing GitHub source."
                )
    path = github_resolve(path, ROOT, required=(path.name == 'weekly_pipeline_manifest.json'))
    if not path.is_file(): return None
    return read_json_at(str(path),path.stat().st_mtime_ns)

def set_chart(fig,height=360):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#dce9ff'),height=height,margin=dict(l=15,r=10,t=32,b=10),
        legend=dict(orientation='h',yanchor='bottom',y=1.03,xanchor='left',x=0))
    fig.update_xaxes(gridcolor='#25354c',zerolinecolor='#25354c')
    fig.update_yaxes(gridcolor='#25354c',zerolinecolor='#25354c')
    return fig

SECTION_DESCRIPTIONS = {
    'Weekly Cases: History & Current-Week Forecast':
        'Compare earlier reported or estimated dengue cases with the forecast for the selected province. Adjust the historical-weeks slider to explore past trends.',
    'Risk boundaries for selected province':
        'See the province-specific P50 and P75 incidence thresholds used to assign Low, Moderate, and High relative risk.',
    # 'Province incidence trend':
    #     'Track how weekly dengue incidence per 100,000 residents has changed in the selected province. Historical estimates are included where reports are incomplete.',
    'Compare provinces':
        'Select up to five provinces to compare historical dengue incidence on a common per-100,000 population scale.',
    'Weather and recent dengue cases':
        'Compare recent rainfall with reported and estimated dengue cases. Similar timing does not establish a causal relationship.',
    'Environmental time-lag analysis':
        'Explore associations between earlier temperature, rainfall and humidity conditions and later dengue cases. Choose a variable and lag to inspect the scatter plot.',
    'Model feature importance':
        'Explore which dengue history and environmental predictors the selected LightGBM model relies on most. Importance does not imply causation.',
    'Forecasting performance':
        'Review expanding-window cross-validation results and the independent 2025 test metrics. Lower MAE and RMSE indicate smaller case-count errors.',
    'Actual vs predicted · 2025':
        'Compare LightGBM predictions against the 2025 holdout observations to see how closely the model follows historical dengue activity.',
    'Prediction error diagnostics':
        'Inspect prediction residuals and provinces with larger errors to identify where the forecasting model is less reliable.',
    'How predicted cases become relative risk':
        'Learn how predicted case counts are converted to incidence per 100,000 and classified using province-specific historical P50/P75 thresholds.',
}

def section(title, helptext=''):
    st.subheader(title)
    description = SECTION_DESCRIPTIONS.get(title) or helptext
    if description:
        st.caption(description)

def missing_file(path,label):
    st.info(f'{label} is not available yet. Expected: `{path.relative_to(ROOT)}`')

def normalize(s):
    return ''.join(ch for ch in str(s).casefold() if ch.isalnum())

def base_data():
    risk = load_csv(RISK)
    if risk is None:
        st.error('Dashboard needs the completed Phase 6 risk CSV. Run `python scripts/classify_dengue_risk.py` first.')
        missing_file(RISK,'Risk forecast')
        st.stop()
    need={'province_id','province_en','forecast_week_start','forecast_week_end','predicted_cases','risk_level','predicted_weekly_incidence_per_100k'}
    if need-set(risk.columns):
        st.error(f'Missing risk columns: {sorted(need-set(risk.columns))}. Please regenerate Phase 6 output.')
        st.stop()
    if risk['province_id'].duplicated().any() or risk['forecast_week_start'].nunique()!=1:
        st.error('Risk file must have one row per province for a single forecast week.');st.stop()
    risk['predicted_cases'] = pd.to_numeric(risk['predicted_cases'],errors='coerce')
    risk['predicted_weekly_incidence_per_100k'] = pd.to_numeric(risk['predicted_weekly_incidence_per_100k'],errors='coerce')
    if risk[['predicted_cases','predicted_weekly_incidence_per_100k']].isna().any().any():
        st.error('Risk file has missing predicted cases/incidence.');st.stop()
    if not risk['risk_level'].isin(list(COLORS)).all():
        st.error('Risk file has invalid risk categories.');st.stop()
    loc=load_csv(REF)
    if loc is None: loc=load_csv(BUNDLED_REF)
    if loc is not None:
        loc.columns=[c.strip() for c in loc.columns]
        geo_cols=[c for c in ['province_id','latitude','longitude'] if c in loc.columns]
        if len(geo_cols)==3:
            risk=risk.merge(loc[geo_cols].drop_duplicates('province_id'),on='province_id',how='left',validate='one_to_one',suffixes=('','_reference'))
            for col in ['latitude','longitude']:
                if col+'_reference' in risk.columns:
                    risk[col]=pd.to_numeric(risk[col+'_reference'],errors='coerce').combine_first(pd.to_numeric(risk[col],errors='coerce') if col in risk else pd.Series(np.nan,index=risk.index))
                    risk=risk.drop(columns=[col+'_reference'])
    return risk.sort_values('province_en').reset_index(drop=True)

risk = None
try:
    risk_file = load_csv(RISK)
except Exception as exc:
    st.error(f'Cannot load latest GitHub forecast: {exc}')
    st.info('For a private GitHub repository, add GITHUB_TOKEN to Streamlit secrets. For offline testing, set THAILAND_DATA_MODE=local.')
    st.stop()
if risk_file is not None and {'forecast_week_start','forecast_week_end'}.issubset(risk_file.columns) and len(risk_file):
    week_start = pd.to_datetime(risk_file['forecast_week_start'].iloc[0]).strftime('%d %b %Y')
    week_end = pd.to_datetime(risk_file['forecast_week_end'].iloc[0]).strftime('%d %b %Y')
else:
    week_start, week_end = 'Not available', 'Not available'

# Use Streamlit's built-in sidebar toggle. Unlike a custom fixed-position button,
# it remains clickable after the sidebar is collapsed and uses native session state.


if st.session_state.get('navigation_override'):
    st.session_state['page_nav'] = st.session_state.pop('navigation_override')

# === CLEAN_SITE_NAVBAR_START ===
# Full-viewport site navbar inspired by Outbreak.MY, not a floating card.
# Keep existing Streamlit pages and session-state navigation behavior.
st.html(r"""<style>
/* Remove Streamlit's empty top gutter and native app toolbar. */
[data-testid="stHeader"], header[data-testid="stHeader"] {
    height: 0 !important;
    min-height: 0 !important;
    visibility: hidden !important;
    pointer-events: none !important;
}
[data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
[data-testid="stAppViewBlockContainer"], .stMainBlockContainer, .block-container {
    padding-top: 0 !important;
}
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}
.wire-header { display:none !important; }

/* Keep first page title near the navbar without clipping it. */
[data-testid="stAppViewContainer"] .block-container > [data-testid="stVerticalBlock"] {
    gap: 0.85rem !important;
}
/* FULL WIDTH + TALL HEADER: change 100px below to control header height.
   Does not modify the page-content top spacing or tab box dimensions. */
.st-key-top_dashboard_nav {
    box-sizing: border-box !important;
    width: 100vw !important;
    max-width: 100vw !important;
    position: relative !important;
    top: 0 !important;
    left: 50% !important;
    transform: translateX(-50%) !important;
    margin: 0 !important;
    padding: 0 clamp(18px, 3vw, 54px) !important;
    min-height: 100px !important;
    border: 0 !important;
    border-bottom: 1px solid #263c5c !important;
    border-radius: 0 !important;
    background: #0e2342 !important;
    box-shadow: 0 3px 12px rgba(0,0,0,.13) !important;
    z-index: 20 !important;
}
/* Streamlit can put default rounded borders/backgrounds on nested containers. */
.st-key-top_dashboard_nav [data-testid="stVerticalBlockBorderWrapper"],
.st-key-top_dashboard_nav [data-testid="stVerticalBlock"],
.st-key-top_dashboard_nav [data-testid="stLayoutWrapper"] {
    background: transparent !important;
    border: 0 !important;
    border-radius: 0 !important;
    box-shadow: none !important;
}
.st-key-top_dashboard_nav [data-testid="stHorizontalBlock"] {
    min-height: 100px !important;
    display: flex !important;
    align-items: center !important;
    gap: 20px !important;
}
.st-key-top_dashboard_nav [data-testid="stColumn"] { min-width: 0 !important; }
.st-key-top_dashboard_nav [data-testid="stMarkdownContainer"] p {
    margin: 0 !important;
}
.st-key-top_dashboard_nav .dengue-navbar-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    min-height: 100px;
    white-space: nowrap;
}
.st-key-top_dashboard_nav .dengue-navbar-logo {
    width: 44px;
    height: 44px;
    display: grid;
    place-items: center;
    flex: 0 0 44px;
    border-radius: 6px;
    color: #ffffff;
    background: #0c987f;
    font-size: 25px;
    font-weight: 800;
    line-height: 1;
}
.st-key-top_dashboard_nav .dengue-navbar-title {
    font-family: Inter, Segoe UI, Arial, sans-serif;
    font-size: 24px !important;
    color: #f5f8ff !important;
    font-weight: 800 !important;
    letter-spacing: -.55px;
    line-height: 1.2;
}
.st-key-top_dashboard_nav .dengue-navbar-sub {
    font-size: 12.5px;
    color: #a3bbd8;
    margin-top: 4px;
}
/* Real tabs: no radio circles, no long segmented-control enclosing box. */
.st-key-top_dashboard_nav [data-testid="stSegmentedControl"] [role="group"] {
    display: flex !important;
    flex-wrap: wrap !important;
    justify-content: flex-end !important;
    align-items: center !important;
    gap: 10px !important;
    border: 0 !important;
    padding: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}
.st-key-top_dashboard_nav [data-testid="stSegmentedControl"] button {
    box-sizing: border-box !important;
    appearance: none !important;
    background: #1b304f !important;
    border: 1px solid #2c4467 !important;
    border-radius: 8px !important;
    box-shadow: none !important;
    min-height: 46px !important;
    padding: 11px 15px !important;
    color: #bfcee6 !important;
    font-family: Inter, Segoe UI, Arial, sans-serif !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    transition: background-color .15s ease, color .15s ease !important;
}
.st-key-top_dashboard_nav [data-testid="stSegmentedControl"] button:hover {
    background: #1d365b !important;
    color: #ffffff !important;
}
/* Dark filled tab like Outbreak.MY, rather than bright neon outlines. */
.st-key-top_dashboard_nav [data-testid="stSegmentedControl"] button[aria-checked="true"],
.st-key-top_dashboard_nav [data-testid="stSegmentedControl"] button[aria-pressed="true"],
.st-key-top_dashboard_nav [data-testid="stSegmentedControl"] button[data-state="on"],
.st-key-top_dashboard_nav [data-testid="stSegmentedControl"] [data-state="on"] {
    background: #2b4264 !important;
    color: #ffffff !important;
    border: 1px solid #355174 !important;
    border-radius: 6px !important;
    box-shadow: none !important;
}
/* Compact header-to-page gap: offset the redundant Streamlit wrapper space
   without pulling the page title underneath the 76px navigation bar.
   Smaller negative offset = page content moves down. */
:root { --navbar-empty-space-fix: 0px; }
.st-key-top_dashboard_nav {
    margin-bottom: calc(-1 * var(--navbar-empty-space-fix)) !important;
}
.st-key-top_dashboard_nav + [data-testid="stElementContainer"] {
    margin-top: 0 !important;
}
@media (max-width: 1080px) {
    :root { --navbar-empty-space-fix: 60px; }
}
/* Better keyboard navigation. */
.st-key-top_dashboard_nav [data-testid="stSegmentedControl"] button:focus-visible {
    outline: 2px solid #57dbe6 !important;
    outline-offset: 2px !important;
}
@media (max-width: 1360px) {
    .st-key-top_dashboard_nav {padding: 0 22px !important;}
    .st-key-top_dashboard_nav [data-testid="stHorizontalBlock"] {gap: 12px !important;}
    .st-key-top_dashboard_nav .dengue-navbar-title {font-size: 22px !important;}
    .st-key-top_dashboard_nav [data-testid="stSegmentedControl"] button {
        font-size: 14px !important; padding: 10px 11px !important;
    }
}
@media (max-width: 1080px) {
    .st-key-top_dashboard_nav {padding: 10px 18px !important;}
    .st-key-top_dashboard_nav [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important; gap: 4px !important;
    }
    .st-key-top_dashboard_nav [data-testid="stColumn"] {
        flex: 1 1 100% !important; width: 100% !important;
    }
    .st-key-top_dashboard_nav .dengue-navbar-brand {min-height: 44px !important;}
    .st-key-top_dashboard_nav [data-testid="stSegmentedControl"] [role="group"] {
        justify-content: flex-start !important;
    }
}
@media (max-width: 680px) {
    .st-key-top_dashboard_nav {padding: 9px 12px !important;}
    .st-key-top_dashboard_nav .dengue-navbar-title {font-size: 18px !important;}
    .st-key-top_dashboard_nav .dengue-navbar-sub {font-size: 10px !important;}
    .st-key-top_dashboard_nav [data-testid="stSegmentedControl"] button {
        font-size: 12px !important; padding: 8px 9px !important; min-height: 38px !important;
    }
}
/* Five independent page tabs. Streamlit button wrappers, not segmented-control internals. */
.st-key-top_dashboard_nav .st-key-navbar_tabs {
    width: 100% !important;
    min-width: 0 !important;
}
.st-key-top_dashboard_nav .st-key-navbar_tabs [data-testid="stHorizontalBlock"] {
    display: flex !important;
    flex-wrap: nowrap !important;
    gap: 12px !important;
    width: 100% !important;
    min-height: 48px !important;
    align-items: center !important;
}
.st-key-top_dashboard_nav .st-key-navbar_tabs [data-testid="stColumn"] {
    flex: 1 1 0 !important;
    width: 0 !important;
    min-width: 0 !important;
}
.st-key-top_dashboard_nav .st-key-navbar_tabs [class*="st-key-navtab_"] {
    width: 100% !important;
}
.st-key-top_dashboard_nav .st-key-navbar_tabs [class*="st-key-navtab_"] button {
    width: 100% !important;
    min-width: 0 !important;
    min-height: 48px !important;
    padding: 8px 7px !important;
    border: 1px solid #355174 !important;
    border-radius: 8px !important;
    background: #1b304f !important;
    color: #e0eafa !important;
    box-shadow: none !important;
    font-size: 13px !important;
    font-weight: 650 !important;
    line-height: 1.15 !important;
    transition: background-color .16s ease, border-color .16s ease !important;
}
.st-key-top_dashboard_nav .st-key-navbar_tabs [class*="st-key-navtab_"] button p {
    font-size: inherit !important;
    line-height: 1.15 !important;
    text-align: center !important;
    white-space: normal !important;
    overflow-wrap: normal !important;
}
.st-key-top_dashboard_nav .st-key-navbar_tabs [class*="st-key-navtab_"] button:hover {
    background: #2d4667 !important;
    border-color: #4e83aa !important;
}
.st-key-top_dashboard_nav .st-key-navbar_tabs [class*="st-key-navtab_"] button[kind="primary"],
.st-key-top_dashboard_nav .st-key-navbar_tabs [class*="st-key-navtab_"] button[data-testid="stBaseButton-primary"] {
    background: #214c66 !important;
    border-color: #22d3ee !important;
    color: #72edfb !important;
    font-weight: 750 !important;
}
@media (max-width: 1350px) {
    .st-key-top_dashboard_nav .st-key-navbar_tabs [data-testid="stHorizontalBlock"] { gap: 8px !important; }
    .st-key-top_dashboard_nav .st-key-navbar_tabs [class*="st-key-navtab_"] button { font-size: 11.7px !important; padding: 7px 4px !important; }
}
@media (max-width: 1080px) {
    .st-key-top_dashboard_nav .st-key-navbar_tabs { overflow-x: auto !important; }
    .st-key-top_dashboard_nav .st-key-navbar_tabs [data-testid="stHorizontalBlock"] { min-width: 680px !important; }
}


</style>""")

if st.session_state.get('navigation_override'):
    st.session_state['page_nav'] = st.session_state.pop('navigation_override')
if st.session_state.get('page_nav') not in STEPS:
    st.session_state['page_nav'] = STEPS[0]

with st.container(key='top_dashboard_nav'):
    brand_col, navigation_col = st.columns([1.62, 5.35], vertical_alignment='center', gap='small')
    with brand_col:
        st.markdown('''<div class="dengue-navbar-brand">
          <div class="dengue-navbar-logo">⌁</div>
          <div><div class="dengue-navbar-title">Dengue Intelligence</div>
          <div class="dengue-navbar-sub">Thailand · 77 Provinces</div></div>
        </div>''', unsafe_allow_html=True)
    with navigation_col:
        # Five independent, equally sized buttons (reliable Streamlit layout).
        # Avoid st.segmented_control: its internal CSS kept joining the tabs.
        def select_nav_tab(destination):
            st.session_state['page_nav'] = destination

        with st.container(key='navbar_tabs'):
            tab_columns = st.columns(5, gap='small')
            for tab_index, (tab_col, tab_label) in enumerate(zip(tab_columns, STEPS)):
                with tab_col:
                    st.button(
                        tab_label,
                        key=f'navtab_{tab_index}',
                        type='primary' if st.session_state['page_nav'] == tab_label else 'secondary',
                        on_click=select_nav_tab,
                        args=(tab_label,),
                        use_container_width=True,
                    )

page=st.session_state.get('page_nav', STEPS[0])
# === CLEAN_SITE_NAVBAR_END ===


# Snapshot and freshness bar: read the same commit-pinned dataset as the charts.
from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo
try:
    manifest = load_json(ROOT / 'data/processed/weekly_pipeline_manifest.json')
    if risk_file is not None and not risk_file.empty:
        risk_dates = pd.to_datetime(risk_file['forecast_week_start'], errors='coerce').dropna().unique()
        input_dates = pd.to_datetime(risk_file['input_week_end'], errors='coerce').dropna().unique() if 'input_week_end' in risk_file else []
        if len(risk_dates) != 1:
            st.error('Forecast dataset has mixed forecast dates. The published output is invalid.')
            st.stop()
        start_dt = pd.Timestamp(risk_dates[0]).date()
        end_dt = pd.Timestamp(pd.to_datetime(risk_file['forecast_week_end'].iloc[0])).date()
        input_dt = pd.Timestamp(input_dates[0]).date() if len(input_dates) == 1 else None
        manifest_ok = (manifest is not None and manifest.get('status') == 'validated' and
                       manifest.get('forecast_week_start') == start_dt.isoformat() and
                       (input_dt is None or manifest.get('input_week_end') == input_dt.isoformat()) and
                       int(manifest.get('province_count', -1)) == 77)
        if github_mode() != 'local' and not manifest_ok:
            st.error('Published risk CSV does not match a validated weekly pipeline manifest. Forecast pages are disabled for safety.')
            st.stop()
        today = datetime.now(ZoneInfo('Asia/Bangkok')).date()
        stale = today > end_dt
        future = today < start_dt
        source = 'GitHub live snapshot' if github_mode() != 'local' else 'Local files'
        revision, revision_time = github_snapshot()
        # GitHub source and commit details intentionally hidden from the page.
        # Keep manifest/date checks and all other forecast notices active.
        if stale:
            st.warning(f'Forecast expired after {end_dt:%d %b %Y}. Showing the last validated historical forecast, not a current prediction.')
        elif future:
            st.info(f'This forecast covers a future reporting week beginning {start_dt:%d %b %Y}.')
        if risk_file.province_id.nunique() != 77:
            st.error('Latest forecast has fewer than 77 provinces.'); st.stop()
    elif github_mode() != 'local':
        st.warning('No published risk forecast found in the configured GitHub repository.')
except Exception as exc:
    st.error(f'Cannot verify the published forecast snapshot: {exc}')
    st.stop()


if page not in ('Thailand Overview','Dengue Risk Map','Latest Weekly DDC Reports'):
    st.title(page)
    PAGE_DESCRIPTIONS = {
        'Province Analytics': 'Select a province to explore its historical dengue cases, current forecast, incidence trend and relative risk. Compare provinces below.',
        'Environmental Insights': 'Explore weekly weather conditions and investigate delayed relationships between temperature, rainfall, humidity and dengue cases for your selected province.',
        'Model Performance': 'Review the selected LightGBM model’s historical validation and 2025 test results, error patterns, and research-defined risk classification.',
    }
    if page in PAGE_DESCRIPTIONS:
        st.caption(PAGE_DESCRIPTIONS[page])

# ---------- 1 Overview: observed national surveillance ----------
if page=='Dengue Risk Map':
    if risk_file is None:
        missing_file(RISK,'Latest risk forecast')
        st.info('Run Phase 6 to produce this page. Other surveillance pages remain available.')
    else:
        risk=base_data()
        page_forecast_map(risk)

elif page=='Latest Weekly DDC Reports':
    page_ddc_reports()

# ---------- 3 Province Analytics ----------
elif page=='Province Analytics':
    if risk_file is None:
        missing_file(RISK,'Forecast output for province analytics')
        st.stop()
    risk=base_data()
    options=sorted(risk.province_en.tolist())
    requested=st.session_state.pop('detail_preselect',None)
    index=options.index(requested) if requested in options else 0
    province=st.selectbox('Select province',options,index=index)
    pr=risk.loc[risk.province_en==province].iloc[0]
    a,b,c=st.columns(3)
    a.metric('Current-week predicted cases',str(int(pr.predicted_cases)))
    b.metric('Predicted incidence /100k',f"{pr.predicted_weekly_incidence_per_100k:.2f}")
    c.metric('Risk category',str(pr.risk_level))
    history=load_csv(CASES)
    if history is not None:
        if 'province_en' not in history:st.info('History CSV lacks `province_en`; cannot show province series.')
        else:
            hd=history.loc[history.province_en.map(normalize)==normalize(province)].copy()
            if not hd.empty:
                hd['week_start']=pd.to_datetime(hd['week_start'],errors='coerce')
                hd=hd.sort_values('week_start')
                if 'cases_for_forecasting' in hd: hd['cases_plot']=pd.to_numeric(hd.cases_for_forecasting,errors='coerce')
                elif 'dengue_cases' in hd: hd['cases_plot']=pd.to_numeric(hd.dengue_cases,errors='coerce')
                else: hd['cases_plot']=np.nan
                # Display the latest 26 historical reporting weeks
                view = hd.tail(26)
                fig=go.Figure()
                if 'case_origin' in view:
                    for origin,part in view.groupby('case_origin'):
                        fig.add_trace(go.Scatter(x=part.week_start,y=part.cases_plot,mode='markers',name=f'{origin.title()} cases',marker=dict(size=8,color='#61e3cf' if origin=='observed' else '#f1b956')))
                fig.add_trace(go.Scatter(x=view.week_start,y=view.cases_plot,mode='lines',name='Historical series',line=dict(color='#a0c8ff',width=2)))
                fig.add_trace(go.Scatter(x=[pd.to_datetime(pr.forecast_week_start)],y=[pr.predicted_cases],mode='markers',name='Current-week forecast',marker=dict(size=15,symbol='diamond',color='#ff7187')))
                section('Weekly Cases: History & Current-Week Forecast')
                st.plotly_chart(set_chart(fig,380),use_container_width=True)
                latest=hd.tail(12)
                if 'case_origin' in latest:
                    n_est=int((latest.case_origin.astype(str)!='observed').sum())
                    st.caption(f'Last 12 historical periods contain {n_est} estimated or non-observed case records; lines connect observed and estimated records for visibility only.')
            else:st.info('No 2026 case history found for this province.')
    else:missing_file(CASES,'2026 case history')
    section('Risk boundaries for selected province')
    low = pd.to_numeric(pr.get('low_cutoff_per_100k', np.nan), errors='coerce')
    high = pd.to_numeric(pr.get('high_cutoff_per_100k', np.nan), errors='coerce')
    forecast_incidence = pd.to_numeric(pr.get('predicted_weekly_incidence_per_100k', np.nan), errors='coerce')
    if pd.notna(low) and pd.notna(high) and 0 <= low <= high:
        # P50 and P75 remain the stored province-specific thresholds; this is display-only.
        bands = st.columns(3, gap='small')
        for col, label, condition, bg, fg in zip(
            bands,
            ('Low', 'Moderate', 'High'),
            (f'≤ {low:.3f} /100k', f'> {low:.3f} to {high:.3f} /100k', f'> {high:.3f} /100k'),
            ('#143d35', '#49391f', '#4d2935'),
            ('#6ee2b7', '#ffd17a', '#ff91a2'),
        ):
            with col:
                st.markdown(
                    f'<div style="background:{bg};border:1px solid {fg}44;border-radius:11px;'
                    f'padding:13px 15px;min-height:80px;">'
                    f'<div style="color:{fg};font-size:14px;font-weight:750;">{label}</div>'
                    f'<div style="color:#e5edf9;font-size:13px;margin-top:6px;">{condition}</div></div>',
                    unsafe_allow_html=True,
                )

        # Extend the drawn High segment far enough to show the selected forecast.
        # The right chart edge is a display limit, NOT a fourth risk boundary.
        limit = max(high * 1.45, float(forecast_incidence) * 1.18 if pd.notna(forecast_incidence) else 0, 0.25)
        risk_fig = go.Figure()
        for left, right, fill in (
            (0, low, '#2fc99a'),
            (low, high, '#f2b84b'),
            (high, limit, '#fc647b'),
        ):
            if right > left:
                risk_fig.add_shape(type='rect', x0=left, x1=right, y0=0.17, y1=0.47,
                                   line=dict(width=0), fillcolor=fill, layer='below')
        for boundary in (low, high):
            risk_fig.add_vline(x=float(boundary), line_width=1, line_dash='dot', line_color='#e9f2ff')
        if pd.notna(forecast_incidence) and forecast_incidence >= 0:
            risk_fig.add_trace(go.Scatter(
                x=[float(forecast_incidence)], y=[0.32], mode='markers',
                marker=dict(symbol='diamond', size=17, color='#ffffff',
                            line=dict(color='#10182a', width=2)),
                hovertemplate='Forecast incidence: %{x:.3f} per 100k<extra></extra>',
                showlegend=False,
            ))
            risk_fig.add_annotation(
                x=float(forecast_incidence), y=0.86, showarrow=True,
                ax=0, ay=-20, arrowcolor='#ffffff', arrowsize=0.8,
                text=f'Forecast: {forecast_incidence:.3f} /100k',
                font=dict(size=12, color='#ffffff'), bgcolor='#24334b', borderpad=5,
            )
        risk_fig.update_layout(
            height=155, margin=dict(l=8, r=8, t=12, b=32),
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#c9d6e9'), dragmode=False,
            xaxis=dict(range=[0, limit], title='Predicted weekly incidence per 100,000',
                       title_font=dict(size=11), tickfont=dict(size=10),
                       gridcolor='#25354c', zeroline=False, fixedrange=True),
            yaxis=dict(range=[0, 1.2], visible=False, fixedrange=True),
        )
        st.plotly_chart(risk_fig, use_container_width=True, config={'displayModeBar': False})
        if pd.notna(forecast_incidence):
            st.caption(f'Selected province: {province} · Predicted risk: {pr.risk_level} · '
                       f'The white diamond marks its forecast incidence. '
                       'The scale uses province-specific historical P50/P75 boundaries.')
    else:
        st.info('Valid provincial risk thresholds are not available for this forecast.')
    st.caption('Risk uses the current year population where available; 2026 may use 2025 as a documented proxy.')

    # section('Province incidence trend', 'Population proxy is used for 2026 unless current provincial denominators are available.')
    # if history is not None and 'population_denominator' in pr.index:
    #     den=pd.to_numeric(pr.get('population_denominator'),errors='coerce')
    #     if pd.notna(den) and den>0 and 'hd' in locals() and not hd.empty:
    #         recent=hd.tail(52).copy()
    #         recent['incidence_per_100k']=recent.cases_plot/den*100000
    #         fig=px.line(recent,x='week_start',y='incidence_per_100k',markers=True,
    #                     labels={'incidence_per_100k':'Incidence /100k','week_start':'Reporting week'})
    #         st.plotly_chart(set_chart(fig,280),use_container_width=True)
    #         st.caption(f'Historical 2026 incidences use the {int(pr.get("population_year",2025))} population proxy for visualization; estimated dengue records are included and remain estimated.')
    section('Compare provinces', 'Weekly incidence normalized using each province’s forecast population denominator.')
    chosen=st.multiselect('Comparison provinces',options,default=[province],max_selections=5,key='analytics_compare')
    if history is not None and chosen and 'cases_for_forecasting' in history:
        comp=history.loc[history.province_en.isin(chosen)].copy()
        denoms=risk[['province_en','population_denominator']].drop_duplicates('province_en') if 'population_denominator' in risk else None
        if denoms is not None:
            comp=comp.merge(denoms,on='province_en',how='left')
            comp['incidence']=pd.to_numeric(comp.cases_for_forecasting,errors='coerce')/pd.to_numeric(comp.population_denominator,errors='coerce')*100000
            comp['week_start']=pd.to_datetime(comp.week_start,errors='coerce')
            comp=comp.sort_values('week_start').groupby('province_en',group_keys=False).tail(26)
            fig=px.line(comp,x='week_start',y='incidence',color='province_en',
                        labels={'incidence':'Incidence /100k','week_start':'Week','province_en':'Province'})
            st.plotly_chart(set_chart(fig,330),use_container_width=True)
            st.caption('Comparison includes imputed historical cases where DDC observations were unavailable.')

# ---------- 4 Environmental Insights ----------
elif page=='Environmental Insights':
    risk = base_data() if risk_file is not None else pd.DataFrame(columns=['province_en','province_id'])
    weather=load_csv(WEATHER)
    history=load_csv(CASES)
    if weather is None:missing_file(WEATHER,'Weekly weather data')
    else:
        province_options = sorted(risk.province_en.tolist())
        if not province_options:
            st.info('Risk CSV is unavailable. Run Phase 6 for province lookup and environmental charts.')
            st.stop()
        province=st.selectbox('Select province',province_options)
        pid=risk.loc[risk.province_en==province,'province_id'].iloc[0]
        wd=weather.loc[weather['province_id'].astype(str).eq(str(pid))].copy() if 'province_id' in weather else pd.DataFrame()
        if wd.empty:st.warning('No weather records for this province.')
        else:
            wd['week_start']=pd.to_datetime(wd['week_start'],errors='coerce')
            wd=wd.sort_values('week_start')
            if 'complete_weather_week' in wd: wd=wd.loc[wd.complete_weather_week.astype(str).str.lower().isin(['true','1'])]
            wd=wd.tail(52)
            candidates={'Temperature (°C)':'temp_mean','Rainfall (mm/week)':'rainfall_total','Relative humidity (%)':'rh_mean'}
            available={label:c for label,c in candidates.items() if c in wd}
            if available:
                stats=st.columns(4,gap='small')
                stats[0].metric('Mean temperature',f"{pd.to_numeric(wd.get('temp_mean',pd.Series(dtype=float)),errors='coerce').mean():.1f} °C" if 'temp_mean' in wd else '—')
                stats[1].metric('Total rainfall',f"{pd.to_numeric(wd.get('rainfall_total',pd.Series(dtype=float)),errors='coerce').sum():.1f} mm" if 'rainfall_total' in wd else '—')
                stats[2].metric('Mean humidity',f"{pd.to_numeric(wd.get('rh_mean',pd.Series(dtype=float)),errors='coerce').mean():.1f}%" if 'rh_mean' in wd else '—')
                if history is not None and {'province_en','week_start','cases_for_forecasting'}.issubset(history.columns):
                    recent_cases=history.loc[history.province_en.map(normalize).eq(normalize(province))].copy()
                    recent_cases['week_start']=pd.to_datetime(recent_cases.week_start,errors='coerce')
                    recent_cases=recent_cases.loc[recent_cases.week_start.isin(wd.week_start)]
                    stats[3].metric('Dengue cases (incl. estimates)',f"{pd.to_numeric(recent_cases.cases_for_forecasting,errors='coerce').sum():,.0f}")
                else:stats[3].metric('Dengue cases','—')
                panel=st.columns(3,gap='small')
                for col_ui,(label,field) in zip(panel,available.items()):
                    with col_ui:
                        with st.container(border=True):
                            st.markdown('**'+label+'**')
                            series=wd[['week_start',field]].copy()
                            series[field]=pd.to_numeric(series[field],errors='coerce')
                            fig=px.line(series,x='week_start',y=field,markers=False,
                                 labels={'week_start':'Week',field:label},
                                 color_discrete_sequence=['#22d3ee' if field=='rainfall_total' else '#9b84ff' if field=='rh_mean' else '#f1be69'])
                            st.plotly_chart(set_chart(fig,270),use_container_width=True)
                st.caption('Weather statistics cover the most recent 52 complete weeks for the selected province. These are operational Open-Meteo estimates, not NASA training measurements.')
            section('Weather and recent dengue cases')
            if history is not None and 'province_en' in history:
                hd=history.loc[history.province_en.map(normalize)==normalize(province)].copy()
                hd['week_start']=pd.to_datetime(hd['week_start'],errors='coerce')
                val='cases_for_forecasting' if 'cases_for_forecasting' in hd else 'dengue_cases'
                if val in hd:
                    common=wd.merge(hd[['week_start',val]],on='week_start',how='inner')
                    if len(common)>=6 and 'rainfall_total' in common:
                        fig=go.Figure()
                        fig.add_trace(go.Bar(x=common.week_start,y=common.rainfall_total,name='Rainfall (mm)',marker_color='#4ba7ed'))
                        fig.add_trace(go.Scatter(x=common.week_start,y=common[val],name='Cases (observed + estimated)',yaxis='y2',line=dict(color='#ff9e6c')))
                        fig.update_layout(yaxis=dict(title='Weekly rainfall'),yaxis2=dict(title='Cases',overlaying='y',side='right',showgrid=False))
                        st.plotly_chart(set_chart(fig,360),use_container_width=True)
                        st.caption('Same-week visual comparison is descriptive, not proof of weather-to-dengue causation or an estimated lag effect.')
                    else:st.info('Not enough matched weather/cases records to compare.')
            else: st.info('Historical cases CSV not available for combined chart.')
    section('Environmental time-lag analysis', 'Exploratory Spearman correlations. Weather lag 1 means weather one reporting week before dengue cases; correlation does not imply causation.')
    if weather is not None and history is not None and {'province_id','week_start','temp_mean','rainfall_total','rh_mean'}.issubset(weather) and {'province_en','week_start'}.issubset(history):
        weather_lag=weather.loc[weather.province_id.astype(str).eq(str(pid))].copy()
        dengue_lag=history.loc[history.province_en.map(normalize).eq(normalize(province))].copy()
        y_col='dengue_cases' if 'dengue_cases' in dengue_lag else 'cases_for_forecasting'
        if y_col in dengue_lag:
            weather_lag['week_start']=pd.to_datetime(weather_lag.week_start,errors='coerce')
            dengue_lag['week_start']=pd.to_datetime(dengue_lag.week_start,errors='coerce')
            if 'case_origin' in dengue_lag: dengue_lag=dengue_lag.loc[dengue_lag.case_origin.eq('observed')]
            merged=weather_lag.merge(dengue_lag[['week_start',y_col]],on='week_start',how='left').sort_values('week_start')
            merged[y_col]=pd.to_numeric(merged[y_col],errors='coerce')
            short={'Temperature':'temp_mean','Rainfall':'rainfall_total','Humidity':'rh_mean'}
            rows=[]
            for name,col in short.items():
                series=pd.to_numeric(merged[col],errors='coerce')
                for lag in range(13):
                    valid=pd.DataFrame({'x':series.shift(lag),'y':merged[y_col]}).dropna()
                    corr=valid.x.corr(valid.y,method='spearman') if len(valid)>=10 and valid.x.nunique()>1 and valid.y.nunique()>1 else np.nan
                    rows.append({'Variable':name,'Lag (weeks)':lag,'Spearman rho':corr,'Pairs':len(valid)})
            correlations=pd.DataFrame(rows)
            show=correlations.pivot(index='Variable',columns='Lag (weeks)',values='Spearman rho')
            fig=px.imshow(show,aspect='auto',color_continuous_scale='RdBu_r',zmin=-1,zmax=1,
                          labels={'color':'Spearman ρ','x':'Weather lag (weeks)'},text_auto='.2f')
            st.plotly_chart(set_chart(fig,320),use_container_width=True)
            lagvar=st.selectbox('Lag scatter variable',list(short),key='env_lag_variable')
            lagnum=st.slider('Weather lag (weeks)',0,12,4,key='env_lag_week')
            scatter=pd.DataFrame({'Lagged weather':pd.to_numeric(merged[short[lagvar]],errors='coerce').shift(lagnum),
                                  'Dengue cases':merged[y_col]}).dropna()
            if len(scatter)>=10:
                fig=px.scatter(scatter,x='Lagged weather',y='Dengue cases',opacity=.66,
                               labels={'Lagged weather':f'{lagvar}, {lagnum}-week lag'})
                st.plotly_chart(set_chart(fig,320),use_container_width=True)
                st.caption(f'{len(scatter)} non-missing observation pairs; estimates excluded from the dengue outcome where provenance was available.')
            else:st.info('Not enough observed dengue-weather pairs for this lag.')
        else: st.info('Historical dengue target field unavailable for lag analysis.')
    else:st.info('Weather and historical cases are required to compute lag correlations.')
    section('Model feature importance')
    # Feature importance belongs to the final LightGBM forecasting model.
    # The saved model is a Pipeline: 54 source inputs become 130 transformed
    # columns after one-hot encoding the 77 Thailand provinces.
    model_path = github_resolve(MODEL, ROOT, required=False)
    meta_path = github_resolve(META, ROOT, required=False)
    if model_path.is_file() and meta_path.is_file():
        try:
            import joblib
            from sklearn.pipeline import Pipeline

            # Only load model artifacts produced by this trusted project.
            obj = _trusted_lightgbm_model(str(model_path), model_path.stat().st_mtime_ns)
            md = load_json(META)
            if not isinstance(md, dict):
                raise ValueError('Model metadata is missing or invalid.')
            if md.get('selected_model') != 'LightGBM' or md.get('mode') != 'dengue_weather':
                raise ValueError('Model metadata does not identify the selected LightGBM weather model.')
            if not isinstance(obj, Pipeline):
                raise ValueError('Expected the saved preprocessing + LightGBM pipeline.')

            estimator = obj.steps[-1][1]
            preprocessor = obj.named_steps.get('prep')
            if preprocessor is None or not hasattr(preprocessor, 'get_feature_names_out'):
                raise ValueError('Saved pipeline has no accessible feature-name preprocessor.')
            if not hasattr(estimator, 'feature_importances_'):
                raise ValueError('The fitted estimator does not expose feature importances.')

            feature_names = list(preprocessor.get_feature_names_out())
            importance_values = np.asarray(estimator.feature_importances_, dtype=float)
            if len(feature_names) != len(importance_values):
                raise ValueError(
                    f'Preprocessor yields {len(feature_names)} features but the estimator '
                    f'has {len(importance_values)} importance scores.'
                )

            # Preserve original feature labels; recombine all encoded province
            # indicators to avoid reporting 77 dummy variables separately.
            def original_feature_name(name):
                if name.startswith('num__'):
                    return name[len('num__'):]
                if name.startswith('province__province_'):
                    return 'province'
                return name.split('__', 1)[-1]

            scores = pd.DataFrame({
                'feature': [original_feature_name(name) for name in feature_names],
                'importance': importance_values
            })
            scores = scores.groupby('feature', as_index=False)['importance'].sum()
            original_features = set(md.get('feature_columns', []))
            if original_features and set(scores['feature']) != original_features:
                raise ValueError('Transformed features cannot be aligned with the saved 54-feature metadata.')
            scores = scores.nlargest(15, 'importance').sort_values('importance')

            fig = px.bar(
                scores, x='importance', y='feature', orientation='h',
                labels={'importance': 'LightGBM split importance', 'feature': 'Predictor'},
                color_discrete_sequence=['#22d3ee']
            )
            fig.update_traces(hovertemplate='%{y}<br>Split importance: %{x:.0f}<extra></extra>')
            st.plotly_chart(set_chart(fig, 480), use_container_width=True)
            st.caption(
                'Feature importance is the number of tree splits using each predictor. '
                'One-hot-encoded province indicators are summed under province. '
                'Higher importance is not evidence of causality or better standalone predictive accuracy.'
            )
        except Exception as exc:
            st.warning(f'Cannot display LightGBM feature importance: {exc}')
    else:
        st.info('Saved forecasting model or metadata is unavailable. '
                'The chart requires artifacts_fyp/five_ml_model_training/'
                'selected_model.joblib and selected_model_metadata.json.')

# ---------- 5 Selected Model Performance ----------
elif page == 'Model Performance':
    # Page-scoped visual system: no global changes to other pages.
    # Match the existing four dashboard pages: identical solid panels, borders,
    # metric size, heading hierarchy and spacing. No separate gradient/numbered UI.
    st.html(r"""<style>
    .mp-intro{color:#95a8c6;font-size:13px;line-height:1.65;margin:0 0 20px}
    .mp-intro b{color:#e9f2ff}
    .mp-kpi{background:#141e32;border:1px solid #293851;border-radius:13px;
      padding:18px;min-height:120px}
    .mp-kpi-label{color:#96a9c8;font-size:12px;font-weight:500}
    .mp-kpi-value{font-size:26px;color:#e9f2ff;font-weight:750;
      letter-spacing:-.5px;line-height:1.25;margin:7px 0 3px;font-variant-numeric:tabular-nums}
    .mp-kpi-foot{color:#95a8c6;font-size:11px;line-height:1.5}
    .mp-note{background:#1a2940;border-left:3px solid #22d3ee;
      padding:12px 14px;color:#b9cde7;border-radius:7px;
      font-size:12px;line-height:1.7;margin:13px 0 20px}
    .mp-risk-wrap{background:#141e32;border:1px solid #293851;border-radius:13px;
      padding:18px 18px 14px 18px;margin:10px 0 15px}
    .mp-risk-grid{display:grid;grid-template-columns:1fr 1fr;gap:0}
    .mp-risk-col{padding:4px 18px 8px 6px}
    .mp-risk-col + .mp-risk-col{border-left:1px solid #293851;padding-left:26px}
    .mp-risk-kicker{font-size:12px;font-weight:800;letter-spacing:.04em;color:#3ea3ff;
      text-transform:uppercase;margin-bottom:12px}
    .mp-risk-title{font-size:18px;font-weight:700;color:#e9f2ff;margin-bottom:18px}
    .mp-risk-formula{font-size:22px;line-height:1.4;color:#e9f2ff;font-weight:700;
      margin:18px 0 10px 0}
    .mp-risk-math{font-family:Georgia,"Times New Roman",serif;font-weight:500}
    .mp-risk-muted{font-size:13px;color:#95a8c6;line-height:1.65}
    .mp-risk-rule{display:flex;justify-content:space-between;align-items:center;
      gap:16px;padding:14px 0;border-bottom:1px solid #293851}
    .mp-risk-rule:last-child{border-bottom:0}
    .mp-risk-name{font-size:14px;font-weight:700;min-width:92px}
    .mp-risk-name.low{color:#67d39b}
    .mp-risk-name.moderate{color:#d8a840}
    .mp-risk-name.high{color:#ff6a7f}
    .mp-risk-cond{font-size:14px;color:#dbe6f7;text-align:right}
    .mp-risk-example{margin-top:14px;border:1px solid #293851;border-radius:10px;
      padding:12px 14px;background:rgba(255,255,255,.02);font-size:13px;line-height:1.7;color:#c8d7ec}
    .mp-risk-example b{color:#eef5ff}
    @media(max-width:900px){
      .mp-risk-grid{grid-template-columns:1fr}
      .mp-risk-col + .mp-risk-col{border-left:0;border-top:1px solid #293851;padding-left:6px;padding-top:18px}
      .mp-risk-formula{font-size:19px}
    }
    </style>""")
    selected_model = 'LightGBM'
    selected_mode = 'dengue_weather'
    st.html("""<div class="mp-intro"><b>LightGBM · Dengue + weather time-lag features</b> — One-week-ahead provincial case-count forecasting. Selected through 2022–2024 expanding-window validation and independently evaluated using 2025 data.</div>""")
    # Load archived model results without comparing other algorithms on this page.
    test = load_csv(TEST)
    if test is None:
        test = load_csv(TEST_OLD)
    cv = load_csv(CV)

    def selected_rows(frame):
        if frame is None or frame.empty or 'model' not in frame.columns:
            return pd.DataFrame()
        out = frame.loc[
            frame['model'].astype(str).str.strip().str.casefold().eq(selected_model.casefold())
        ].copy()
        if 'mode' in out.columns:
            out = out.loc[out['mode'].astype(str).str.strip().eq(selected_mode)]
        return out

    def safe_value(record, *fields):
        if record is None:
            return None
        for field in fields:
            if field in record.index:
                value = pd.to_numeric(record[field], errors='coerce')
                if pd.notna(value) and np.isfinite(value):
                    return float(value)
        return None

    test_rows = selected_rows(test)
    test_row = test_rows.iloc[0] if not test_rows.empty else None
    cv_rows = selected_rows(cv)
    cv_row = cv_rows.iloc[0] if not cv_rows.empty else None

    def fmt_metric(value, digits=4):
        return f'{value:.{digits}f}' if value is not None else '—'

    # Metadata is a fallback only for the selected model's aggregate statistics.
    md = load_json(META)
    md_valid = (
        isinstance(md, dict)
        and str(md.get('selected_model', '')).casefold() == selected_model.casefold()
        and str(md.get('mode', '')) == selected_mode
        and str(md.get('test_year', '')) == '2025'
    )
    if not md_valid:
        md = {}

    test_mae = safe_value(test_row, 'MAE', 'mae')
    test_rmse = safe_value(test_row, 'RMSE', 'rmse')
    test_r2 = safe_value(test_row, 'R2', 'R²', 'r2')
    if test_mae is None:
        test_mae = safe_value(pd.Series(md), 'test_MAE')
    if test_rmse is None:
        test_rmse = safe_value(pd.Series(md), 'test_RMSE')
    if test_r2 is None:
        test_r2 = safe_value(pd.Series(md), 'test_R2')
    cv_mae = safe_value(cv_row, 'CV_MAE', 'cv_mae')
    if cv_mae is None:
        cv_mae = safe_value(pd.Series(md), 'CV_MAE')

    section('Forecasting performance')
    kpis = st.columns(4, gap='medium')
    kpi_data = [
        ('2022–2024 CV MAE', fmt_metric(cv_mae), 'Validation · cases / province-week'),
        ('2025 Test MAE', fmt_metric(test_mae), 'Holdout · cases / province-week'),
        ('2025 Test RMSE', fmt_metric(test_rmse), 'Holdout · cases / province-week'),
        ('2025 Test R²', fmt_metric(test_r2), 'Holdout · goodness of fit'),
    ]
    for col, (label, value, foot) in zip(kpis, kpi_data):
        with col:
            st.html(
                f'<div class="mp-kpi"><div class="mp-kpi-label">{label}</div>'
                f'<div class="mp-kpi-value">{value}</div>'
                f'<div class="mp-kpi-foot">{foot}</div></div>'
            )
    st.html("""<div class="mp-note"><b>Evaluation:</b> The 2022–2024 CV MAE summarises
      expanding-window validation used for model selection. The 2025 test was held out.
      MAE and RMSE measure <b>case-count error</b>.</div>""")

    # Focus the page on LightGBM predictions only.
    section('Actual vs predicted · 2025')
    predictions = load_csv(PRED_2025)
    d = selected_rows(predictions)
    if not d.empty and 'prediction' in d.columns:
        actual_candidates = [
            'target_next_week_cases', 'target', 'target_cases',
            'actual_cases', 'actual', 'y_true', 'dengue_cases', 'next_week_cases'
        ]
        actual_col = next((name for name in actual_candidates if name in d.columns), None)
        date_col = next((name for name in [
            'target_next_week_date', 'target_date', 'forecast_week_start', 'week_start'
        ] if name in d.columns), None)
        province_col = next((name for name in ['province', 'province_en'] if name in d.columns), None)
        if actual_col:
            d[actual_col] = pd.to_numeric(d[actual_col], errors='coerce')
            d['prediction'] = pd.to_numeric(d['prediction'], errors='coerce')
            d = d.dropna(subset=[actual_col, 'prediction']).copy()
            # National view: aggregate the 77 province-level test predictions by week.
            # Individual provinces remain in d for residual/provincial MAE diagnostics.
            chart_data = d.copy()

            if date_col and not chart_data.empty:
                chart_data[date_col] = pd.to_datetime(chart_data[date_col], errors='coerce')
                series = (chart_data.dropna(subset=[date_col])
                          .groupby(date_col, as_index=False)[[actual_col, 'prediction']].sum()
                          .sort_values(date_col))
                if not series.empty:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=series[date_col], y=series[actual_col], name='Actual cases',
                        mode='lines', line=dict(color='#22d3ee', width=2)
                    ))
                    fig.add_trace(go.Scatter(
                        x=series[date_col], y=series['prediction'], name='LightGBM predicted',
                        mode='lines', line=dict(color='#9b84ff', width=2)
                    ))
                    fig.update_layout(xaxis_title='Target reporting week',
                                      yaxis_title='Weekly dengue case count')
                    st.plotly_chart(set_chart(fig,390), use_container_width=True)
                    st.caption('Each point is the sum of all available provincial 2025 test rows for that week. This is an aggregation of provincial predictions, not a separate national model.')
                else:
                    st.info('No usable dated predictions for the all-province weekly chart.')
            else:
                st.info('Prediction dates are unavailable; the weekly trend chart cannot be shown.')

            section('Prediction error diagnostics')
            st.caption('Scatter plot compares predicted and actual cases; residuals are actual minus predicted. Positive residuals indicate underprediction, negative residuals indicate overprediction.')
            d['residual'] = d[actual_col] - d['prediction']
            c1, c2 = st.columns(2, gap='large')
            with c1:
                fig = px.scatter(d, x=actual_col, y='prediction',
                                 opacity=.45,
                                 labels={actual_col:'Actual cases', 'prediction':'Predicted cases'})
                if not d.empty:
                    max_cases = max(d[actual_col].max(), d['prediction'].max(), 0)
                    fig.add_trace(go.Scatter(
                        x=[0, max_cases], y=[0, max_cases], mode='lines',
                        name='Perfect prediction',
                        line=dict(color='#f1be69', dash='dash')
                    ))
                st.plotly_chart(set_chart(fig,340), use_container_width=True)
            with c2:
                fig = px.histogram(d, x='residual', nbins=45,
                                   labels={'residual':'Actual − predicted (cases)'},
                                   color_discrete_sequence=['#9b84ff'])
                st.plotly_chart(set_chart(fig,340), use_container_width=True)

            if province_col and not d.empty:
                prov_mae = (d.groupby(province_col)['residual']
                            .apply(lambda s: s.abs().mean())
                            .sort_values(ascending=False).head(12))
                fig = px.bar(
                    x=prov_mae.values, y=prov_mae.index, orientation='h',
                    labels={'x':'MAE (cases)', 'y':'Province'},
                    color_discrete_sequence=['#22d3ee']
                )
        else:
            st.info('Could not identify the actual dengue case-count column in predictions_2025.csv.')
    else:
        st.info('2025 LightGBM forecast rows are unavailable. '
                'Expected predictions_2025.csv with model=LightGBM and mode=dengue_weather.')

    section('How predicted cases become relative risk')
    st.html("""<div class="mp-risk-wrap">
      <div class="mp-risk-grid">
        <div class="mp-risk-col">
          <div class="mp-risk-kicker">01 / Incidence calculation</div>
          <div class="mp-risk-title">Convert predicted cases to incidence</div>
          
            <div class="mp-risk-formula"
                style="display:flex; align-items:center; gap:12px; margin:18px 0;">

            <span style="
                display:inline-flex;
                flex-direction:column;
                align-items:center;
                justify-content:center;
                color:#e9f2ff;
                font-size:20px;
                line-height:1.4;
            ">
                <span style="
                    display:block;
                    width:100%;
                    padding:0 12px 6px;
                    border-bottom:1.6px solid #e9f2ff;
                    text-align:center;
                    white-space:nowrap;
                    box-sizing:border-box;
                ">
                Predicted cases
                </span>

                <span style="padding-top:6px; text-align:center;">
                Population
                </span>
            </span>

            <span style="
                color:#e9f2ff;
                font-size:20px;
                white-space:nowrap;
            ">
                × 100,000
            </span>

            </div>

          <div class="mp-risk-muted">Weekly cases per 100,000 residents.</div>
        </div>
        <div class="mp-risk-col">
          <div class="mp-risk-kicker">02 / Risk classification</div>
          <div class="mp-risk-title">Apply provincial P50 / P75</div>
          <div class="mp-risk-rule"><span class="mp-risk-name low">LOW</span><span class="mp-risk-cond">Incidence ≤ P50</span></div>
          <div class="mp-risk-rule"><span class="mp-risk-name moderate">MODERATE</span><span class="mp-risk-cond">P50 &lt; Incidence ≤ P75</span></div>
          <div class="mp-risk-rule"><span class="mp-risk-name high">HIGH</span><span class="mp-risk-cond">Incidence &gt; P75</span></div>
        </div>
      </div>
      <div class="mp-risk-example"><b>Example:</b> 100 predicted cases ÷ 2,000,000 residents × 100,000 = <b>5.0 per 100,000</b>.<br>If P50 = 3.0 and P75 = 4.5, the result is <b>High relative risk</b>.</div>
    </div>""")
    st.caption('These are study-defined, province-relative risk categories—not official DDC outbreak declarations and not outputs from a separate classification model.')

st.divider()
st.caption('Thailand Dengue Forecasting • Academic prototype • Study-defined relative incidence risk, not an official DDC outbreak warning • Forecasts are estimates.')
