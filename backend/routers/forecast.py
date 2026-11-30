"""Latest validated forecast and risk from a single commit-pinned source."""
from fastapi import APIRouter, HTTPException
from backend import github_source as source

router = APIRouter(prefix="/api", tags=["Forecast and Risk"])
FORECAST = "data/processed/thailand_next_week_forecast.csv"
RISK = "data/processed/thailand_next_week_risk.csv"


def load_published(rel, snap):
    data = source.csv(rel, snap, dtype={"province_id": str})
    m = source.manifest(snap, required=(snap["mode"] == "github"))
    source.assert_validated_forecast(snap, data, published_manifest=m)
    return data, m


def week_info(df):
    return {c: str(df[c].iloc[0])[:10] for c in (
        "input_week_start", "input_week_end", "forecast_week_start", "forecast_week_end"
    ) if c in df.columns}


@router.get("/forecast/latest")
def latest_forecast():
    snap = source.current_snapshot()
    df, m = load_published(FORECAST, snap)
    return {"status": "success", **source.provenance(snap, m), **week_info(df),
            "total_records": len(df), "data": source.records(df)}


@router.get("/forecast/province/{province_id}")
def province_forecast(province_id: str):
    snap = source.current_snapshot()
    df, m = load_published(FORECAST, snap)
    if "province_id" not in df.columns:
        raise HTTPException(503, "Forecast lacks province_id")
    selected = df.loc[df["province_id"].astype(str) == province_id]
    if len(selected) != 1:
        raise HTTPException(404, "No unique forecast for province ID")
    return {"status": "success", **source.provenance(snap, m), **week_info(df),
            "province_id": province_id, "total_records": 1,
            "data": source.records(selected)}


@router.get("/risk/map")
def risk_map():
    snap = source.current_snapshot()
    df, m = load_published(RISK, snap)
    needed = {"risk_level", "predicted_cases", "predicted_weekly_incidence_per_100k"}
    if needed - set(df.columns):
        raise HTTPException(503, f"Risk dataset missing fields: {sorted(needed-set(df.columns))}")
    if not df["risk_level"].isin(["Low", "Moderate", "High"]).all():
        raise HTTPException(503, "Risk dataset contains invalid risk labels")
    return {"status": "success", **source.provenance(snap, m), **week_info(df),
            "total_provinces": len(df), "data": source.records(df)}
