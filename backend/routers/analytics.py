"""Environmental and model-metric endpoints using commit-pinned GitHub data."""
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from backend import github_source as source

router = APIRouter(tags=["Environmental and Model Analytics"])
WEATHER = "data/interim/thailand_weather_weekly.csv"
REF = "data/reference/thailand_provinces.csv"
DIR = "artifacts_fyp/five_ml_model_training/"

@router.get("/api/environment/provinces/{province_id}")
def province_environment(province_id: str, weeks: int = Query(default=52, ge=1, le=520)):
    snap = source.current_snapshot()
    ref = source.csv(REF, snap, dtype={"province_id": str})
    weather = source.csv(WEATHER, snap, dtype={"province_id": str})
    if not {"province_id", "province_en"}.issubset(ref):
        raise HTTPException(503, "Invalid province reference schema")
    selected_ref = ref[ref.province_id == province_id]
    if len(selected_ref) != 1:
        raise HTTPException(404, "Unknown province ID")
    required = {"province_id", "week_start", "temp_mean", "rainfall_total", "rh_mean"}
    if required-set(weather):
        raise HTTPException(503, f"Weather missing fields: {sorted(required-set(weather))}")
    df = weather[weather.province_id == province_id].copy()
    if df.empty:
        raise HTTPException(404, "No weekly weather for province")
    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
    if df["week_start"].isna().any() or df["week_start"].duplicated().any():
        raise HTTPException(503, "Invalid or duplicated weather week")
    if "complete_weather_week" in df:
        df = df[df["complete_weather_week"].astype(str).str.lower().isin(["true", "1"])]
    for col in ("temp_mean", "rainfall_total", "rh_mean"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["temp_mean", "rainfall_total", "rh_mean"])
    df = df.sort_values("week_start").tail(weeks).copy()
    if df.empty:
        raise HTTPException(404, "No complete weather records")
    df["week_start"] = df["week_start"].dt.strftime("%Y-%m-%d")
    columns = ["week_start", "temp_mean", "rainfall_total", "rh_mean"]
    if "week_end" in df:
        columns.insert(1, "week_end")
    return {"status": "success", **source.provenance(snap),
            "province_id": province_id, "province": str(selected_ref.iloc[0].province_en),
            "returned_weeks": len(df), "data": source.records(df[columns])}


@router.get("/api/model/performance")
def model_performance():
    snap = source.current_snapshot()
    # These results are optional research artifacts, unlike operational risk and DDC.
    # Try published artifacts; if missing, retain the original locally trained results.
    cv = source.csv(DIR + "selected_by_cv.csv", snap, required=False)
    test = source.csv(DIR + "test_2025_results.csv", snap, required=False)
    if cv is None or test is None:
        raise HTTPException(503, "Model evaluation files unavailable")
    if not {"model", "mode", "CV_MAE"}.issubset(cv) or not {"model", "mode", "MAE", "RMSE", "R2"}.issubset(test):
        raise HTTPException(503, "Model evaluation columns do not match training outputs")
    a = cv[(cv.model == "LightGBM") & (cv["mode"] == "dengue_weather")]
    b = test[(test.model == "LightGBM") & (test["mode"] == "dengue_weather")]
    if len(a) != 1 or len(b) != 1:
        raise HTTPException(503, "Missing unique LightGBM dengue_weather evaluation")
    try:
        metrics = {"cv_mae": float(a.iloc[0].CV_MAE), "test_mae": float(b.iloc[0].MAE),
                   "test_rmse": float(b.iloc[0].RMSE), "test_r2": float(b.iloc[0].R2)}
    except (ValueError, TypeError) as exc:
        raise HTTPException(503, "Non-numeric model metrics") from exc
    return {"status": "success", **source.provenance(snap), "selected_model": "LightGBM",
            "feature_configuration": "dengue_weather", "validation_period": "2022-2024", "test_period": "2025",
            "metrics": metrics,
            "cv_comparison": source.records(cv[["model", "mode", "CV_MAE"]]),
            "test_comparison": source.records(test[["model", "mode", "MAE", "RMSE", "R2"]])}
