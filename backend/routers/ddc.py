"""Read observed Thai DDC records from the configured, commit-pinned GitHub source."""
import os
from pathlib import PurePosixPath
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from backend import github_source as source

router = APIRouter(prefix="/api/ddc", tags=["DDC Surveillance"])
REQUIRED = {"week_start", "week_end", "province_th", "health_region", "dengue_cases"}


def ddc_artifact():
    """Honor the collector's original GITHUB_DATA_DIR and GITHUB_MASTER_NAME."""
    directory = os.getenv("GITHUB_DATA_DIR", "data/recent").strip().strip("/")
    filename = os.getenv("GITHUB_MASTER_NAME", "thailand_ddc_weekly_master.csv").strip()
    path = PurePosixPath(directory) / filename
    if (path.is_absolute() or ".." in path.parts or not path.as_posix().startswith("data/")
            or filename != "thailand_ddc_weekly_master.csv"):
        raise HTTPException(503, "Unsafe or invalid configured DDC artifact path")
    return path.as_posix()


def load_ddc(snap):
    path = ddc_artifact()
    df = source.csv(path, snap)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise HTTPException(503, f"DDC data missing columns: {sorted(missing)}")
    for col in ("week_start", "week_end"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
        if df[col].isna().any():
            raise HTTPException(503, f"DDC data contains invalid {col}")
    df["dengue_cases"] = pd.to_numeric(df["dengue_cases"], errors="coerce")
    counts = df["dengue_cases"]
    if (counts.isna().any() or (counts < 0).any() or (counts % 1 != 0).any()):
        raise HTTPException(503, "DDC observed case counts must be nonnegative integers")
    if df.duplicated(["week_start", "province_th"]).any():
        raise HTTPException(503, "DDC contains duplicate province-week observations")
    return df, path


@router.get("/latest")
def latest():
    snap = source.current_snapshot()
    df, path = load_ddc(snap)
    recent = df[df.week_start.eq(df.week_start.max())].copy()
    return {"status": "success", **source.provenance(snap), "source_artifact": path,
            "week_start": recent.week_start.iloc[0].strftime("%Y-%m-%d"),
            "week_end": recent.week_end.iloc[0].strftime("%Y-%m-%d"),
            "reported_provinces": int(recent.province_th.nunique()),
            "reported_cases_total": int(recent.dengue_cases.sum()),
            "coverage_note": "Only explicitly reported DDC provinces; unlisted provinces are unknown, not zero.",
            "data": source.records(recent)}


@router.get("/history")
def history(province_th: str | None = None,
            limit: int = Query(default=200, ge=1, le=5000)):
    snap = source.current_snapshot()
    df, path = load_ddc(snap)
    if province_th:
        df = df[df.province_th.astype(str).str.strip().eq(province_th.strip())]
    df = df.sort_values(["week_start", "province_th"], ascending=[False, True]).head(limit)
    return {"status": "success", **source.provenance(snap), "source_artifact": path,
            "total_records": int(len(df)), "data": source.records(df)}
