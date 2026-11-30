"""Read-only artifact gateway for existing Streamlit page datasets.

Explicit allowlist only; no caller-controlled file paths, training or writes.
"""
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from backend import github_source as source
import re
from functools import lru_cache
import pandas as pd

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard Data"])

# Existing dashboard data columns are preserved byte-for-byte for chart compatibility.
CSV_ARTIFACTS = {
    "risk": "data/processed/thailand_next_week_risk.csv",
    "forecast": "data/processed/thailand_next_week_forecast.csv",
    "cases": "data/processed/thailand_cases_estimated.csv",
    "merged_ddc": "data/processed/thailand_merged_raw.csv",
    "historical": "data/thailand_dengue_nasa_features_FULL.csv",
    "weather": "data/interim/thailand_weather_weekly.csv",
    "provinces": "data/reference/thailand_provinces.csv",
    "test_results": "artifacts_fyp/five_ml_model_training/test_2025_results.csv",
    "test_results_legacy": "artifacts_fyp/five_ml_model_training/independent_2025_results.csv",
    "cv_results": "artifacts_fyp/five_ml_model_training/selected_by_cv.csv",
    "test_predictions": "artifacts_fyp/five_ml_model_training/predictions_2025.csv",
    "risk_confusion": "data/reports/risk_evaluation_2025/confusion_matrix_2025.csv",
    "risk_predictions": "data/reports/risk_evaluation_2025/risk_predictions_2025.csv",
    "official_ddc_summary": "data/raw/thailand_ddc_official_summary.csv",
}
JSON_ARTIFACTS = {
    "model_metadata": "artifacts_fyp/five_ml_model_training/selected_model_metadata.json",
    "risk_metrics": "data/reports/risk_evaluation_2025/risk_metrics_2025.json",
    "manifest": "data/processed/weekly_pipeline_manifest.json",
}


def pinned_snapshot(revision):
    snap = source.current_snapshot()
    if revision is not None:
        if not re.fullmatch(r"[0-9a-f]{40}|local", revision):
            raise HTTPException(422, "revision must be a Git commit SHA")
        if snap["mode"] == "local" and revision != "local":
            raise HTTPException(422, "local data mode does not accept a Git SHA")
        if snap["mode"] == "github" and revision == "local":
            raise HTTPException(422, "GitHub data mode requires a Git SHA")
        snap = {**snap, "sha": revision}
    return snap


@lru_cache(maxsize=48)
def _check_validated_artifact(path_string, file_mtime_ns, data_mode, repo, sha):
    """Validate an immutable, commit-pinned CSV once per process.

    File modification time invalidates this cache in local mode too.
    Only successful validations are cached.
    """
    frame = pd.read_csv(path_string, encoding="utf-8-sig", low_memory=False,
                        dtype={"province_id": str})
    if frame.empty or frame.columns.duplicated().any():
        raise HTTPException(503, "Empty CSV or duplicate columns")
    snap = {"mode": data_mode, "repository": repo, "sha": sha}
    source.assert_validated_forecast(snap, frame)
    return True


@router.get("/artifacts/{artifact_key}")
def artifact(artifact_key: str, revision: str | None = Query(default=None)):
    path = CSV_ARTIFACTS.get(artifact_key) or JSON_ARTIFACTS.get(artifact_key)
    if path is None:
        raise HTTPException(404, "Unknown dashboard artifact")
    snap = pinned_snapshot(revision)
    target = source.resolve(path, snap, required=True)
    if artifact_key in ("risk", "forecast"):
        try:
            _check_validated_artifact(str(target), target.stat().st_mtime_ns,
                                      snap["mode"], snap["repository"], snap["sha"])
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, f"Cannot validate {artifact_key}: {exc}") from exc
    mime = "application/json" if artifact_key in JSON_ARTIFACTS else "text/csv"
    # Keep responses private: repository artifacts may not be public.
    return FileResponse(target, media_type=mime,
        headers={"X-Source-Commit": snap["sha"], "X-Data-Artifact": artifact_key,
                 "Cache-Control": "private, no-store"})
