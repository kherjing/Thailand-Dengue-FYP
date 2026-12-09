"""Streamlit-side HTTP client for the Thailand Dengue FastAPI backend.

Copy to FYP_Code/dashboard/api_client.py.
This module does not load local CSVs, retrain models, or alter GitHub data.
Configure THAILAND_API_URL, default http://127.0.0.1:8000.
"""
from __future__ import annotations

import os
from urllib.parse import quote
from typing import Any

import pandas as pd
import requests
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"


class BackendError(RuntimeError):
    """Backend unreachable, HTTP error or invalid response."""


def api_base_url() -> str:
    return os.getenv("THAILAND_API_URL", DEFAULT_API_URL).rstrip("/")


def get_json(path: str, *, params: dict[str, Any] | None = None, timeout: int = 20) -> dict:
    if not path.startswith("/api/"):
        raise ValueError("Only /api/ paths are supported")
    url = api_base_url() + path
    try:
        response = requests.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        body = response.json()
    except requests.exceptions.Timeout as exc:
        raise BackendError(f"API request timed out: {path}") from exc
    except requests.exceptions.RequestException as exc:
        detail = ""
        if getattr(exc, "response", None) is not None:
            try:
                detail = str(exc.response.json().get("detail", ""))
            except ValueError:
                detail = exc.response.text[:300]
        raise BackendError(f"API request failed: {path}. {detail or exc}") from exc
    except ValueError as exc:
        raise BackendError(f"Invalid JSON response from {path}") from exc
    if not isinstance(body, dict):
        raise BackendError(f"Unexpected JSON response from {path}: expected object")
    return body


def records_frame(body: dict, *, field: str = "data") -> pd.DataFrame:
    rows = body.get(field)
    if not isinstance(rows, list):
        raise BackendError(f"Backend response is missing an array named '{field}'")
    return pd.DataFrame.from_records(rows)


def health() -> dict:
    return get_json("/api/health", timeout=5)


def provinces() -> pd.DataFrame:
    body = get_json("/api/provinces")
    df = records_frame(body)
    if len(df) != 77 or "province_id" not in df.columns or df["province_id"].nunique() != 77:
        raise BackendError("Provinces API did not return 77 unique province IDs")
    return df


def latest_ddc() -> tuple[dict, pd.DataFrame]:
    body = get_json("/api/ddc/latest")
    return body, records_frame(body)


def ddc_history(*, province_th: str | None = None, limit: int = 200) -> pd.DataFrame:
    params: dict[str, Any] = {"limit": limit}
    if province_th:
        params["province_th"] = province_th
    return records_frame(get_json("/api/ddc/history", params=params))


def latest_forecast() -> tuple[dict, pd.DataFrame]:
    body = get_json("/api/forecast/latest")
    return body, records_frame(body)


def risk_map() -> tuple[dict, pd.DataFrame]:
    body = get_json("/api/risk/map")
    df = records_frame(body)
    if len(df) != 77:
        raise BackendError(f"Risk API returned {len(df)} rows, expected 77")
    return body, df


def province_environment(province_id: str, *, weeks: int = 52) -> tuple[dict, pd.DataFrame]:
    body = get_json(f"/api/environment/provinces/{quote(province_id, safe='')}", params={"weeks": weeks})
    return body, records_frame(body)


def model_performance() -> dict:
    return get_json("/api/model/performance")


def model_schema() -> dict:
    return get_json("/api/model/schema")

# Explicit allowlisted dashboard datasets. Preserves full CSV schemas for existing charts.
ARTIFACT_KEYS = {
    "data/processed/thailand_next_week_risk.csv": "risk",
    "data/processed/thailand_next_week_forecast.csv": "forecast",
    "data/processed/thailand_cases_estimated.csv": "cases",
    "data/processed/thailand_merged_raw.csv": "merged_ddc",
    "data/thailand_dengue_nasa_features_FULL.csv": "historical",
    "data/interim/thailand_weather_weekly.csv": "weather",
    "data/reference/thailand_provinces.csv": "provinces",
    "artifacts_fyp/five_ml_model_training/test_2025_results.csv": "test_results",
    "artifacts_fyp/five_ml_model_training/independent_2025_results.csv": "test_results_legacy",
    "artifacts_fyp/five_ml_model_training/selected_by_cv.csv": "cv_results",
    "artifacts_fyp/five_ml_model_training/predictions_2025.csv": "test_predictions",
    "data/reports/risk_evaluation_2025/confusion_matrix_2025.csv": "risk_confusion",
    "data/reports/risk_evaluation_2025/risk_predictions_2025.csv": "risk_predictions",
    "data/recent/thailand_ddc_official_summary.csv": "official_ddc_summary",
    "artifacts_fyp/five_ml_model_training/selected_model_metadata.json": "model_metadata",
    "data/reports/risk_evaluation_2025/risk_metrics_2025.json": "risk_metrics",
    "data/processed/weekly_pipeline_manifest.json": "manifest",
}


def artifact_key(path, root):
    """Convert a project file path to an explicitly allowed backend artifact key."""
    from pathlib import Path
    try:
        relative = Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return None
    return ARTIFACT_KEYS.get(relative)


@st.cache_data(ttl=300, show_spinner=False, max_entries=80)
def _artifact_download_cached(base_url: str, key: str, revision: str | None):
    """Cache immutable commit-pinned artifact bytes across Streamlit reruns.

    SHA is part of the cache key; a new GitHub revision gets a fresh response.
    TTL also keeps local development mode and transient server changes bounded.
    """
    url = base_url + "/api/dashboard/artifacts/" + quote(key, safe="")
    params = {"revision": revision} if revision else None
    try:
        response = requests.get(url, params=params, timeout=90)
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        detail = ""
        if getattr(exc, "response", None) is not None:
            try:
                detail = str(exc.response.json().get("detail", ""))
            except ValueError:
                detail = exc.response.text[:200]
        raise BackendError(f"Artifact {key} unavailable: {detail or exc}") from exc

    returned_sha = response.headers.get("X-Source-Commit")
    if revision and returned_sha != revision:
        raise BackendError(
            f"Snapshot mismatch for {key}: expected {revision}, got {returned_sha}"
        )
    return response.content


def _artifact_get(key, revision):
    return _artifact_download_cached(api_base_url(), key, revision)

@st.cache_data(ttl=300, show_spinner=False, max_entries=40)
def _artifact_frame_cached(base_url: str, key: str, revision: str | None):
    from io import BytesIO
    content = _artifact_download_cached(base_url, key, revision)
    return pd.read_csv(BytesIO(content), encoding="utf-8-sig", low_memory=False)


def artifact_csv(key, *, revision=None):
    if key not in ARTIFACT_KEYS.values() or key in {"manifest", "model_metadata", "risk_metrics"}:
        raise BackendError("Unknown CSV artifact key")
    # st.cache_data returns a caller-independent copy, so existing components
    # can safely manipulate their dataframes without corrupting the cache.
    return _artifact_frame_cached(api_base_url(), key, revision)


def artifact_json(key, *, revision=None):
    if key not in {"manifest", "model_metadata", "risk_metrics"}:
        raise BackendError("Unknown JSON artifact key")
    import json
    return json.loads(_artifact_get(key, revision))
