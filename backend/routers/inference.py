"""FastAPI router: saved LightGBM next-week case inference.
Copy to FYP_Code/backend/routers/inference.py.
Model and metadata must be present at artifacts_fyp/five_ml_model_training/.
"""
from functools import lru_cache
from pathlib import Path
import json
import math

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from backend import github_source as source

router = APIRouter(prefix="/api/model", tags=["LightGBM Inference"])
ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "artifacts_fyp" / "five_ml_model_training"
MODEL_FILE = ARTIFACT_DIR / "selected_model.joblib"
METADATA_FILE = ARTIFACT_DIR / "selected_model_metadata.json"
RISK_FILE = ROOT / "data" / "processed" / "thailand_next_week_risk.csv"


def province_key(value: str) -> str:
    """Match the same normalized English province names as the risk pipeline."""
    return "".join(ch for ch in str(value).casefold() if ch.isalnum())


def risk_reference_for_province(province_name: str) -> dict:
    """Read historical P50/P75 and population from validated Phase 6 output.

    The output is refreshed by scripts/classify_dengue_risk.py and uses
    historical incidence calibration through 2024; no recalibration here.
    """
    snap = source.current_snapshot()
    risk = source.csv("data/processed/thailand_next_week_risk.csv", snap,
                      dtype={"province_id": str})
    validated_manifest = source.manifest(snap, required=(snap["mode"] == "github"))
    source.assert_validated_forecast(snap, risk, published_manifest=validated_manifest)
    required = {
        "province_en", "low_cutoff_per_100k", "high_cutoff_per_100k",
        "population_denominator", "calibration_end_year",
    }
    missing = sorted(required - set(risk.columns))
    if missing:
        raise HTTPException(status_code=503, detail=f"Risk reference missing fields: {missing}")
    if len(risk) != 77 or risk["province_en"].map(province_key).duplicated().any():
        raise HTTPException(status_code=503, detail="Risk reference must have 77 unique provinces")
    matching = risk.loc[risk["province_en"].map(province_key) == province_key(province_name)]
    if len(matching) != 1:
        raise HTTPException(status_code=422, detail=f"Province {province_name!r} is not found in risk reference")
    ref = matching.iloc[0]
    try:
        p50 = float(ref["low_cutoff_per_100k"])
        p75 = float(ref["high_cutoff_per_100k"])
        population = float(ref["population_denominator"])
        end_year = int(ref["calibration_end_year"])
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=503, detail="Risk reference has invalid numeric fields") from exc
    if not all(math.isfinite(v) for v in (p50, p75, population)) or population <= 0 or p50 < 0 or p50 > p75 or end_year != 2024:
        raise HTTPException(status_code=503, detail="Invalid risk thresholds, denominator or calibration year")
    return {
        "province_en": str(ref["province_en"]),
        "p50": p50,
        "p75": p75,
        "population_denominator": population,
        "calibration_end_year": end_year,
        "population_year": int(ref["population_year"]) if "population_year" in ref and pd.notna(ref["population_year"]) else None,
    }


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, float | str] = Field(
        ...,
        description="All 54 raw predictors, as named in GET /api/model/schema"
    )

@lru_cache(maxsize=1)
def load_model():
    if not MODEL_FILE.is_file() or not METADATA_FILE.is_file():
        raise RuntimeError("Selected model or metadata file does not exist")
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    columns = metadata.get("feature_columns")
    if (metadata.get("selected_model") != "LightGBM" or
        metadata.get("mode") != "dengue_weather" or
        not isinstance(columns, list) or len(columns) != 54 or
        len(set(columns)) != len(columns) or "province" not in columns):
        raise RuntimeError("Unexpected selected model metadata or 54-feature schema")
    pipeline = joblib.load(MODEL_FILE)  # Only load your own trusted joblib file.
    if not hasattr(pipeline, "predict"):
        raise RuntimeError("Model artifact does not implement predict")
    if hasattr(pipeline, "feature_names_in_"):
        model_columns = list(pipeline.feature_names_in_)
        if model_columns != columns:
            raise RuntimeError("Model's input columns differ from metadata")
    return pipeline, metadata, columns

def artifacts():
    try:
        return load_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model is unavailable: {exc}") from exc

@router.get("/schema")
def model_schema():
    _, metadata, columns = artifacts()
    return {
        "status": "success",
        "model": metadata["selected_model"],
        "mode": metadata["mode"],
        "target": metadata.get("target"),
        "feature_count": len(columns),
        "feature_columns": columns,
        "text_feature": "province",
        "output_unit": "predicted dengue cases for the next week",
    }

@router.post("/predict")
def predict_next_week(request: PredictRequest):
    pipeline, metadata, columns = artifacts()
    supplied = request.features
    missing = [c for c in columns if c not in supplied]
    extra = sorted(set(supplied) - set(columns))
    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={"missing_features": missing, "unknown_features": extra},
        )
    row = {}
    for name in columns:
        value = supplied[name]
        if name == "province":
            if not isinstance(value, str) or not value.strip():
                raise HTTPException(status_code=422, detail="province must be a nonempty name used during training")
            row[name] = value.strip()
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise HTTPException(status_code=422, detail=f"{name} must be a finite numeric value")
            row[name] = float(value)
    if row["dengue_cases"] < 0 or row["population"] <= 0 or row["reporting_days"] <= 0:
        raise HTTPException(status_code=422, detail="Dengue cases must be nonnegative; population and reporting_days must be positive")
    frame = pd.DataFrame([row], columns=columns)
    try:
        raw = float(np.asarray(pipeline.predict(frame)).ravel()[0])
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model prediction failed: {exc}") from exc
    if not math.isfinite(raw):
        raise HTTPException(status_code=503, detail="Model returned a non-finite prediction")
    forecast = max(0.0, raw)
    predicted_cases_rounded = int(np.rint(forecast))

    # Match the published Phase 6 classification logic exactly:
    # incidence is calculated from rounded nonnegative cases, and the
    # denominator comes from the historical / official population reference.
    reference = risk_reference_for_province(row["province"])
    incidence = predicted_cases_rounded / reference["population_denominator"] * 100000
    category = (
        "Low" if incidence <= reference["p50"]
        else "Moderate" if incidence <= reference["p75"]
        else "High"
    )
    population_mismatch = not math.isclose(
        row["population"], reference["population_denominator"],
        rel_tol=1e-6, abs_tol=0.0,
    )

    return {
        "status": "success",
        "model": metadata["selected_model"],
        "province": reference["province_en"],
        "forecast_horizon": "next_week",
        "predicted_cases": round(forecast, 4),
        "predicted_cases_rounded": predicted_cases_rounded,
        "predicted_incidence_per_100k": round(incidence, 6),
        "risk_category": category,
        "low_cutoff_per_100k": round(reference["p50"], 6),
        "high_cutoff_per_100k": round(reference["p75"], 6),
        "population_denominator": reference["population_denominator"],
        "population_year": reference["population_year"],
        "calibration_end_year": reference["calibration_end_year"],
        "population_input_differs_from_risk_reference": population_mismatch,
        "risk_method": "Province-specific historical weekly incidence P50/P75",
        "risk_cutoffs_official": False,
        "note": "Study-defined relative risk, not an official DDC alert. Prediction is not saved. Verify feature week and risk-reference population before operational use.",
    }
