
import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

HISTORICAL = ROOT / "data/thailand_dengue_nasa_features_FULL.csv"
MERGED = ROOT / "data/processed/thailand_merged_raw.csv"
MODEL = ROOT / "models/imputation/selected_model.joblib"
OUTPUT = ROOT / "data/processed/thailand_cases_estimated.csv"


def clean_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def estimate_missing_cases():
    # 1. Load files
    historical = pd.read_csv(HISTORICAL)
    merged = pd.read_csv(MERGED)
    bundle = joblib.load(MODEL)

    # This is an independent missing-case imputation estimator, NOT the
    # LightGBM next-week forecasting model. Never interchange the joblib files.
    if not isinstance(bundle, dict) or not {"model", "features", "province_code_to_number"}.issubset(bundle):
        raise ValueError(
            "Incorrect imputation model bundle. Expected models/imputation/selected_model.joblib; "
            "do not point this script to artifacts_fyp/five_ml_model_training/selected_model.joblib"
        )
    model = bundle["model"]
    features = bundle["features"]
    if not hasattr(model, "predict"):
        raise ValueError("Imputation model does not implement predict()")

    # 2. Prepare province information
    historical["province_key"] = historical["province"].map(clean_name)

    reference = historical[
        [
            "province_key",
            "province_code",
            "health_region",
            "population",
            "latitude",
            "longitude",
        ]
    ].drop_duplicates("province_key", keep="last")

    reference = reference.rename(columns={
        "health_region": "historical_health_region",
        "latitude": "historical_latitude",
        "longitude": "historical_longitude",
    })

    merged["province_key"] = merged["province_en"].map(clean_name)
    merged["week_start"] = pd.to_datetime(merged["week_start"])

    df = merged.merge(
        reference,
        on="province_key",
        how="left",
        validate="many_to_one",
    )

    df["latitude"] = df["historical_latitude"]
    df["longitude"] = df["historical_longitude"]
    if df["province_code"].isna().any():
        missing = df.loc[
            df["province_code"].isna(), "province_en"
        ].unique()
        raise ValueError(f"Unmatched provinces: {missing.tolist()}")

    # 3. Check health regions
    df["health_region"] = pd.to_numeric(df["health_region"])

    mismatch = df["health_region"] != df["historical_health_region"]

    if mismatch.any():
        provinces = df.loc[mismatch, "province_en"].unique()
        raise ValueError(
            f"Health region mismatch: {provinces.tolist()}"
        )

    # 4. Prepare weather features
    df["temperature"] = pd.to_numeric(df["temp_mean"])
    df["rainfall"] = pd.to_numeric(df["rainfall_total"])
    df["humidity"] = pd.to_numeric(df["rh_mean"])

    # 5. Prepare seasonal features
    week = df["week_start"].dt.isocalendar().week.astype(int)

    df["week_sin"] = np.sin(2 * np.pi * week / 52.18)
    df["week_cos"] = np.cos(2 * np.pi * week / 52.18)

    # 6. Province encoding used during model training
    province_mapping = bundle["province_code_to_number"]

    df["province_code_num"] = df["province_code"].map(
        province_mapping
    )

    if df["province_code_num"].isna().any():
        raise ValueError("Missing province codes in model mapping")

    # 7. Calculate regional Top-5 features
    df["dengue_cases"] = pd.to_numeric(
        df["dengue_cases"], errors="coerce"
    )

    observed = df[df["case_status"] == "observed"].copy()

    if observed["dengue_cases"].isna().any():
        raise ValueError("Observed dengue cases contain missing values")

    regional = (
        observed.groupby(["week_start", "health_region"])["dengue_cases"]
        .agg(
            region_top5_min="min",
            region_top5_mean="mean",
            region_top5_sum="sum",
            region_top5_count="size",
        )
        .reset_index()
    )

    df = df.merge(
        regional,
        on=["week_start", "health_region"],
        how="left",
        validate="many_to_one",
    )

    # 8. Classify original DDC observations and unlisted Top-5 provinces.
    if not df["case_status"].isin(["observed", "unobserved_top5"]).all():
        raise ValueError("Unexpected case_status found")

    direct_observed = df["case_status"].eq("observed")
    originally_unlisted = df["case_status"].eq("unobserved_top5")

    # A complete Top-5 listing with a last-place count of zero logically
    # determines zero cases for every unlisted province in THAT region/week.
    # This assumes DDC ranks the full region by case counts in descending order.
    # Never apply the rule to fewer than five observed ranking entries.
    if observed.duplicated(["week_start", "health_region", "province_id"]).any():
        raise ValueError("Duplicate directly reported provinces in a region/week")
    if observed["dengue_cases"].lt(0).any():
        raise ValueError("Negative DDC observed counts")

    has_complete_top5 = df["region_top5_count"].eq(5)
    inferred_zero = (originally_unlisted & has_complete_top5
                     & df["region_top5_min"].eq(0))
    model_missing = originally_unlisted & ~inferred_zero

    # Preserve the original capture/provenance separately from analytic status:
    # the user treats deterministically known zero cases as observed,
    # but they were NOT separately listed by DDC in the downloaded Top-5.
    df["case_provenance"] = np.select(
        [direct_observed, inferred_zero, model_missing],
        ["ddc_direct", "inferred_zero_top5", "model_estimated"],
        default="unknown",
    )
    df["ddc_directly_reported"] = direct_observed

    # Set ALL count fields consistently, so downstream checks requiring
    # case_status='observed' -> dengue_cases is non-null still pass.
    df.loc[inferred_zero, "dengue_cases"] = 0
    df.loc[inferred_zero, "case_status"] = "observed"

    # Only genuinely unknown cases should be predicted by the imputation model.
    missing_features = [col for col in features if col not in df.columns]
    if missing_features:
        raise ValueError(f"Missing model features: {missing_features}")

    X = df.loc[model_missing, features].copy()
    if X.isna().any().any():
        bad_columns = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Missing feature values: {bad_columns}")

    uncapped = model_missing & ~has_complete_top5
    if uncapped.any():
        print("Warning:", int(uncapped.sum()),
              "unknown cases have fewer than 5 reported regional records.")
        print("These model estimates will not use a Top-5 upper limit.")

    # 9. Predict ONLY remaining unlisted provinces without a known zero.
    df["estimated_dengue_cases"] = np.nan
    if len(X) > 0:
        predictions = np.expm1(model.predict(X))
        predictions = np.maximum(predictions, 0)

        limits = df.loc[model_missing, "region_top5_min"].to_numpy()
        counts = df.loc[model_missing, "region_top5_count"].to_numpy()
        valid_top5 = counts == 5
        predictions[valid_top5] = np.minimum(
            predictions[valid_top5], limits[valid_top5]
        )
        predictions = np.rint(predictions)
        df.loc[model_missing, "estimated_dengue_cases"] = predictions

    # 10. Combine reported + deterministic zeros + model-estimated counts.
    df["cases_for_forecasting"] = df["dengue_cases"]
    df.loc[model_missing, "cases_for_forecasting"] = df.loc[
        model_missing, "estimated_dengue_cases"
    ]
    df["case_origin"] = np.where(model_missing, "estimated", "observed")
    df["estimation_model"] = np.where(
        model_missing, bundle.get("model_name", "RandomForest"), ""
    )

    # 11. Validate results and preserve original DDC data.
    if df["cases_for_forecasting"].isna().any():
        raise ValueError("Some dengue cases remain missing")
    if (df["cases_for_forecasting"] < 0).any():
        raise ValueError("Negative dengue cases detected")
    if not df.loc[direct_observed, "cases_for_forecasting"].equals(
        df.loc[direct_observed, "dengue_cases"]
    ):
        raise ValueError("Original directly reported cases were modified")
    if not (df.loc[inferred_zero, "dengue_cases"].eq(0).all()
            and df.loc[inferred_zero, "case_status"].eq("observed").all()
            and df.loc[inferred_zero, "case_origin"].eq("observed").all()
            and df.loc[inferred_zero, "cases_for_forecasting"].eq(0).all()
            and df.loc[inferred_zero, "estimated_dengue_cases"].isna().all()):
        raise ValueError("Top-5 inferred zero records were not marked consistently")
    if not df.loc[model_missing, "case_origin"].eq("estimated").all():
        raise ValueError("Unknown provincial cases must remain model-estimated")

    # 12. Save output
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    print("\nPHASE 3 COMPLETE")
    print("Total rows:", len(df))
    print("Directly observed DDC cases:", int(direct_observed.sum()))
    print("Top-5 inferred zero cases (recorded as observed):", int(inferred_zero.sum()))
    print("Total observed-status cases:", int((~model_missing).sum()))
    print("Model-estimated cases:", int(model_missing.sum()))
    print("Missing values:", df["cases_for_forecasting"].isna().sum())
    print("\nEstimated cases summary:")
    print(df.loc[model_missing, "estimated_dengue_cases"].describe())
    print("\nSaved:", OUTPUT)
    print("Note: case_provenance distinguishes DDC-direct, Top-5 inferred zero, and model estimates.")
    print("Top-5 inferred zeros have observed status but are not separately DDC-reported.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["estimate"],
        help="Estimate missing DDC dengue cases",
    )

    args = parser.parse_args()

    if args.command == "estimate":
        estimate_missing_cases()


if __name__ == "__main__":
    main()
