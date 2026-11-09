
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

    model = bundle["model"]
    features = bundle["features"]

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

    # 8. Identify missing dengue cases
    if not df["case_status"].isin(
        ["observed", "unobserved_top5"]
    ).all():
        raise ValueError("Unexpected case_status found")

    missing = df["case_status"] == "unobserved_top5"

    missing_features = [
        col for col in features if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    X = df.loc[missing, features].copy()

    if X.isna().any().any():
        bad_columns = X.columns[X.isna().any()].tolist()
        raise ValueError(
            f"Missing feature values: {bad_columns}"
        )

    # Check which missing cases have a complete Top-5 ranking
    has_top5 = df["region_top5_count"].eq(5)

    # Warn when the ranking cannot be used as an upper bound
    uncapped = missing & ~has_top5

    if uncapped.any():
        print(
            "Warning:",
            uncapped.sum(),
            "missing cases have fewer than 5 visible regional records."
        )
        print("These estimates will not use a Top-5 upper limit.")

    # 9. Predict missing dengue cases
    df["estimated_dengue_cases"] = np.nan

    if len(X) > 0:

        # Predict missing dengue cases
        predictions = np.expm1(model.predict(X))
        predictions = np.maximum(predictions, 0)

        # Regional Top-5 information
        limits = df.loc[missing, "region_top5_min"].to_numpy()
        counts = df.loc[missing, "region_top5_count"].to_numpy()

        # Apply Top-5 upper bound only when five provinces are observed
        valid_top5 = counts == 5

        predictions[valid_top5] = np.minimum(
            predictions[valid_top5],
            limits[valid_top5]
        )

        # If fifth-ranked province has 0 cases,
        # all unlisted provinces must also have 0 cases
        zero_regions = valid_top5 & (limits == 0)
        predictions[zero_regions] = 0

        predictions = np.rint(predictions)

        df.loc[missing, "estimated_dengue_cases"] = predictions

    # 10. Combine original and estimated cases
    df["cases_for_forecasting"] = df["dengue_cases"]

    df.loc[missing, "cases_for_forecasting"] = df.loc[
        missing, "estimated_dengue_cases"
    ]

    df["case_origin"] = np.where(
        missing, "estimated", "observed"
    )

    df["estimation_model"] = np.where(
        missing, bundle.get("model_name", "RandomForest"), ""
    )

    # 11. Validate results
    if df["cases_for_forecasting"].isna().any():
        raise ValueError("Some dengue cases remain missing")

    if (df["cases_for_forecasting"] < 0).any():
        raise ValueError("Negative dengue cases detected")

    if not df.loc[~missing, "cases_for_forecasting"].equals(
        df.loc[~missing, "dengue_cases"]
    ):
        raise ValueError("Original observed cases were modified")

    # 12. Save output
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    print("\nPHASE 3 COMPLETE")
    print("Total rows:", len(df))
    print("Observed cases:", (~missing).sum())
    print("Estimated cases:", missing.sum())
    print("Missing values:", df["cases_for_forecasting"].isna().sum())
    print("\nEstimated cases summary:")
    print(df.loc[missing, "estimated_dengue_cases"].describe())
    print("\nSaved:", OUTPUT)
    print("Note: Estimates are not verified surveillance observations.")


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
