
"""Phase 2: Validate Thailand dengue and weather data."""

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def report(df, ref):
    errors = []
    warnings = []

    p = df.copy()

    p["week_start"] = pd.to_datetime(p["week_start"])
    p["week_end"] = pd.to_datetime(p["week_end"])
    p["year"] = pd.to_numeric(p["year"]).astype(int)
    p["week"] = pd.to_numeric(p["week"]).astype(int)

    # 1. Check duplicate province-week records
    if p.duplicated(["week_start", "province_id"]).any():
        errors.append("Duplicate province-weeks")

    # 2. Validate reporting week boundaries
    normal_week = (
        (p["week_start"].dt.dayofweek == 6)
        & (p["week_end"].dt.dayofweek == 5)
        & ((p["week_end"] - p["week_start"]).dt.days == 6)
    )

    january_first = pd.to_datetime(
        p["year"].astype(str) + "-01-01"
    )

    first_saturday = january_first + pd.to_timedelta(
        (5 - january_first.dt.dayofweek) % 7,
        unit="D"
    )

    partial_week1 = (
        (p["week"] == 1)
        & (p["week_start"] == january_first)
        & (p["week_end"] == first_saturday)
    )

    if not (normal_week | partial_week1).all():
        errors.append("Invalid week boundaries")

    # 3. Check province reference
    if (~p["province_id"].isin(ref["province_id"])).any():
        errors.append("Unknown provinces")

    # 4. Check case status
    observed = p["case_status"] == "observed"

    if (observed != p["dengue_cases"].notna()).any():
        errors.append("Incorrect case-status flag")

    # 5. Validate observed dengue counts
    cases = p["dengue_cases"].dropna()

    if ((cases < 0) | (cases % 1 != 0)).any():
        errors.append("Negative or noninteger dengue counts")

    # 6. Check health region coverage
    coverage = p.groupby(
        ["year", "week", "week_start", "week_end", "health_region"],
        as_index=False
    ).agg(
        provinces_total=("province_id", "nunique"),
        observed=("dengue_cases", "count"),
        weather_complete=("complete_weather_week", "sum")
    )

    expected = (
        ref.groupby("health_region")
        .size()
        .rename("expected_provinces")
        .reset_index()
    )

    coverage = coverage.merge(
        expected,
        on="health_region",
        validate="many_to_one"
    )

    coverage["unobserved"] = (
        coverage["provinces_total"] - coverage["observed"]
    )

    if (
        coverage["provinces_total"] != coverage["expected_provinces"]
    ).any():
        errors.append("Incorrect province coverage in region-week")

    if (coverage.groupby("week_start").size() != 13).any():
        errors.append("Missing health region in reporting week")

    if (coverage["observed"] > coverage["provinces_total"]).any():
        errors.append("Observed count exceeds province count")

    # 7. Check weather completeness
    weather_complete = (
        p["complete_weather_week"]
        .fillna(False)
        .astype(bool)
    )

    if (~weather_complete).any():
        warnings.append(
            "Some weather weeks incomplete: "
            "do not use partial weather in inference"
        )

    # 8. Report missing dengue cases
    if (coverage["unobserved"] > 0).any():
        warnings.append(
            "Unlisted DDC provinces are unknown, not zero"
        )

    missing = p.loc[
        p["case_status"] == "unobserved_top5",
        [
            "year",
            "week",
            "week_start",
            "health_region",
            "province_id",
            "province_en",
            "province_th"
        ]
    ].copy()

    # 9. Validation summary
    summary = {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "weeks": int(p["week_start"].nunique()),
        "province_week_rows": int(len(p)),
        "observed_case_rows": int(p["dengue_cases"].notna().sum()),
        "unobserved_case_rows": int(p["dengue_cases"].isna().sum()),
        "complete_weather_rows": int(weather_complete.sum()),
        "incomplete_weather_rows": int((~weather_complete).sum())
    }

    return summary, coverage, missing


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/processed/thailand_merged_raw.csv"
    )

    parser.add_argument(
        "--reference",
        default="data/reference/thailand_provinces.csv"
    )

    parser.add_argument(
        "--outdir",
        default="data/reports"
    )

    args = parser.parse_args()

    df = pd.read_csv(
        resolve(args.input),
        encoding="utf-8-sig",
        dtype={"province_id": str}
    )

    reference = pd.read_csv(
        resolve(args.reference),
        encoding="utf-8-sig",
        dtype={"province_id": str}
    )

    summary, coverage, missing = report(df, reference)

    output = resolve(args.outdir)
    output.mkdir(parents=True, exist_ok=True)

    coverage.to_csv(
        output / "health_region_week_coverage.csv",
        index=False,
        encoding="utf-8-sig"
    )

    missing.to_csv(
        output / "missing_province_weeks.csv",
        index=False,
        encoding="utf-8-sig"
    )

    (output / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Reports:", output)

    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
