"""Phase 4: Build weekly features for the existing Thailand dengue forecast model.

Run from the project root:
    python scripts/build_ml_features.py

The dengue case inputs are OBSERVED or explicitly ESTIMATED, never silently zero-filled.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DENGUE_LAGS = (1, 2, 3, 4, 6, 8, 12)
WEATHER_LAGS = (1, 2, 3, 4, 6, 8)
DENGUE_WINDOWS = (2, 4, 8, 12)
WEATHER_WINDOWS = (2, 4, 8)
WEATHER_VARS = ("temperature", "rainfall", "humidity")

COMMON = ["week_sin", "week_cos", "month_sin", "month_cos",
          "reporting_days", "latitude", "longitude", "population"]
DENGUE = (["dengue_cases"] + [f"dengue_cases_lag_{n}" for n in DENGUE_LAGS]
          + [f"dengue_cases_rolling_mean_{n}" for n in DENGUE_WINDOWS])
WEATHER = (list(WEATHER_VARS)
           + [f"{name}_lag_{n}" for name in WEATHER_VARS for n in WEATHER_LAGS]
           + [f"{name}_rolling_mean_{n}" for name in WEATHER_VARS for n in WEATHER_WINDOWS]
           + [f"rainfall_rolling_sum_{n}" for n in WEATHER_WINDOWS])
FEATURES = COMMON + DENGUE + WEATHER + ["province"]
assert len(FEATURES) == 54


def path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def normalize_name(value):
    return "".join(c for c in str(value).lower() if c.isalnum())


def merge_completed_year_boundary(cases):
    """Combine a fully available Sun-Dec31 + Jan1-Sat pair into a 7-day model row.

    DDC raw inputs are never altered; the merge is confined to Phase 4 features.
    A partial pair is not merged. Each input must contain the same 77 provinces.
    """
    d = cases.copy()
    d["week_start"] = pd.to_datetime(d["week_start"], errors="raise")
    d["week_end"] = pd.to_datetime(d["week_end"], errors="raise")
    d["model_week_combined"] = False
    d["model_source_periods"] = d["week_start"].dt.strftime("%Y-%m-%d") + "|" + d["week_end"].dt.strftime("%Y-%m-%d")
    d["model_source_weeks"] = d["year"].astype(str) + ":" + d["week"].astype(str)
    periods = d[["week_start", "week_end"]].drop_duplicates()
    replacements = []
    remove_indices = []
    for first in periods.itertuples(index=False):
        a, b = first
        if b.month != 12 or b.day != 31 or a.dayofweek != 6 or (b-a).days >= 6:
            continue
        c = b + pd.Timedelta(days=1)
        matches = periods[periods["week_start"].eq(c)]
        if len(matches) != 1:
            continue
        end = matches["week_end"].iloc[0]
        if end.dayofweek != 5 or (end-c).days >= 6 or (end-a).days != 6:
            continue
        left = d[d["week_start"].eq(a) & d["week_end"].eq(b)].set_index("province_id", drop=False)
        right = d[d["week_start"].eq(c) & d["week_end"].eq(end)].set_index("province_id", drop=False)
        if (len(left) != 77 or len(right) != 77 or not left.index.is_unique or
                not right.index.is_unique or set(left.index) != set(right.index)):
            raise ValueError("Cannot combine year-boundary reporting weeks without 77 matching provinces")
        len_left, len_right = (b-a).days+1, (end-c).days+1
        for pid in left.index:
            x, y = left.loc[pid], right.loc[pid]
            if str(x["province_en"]) != str(y["province_en"]) or int(x["health_region"]) != int(y["health_region"]):
                raise ValueError(f"Year-boundary province/region mismatch: {pid}")
            if not all(str(q).strip().lower() in ("true", "1") for q in (x["complete_weather_week"],y["complete_weather_week"])):
                raise ValueError(f"Incomplete weather for year-boundary merge: {pid}")
            merged = x.copy()
            merged["week_start"], merged["week_end"] = a, end
            merged["cases_for_forecasting"] = int(x["cases_for_forecasting"]) + int(y["cases_for_forecasting"])
            merged["rainfall_total"] = float(x["rainfall_total"]) + float(y["rainfall_total"])
            for mean_col in ("temp_mean", "rh_mean"):
                merged[mean_col] = (float(x[mean_col])*len_left + float(y[mean_col])*len_right)/7
            merged["case_origin"] = ("estimated" if "estimated" in (x["case_origin"], y["case_origin"]) else "observed")
            # DDC original directly reported count must not be misrepresented as
            # a combined observation if either half was estimated.
            merged["dengue_cases"] = merged["cases_for_forecasting"] if merged["case_origin"] == "observed" else float("nan")
            merged["model_week_combined"] = True
            merged["model_source_periods"] = f"{a.date()}|{b.date()};{c.date()}|{end.date()}"
            merged["model_source_weeks"] = f"{x['year']}:{x['week']};{y['year']}:{y['week']}"
            merged["case_provenance"] = "year_boundary_sum_of_reported_and_estimated"
            replacements.append(merged)
        remove_indices.extend(d.index[d["week_start"].eq(a) & d["week_end"].eq(b)].tolist())
        remove_indices.extend(d.index[d["week_start"].eq(c) & d["week_end"].eq(end)].tolist())
        print(f"MODEL-WEEK MERGE: {a.date()}..{b.date()} + {c.date()}..{end.date()} => {a.date()}..{end.date()} (77 provinces)")
    if replacements:
        d = pd.concat([d.drop(index=remove_indices), pd.DataFrame(replacements)], ignore_index=True)
    return d


def build_features(cases, historical):
    required = {"province_en", "province_id", "year", "week", "week_start",
                "week_end", "cases_for_forecasting", "case_origin",
                "temp_mean", "rainfall_total", "rh_mean", "complete_weather_week"}
    if required - set(cases.columns):
        raise ValueError(f"Missing columns in Phase 3 file: {sorted(required - set(cases.columns))}")

    data = merge_completed_year_boundary(cases)
    data["week_start"] = pd.to_datetime(data["week_start"], errors="raise")
    data["week_end"] = pd.to_datetime(data["week_end"], errors="raise")
    data = data.sort_values(["province_id", "week_start"]).reset_index(drop=True)
    data["year"] = pd.to_numeric(data["year"], errors="raise").astype(int)
    data["week"] = pd.to_numeric(data["week"], errors="raise").astype(int)

    if data.duplicated(["province_id", "week_start"]).any():
        raise ValueError("Duplicate province-week records")
    if not data["case_origin"].isin(["observed", "estimated"]).all():
        raise ValueError("Invalid case_origin: expected observed or estimated")
    if ((data["week_end"] < data["week_start"]) |
            (data["week_end"] - data["week_start"] > pd.Timedelta(days=6))).any():
        raise ValueError("Invalid week start/end dates")

    if "dengue_cases" in data.columns:
        observed = data["case_origin"].eq("observed")
        original = pd.to_numeric(data.loc[observed, "dengue_cases"], errors="coerce")
        actual = pd.to_numeric(data.loc[observed, "cases_for_forecasting"], errors="coerce")
        if original.isna().any() or not np.array_equal(original.to_numpy(dtype=float), actual.to_numpy(dtype=float)):
            raise ValueError("Observed dengue counts do not match the original DDC values")
    data["dengue_cases"] = pd.to_numeric(data["cases_for_forecasting"], errors="coerce")
    if data["dengue_cases"].isna().any() or (data["dengue_cases"] < 0).any():
        raise ValueError("Dengue values must be complete and nonnegative")
    if (data["dengue_cases"] % 1 != 0).any():
        raise ValueError("Original dengue counts must be whole numbers")

    # Keep actual reported counts intact. Model inputs represent an equivalent
    # seven-day count, which allows short DDC reporting weeks in lag/rolling
    # features. This assumes an approximately constant daily rate within each
    # partial week; the 7-day-trained model has NOT been revalidated on this.
    data["actual_reporting_days"] = (
        data["week_end"] - data["week_start"]).dt.days + 1
    if not data["actual_reporting_days"].between(1, 7).all():
        raise ValueError("DDC reporting periods must contain 1 to 7 days")
    data["dengue_cases_reported"] = data["dengue_cases"].copy()
    data["duration_adjustment_factor"] = 7.0 / data["actual_reporting_days"]
    data["dengue_cases"] = (data["dengue_cases_reported"] *
                              data["duration_adjustment_factor"])
    data["temperature"] = pd.to_numeric(data["temp_mean"], errors="coerce")
    data["rainfall"] = (pd.to_numeric(data["rainfall_total"], errors="coerce") *
                        data["duration_adjustment_factor"])
    data["humidity"] = pd.to_numeric(data["rh_mean"], errors="coerce")

    weather_ok = data["complete_weather_week"].astype(str).str.lower().isin(["true", "1"])
    if (~weather_ok).any() or data[list(WEATHER_VARS)].isna().any().any():
        raise ValueError("Missing/incomplete weekly weather. Finish Phase 2 first")

    # Historical model geography comes from original observed training records.
    reference_cols = ["province", "latitude", "longitude", "population"]
    if set(reference_cols) - set(historical.columns):
        raise ValueError(f"Historical CSV missing {sorted(set(reference_cols) - set(historical.columns))}")
    reference = historical[reference_cols].copy()
    reference["province_key"] = reference["province"].map(normalize_name)
    # Last historical row has the most recent population for each province.
    if "week_start" in historical.columns:
        reference["historical_week"] = pd.to_datetime(historical["week_start"])
        reference = reference.sort_values("historical_week")
    reference = reference.drop_duplicates("province_key", keep="last")
    reference = reference.rename(columns={"province": "historical_province"})
    data["province_key"] = data["province_en"].map(normalize_name)
    data = data.merge(reference[["province_key", "historical_province", "latitude",
                                 "longitude", "population"]],
                      on="province_key", how="left", validate="many_to_one",
                      suffixes=("", "_history"))
    if data["historical_province"].isna().any():
        missing = data.loc[data["historical_province"].isna(), "province_en"].unique().tolist()
        raise ValueError(f"Unmatched historical province names: {missing}")
    data["province"] = data["historical_province"]
    for col in ("latitude", "longitude", "population"):
        if col not in data.columns:
            data[col] = data[f"{col}_history"]
        else:
            data[col] = pd.to_numeric(data[col], errors="coerce")
            if f"{col}_history" in data.columns:
                data[col] = data[col].fillna(data[f"{col}_history"])
        data[col] = pd.to_numeric(data[col], errors="coerce")
        if data[col].isna().any():
            raise ValueError(f"Missing {col} values")

    # Same 52.1775-week period and month phase used by the original training CSV.
    data["week_sin"] = np.sin(2 * np.pi * (data["week"] - 1) / 52.1775)
    data["week_cos"] = np.cos(2 * np.pi * (data["week"] - 1) / 52.1775)
    month = data["week_start"].dt.month
    data["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    data["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    # The saved LightGBM was fitted with 7-day periods; maintain the exact
    # 54-feature schema and value 7 for the model's reporting_days predictor.
    # The actual duration is separately preserved in actual_reporting_days.
    data["reporting_days"] = 7

    group = data.groupby("province_id", sort=False)
    for n in DENGUE_LAGS:
        data[f"dengue_cases_lag_{n}"] = group["dengue_cases"].shift(n)
    for n in DENGUE_WINDOWS:
        data[f"dengue_cases_rolling_mean_{n}"] = (
            data.groupby("province_id")["dengue_cases"]
                .transform(lambda s: s.rolling(n, min_periods=n).mean()))
    for name in WEATHER_VARS:
        for n in WEATHER_LAGS:
            data[f"{name}_lag_{n}"] = group[name].shift(n)
        for n in WEATHER_WINDOWS:
            data[f"{name}_rolling_mean_{n}"] = (
                data.groupby("province_id")[name]
                    .transform(lambda s: s.rolling(n, min_periods=n).mean()))
    for n in WEATHER_WINDOWS:
        data[f"rainfall_rolling_sum_{n}"] = (
            data.groupby("province_id")["rainfall"]
                .transform(lambda s: s.rolling(n, min_periods=n).sum()))

    # No gaps may be treated as consecutive, even if row counts look sufficient.
    data["previous_period_contiguous"] = (
        (data["week_start"] - group["week_end"].shift(1)).dt.days.eq(1))
    for n in (4, 8, 12):
        # n preceding reporting periods + the current period must be contiguous.
        data[f"consecutive_history_{n}"] = (
            data.groupby("province_id")["previous_period_contiguous"]
                .transform(lambda s: s.rolling(n, min_periods=n).sum().eq(n)))

    # The 12-week history used by the main model must also have valid features.
    data["model_ready"] = (
        data["consecutive_history_12"]
        & data[FEATURES].notna().all(axis=1)
        & data["actual_reporting_days"].between(1, 7)
    )
    data["target_next_week_date"] = data["week_end"] + pd.Timedelta(days=1)

    data["week_start"] = data["week_start"].dt.strftime("%Y-%m-%d")
    data["week_end"] = data["week_end"].dt.strftime("%Y-%m-%d")
    data["target_next_week_date"] = data["target_next_week_date"].dt.strftime("%Y-%m-%d")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/thailand_cases_estimated.csv")
    parser.add_argument("--historical", default="data/thailand_dengue_nasa_features_FULL.csv")
    parser.add_argument("--output", default="data/processed/thailand_ml_features.csv")
    args = parser.parse_args()
    data = pd.read_csv(path(args.input), encoding="utf-8-sig", dtype={"province_id": str})
    historical = pd.read_csv(path(args.historical), encoding="utf-8-sig", low_memory=False)
    result = build_features(data, historical)
    out = path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    result.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(out)
    latest = result["week_end"].max()
    ready = result[(result["week_end"] == latest) & result["model_ready"]]
    print(f"Saved {len(result)} rows -> {out}")
    print(f"Latest completed week ends: {latest}")
    print(f"Model-ready provinces: {len(ready)}/77")
    if len(ready) != 77:
        print("WARNING: Do not forecast until 77 provinces are model-ready")
    else:
        print(f"Ready to forecast reporting week starting {ready['target_next_week_date'].iloc[0]}")


if __name__ == "__main__":
    main()
