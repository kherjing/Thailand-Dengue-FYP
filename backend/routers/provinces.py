
from pathlib import Path
import pandas as pd

from fastapi import APIRouter, HTTPException

router = APIRouter(
    prefix="/api/provinces",
    tags=["Provinces"]
)

ROOT = Path(__file__).resolve().parents[2]

PROVINCE_FILE = (
    ROOT / "data" / "reference" / "thailand_provinces.csv"
)

def load_provinces():
    if not PROVINCE_FILE.exists():
        raise HTTPException(
            status_code=503,
            detail="Thailand province reference file not found"
        )

    try:
        df = pd.read_csv(
            PROVINCE_FILE,
            encoding="utf-8-sig",
            dtype={"province_id": str}
        )

        required = {
            "province_id",
            "province_en"
        }

        missing = required - set(df.columns)

        if missing:
            raise HTTPException(
                status_code=503,
                detail=f"Missing province columns: {sorted(missing)}"
            )

        df = df.dropna(
            subset=["province_id", "province_en"]
        )

        if len(df) != 77 or df["province_id"].duplicated().any():
            raise HTTPException(
                status_code=503,
                detail="Province reference must contain 77 unique provinces"
            )

        return df

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read province data: {exc}"
        )

@router.get("")
def get_all_provinces():
    df = load_provinces()

    return {
        "status": "success",
        "total_provinces": len(df),
        "data": df.sort_values(
            "province_en"
        ).where(
            pd.notna(df), None
        ).to_dict(orient="records")
    }

@router.get("/{province_id}")
def get_province(province_id: str):
    df = load_provinces()

    province = df[
        df["province_id"] == province_id
    ]

    if province.empty:
        raise HTTPException(
            status_code=404,
            detail="Province not found"
        )

    return province.where(
        pd.notna(province), None
    ).iloc[0].to_dict()