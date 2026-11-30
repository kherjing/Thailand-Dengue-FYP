# Add the 77-province Thailand boundary file

The redesigned Overview and Risk Map use **real provincial polygons**. To avoid fabricating geographical boundaries, the dashboard requires one genuine ADM1 GeoJSON file.

1. Open the public boundary repository: https://github.com/DevelopedbyWill/thailand-canonical-admin-names
2. Navigate to `data/v1.0.0/thailand-adm1-polygons-v1.0.0.geojson` in the repository.
3. Select **Raw**, save the file, and rename it to `thailand_adm1.geojson`.
4. Place it at `FYP_Code/dashboard/assets/thailand_adm1.geojson`.
5. Rerun Streamlit (or select **Reload updated files**).

Raw-file URL (can be used in your browser):
https://raw.githubusercontent.com/DevelopedbyWill/thailand-canonical-admin-names/main/data/v1.0.0/thailand-adm1-polygons-v1.0.0.geojson

Reference: Reynolds (2026), *Thailand Canonical Administrative-Names Reference*, https://doi.org/10.5281/zenodo.20049930 . The source repository labels its data CC BY 4.0 and describes the polygons as derived from `mapthai` / OCHA COD boundaries. Keep attribution in the final FYP documentation.

The app checks that there are **77 distinct features**, and that each of the project's 77 province names maps one-to-one to a province polygon. If that validation fails, it shows a clear error instead of incorrectly colouring provinces or using fake coordinates.

The map colours on the **Overview** refer to *observed weekly incidence*, using illustration bands (0, >0–1, >1–5, >5–10, >10 cases/100k, plus missing). These are NOT official risk categories. The separate **Dengue Risk Map** uses research-defined P50/P75 categories for *next-week forecasts*.
