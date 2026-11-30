# Replace the `metrics=None` line in your Model Performance section with:
# metrics = load_json(RISK_METRICS)
# if not isinstance(metrics, dict) or metrics.get('model') != 'LightGBM' or metrics.get('mode') != 'dengue_weather':
#     metrics = None
#
# This prevents any OLD XGBoost evaluation metrics from being displayed as LightGBM.
