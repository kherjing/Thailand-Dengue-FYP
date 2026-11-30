from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime, timezone

# Import provinces router
from backend.routers import (
    provinces,
    ddc,
    forecast,
    analytics,
    inference,
    dashboard_data,
)

app = FastAPI(
    title="Thailand Dengue Forecasting API",
    description=(
        "Backend API for Thailand's provincial dengue "
        "surveillance, environmental insights and "
        "LightGBM forecasting dashboard."
    ),
    version="1.0.0"
)

app.include_router(provinces.router)
app.include_router(ddc.router)
app.include_router(forecast.router)
app.include_router(analytics.router)
app.include_router(inference.router)
app.include_router(dashboard_data.router)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {
        "application": "Thailand Dengue Forecasting API",
        "status": "running",
        "documentation": "/docs"
    }

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Thailand Dengue Forecasting Backend",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": "1.0.0"
    }