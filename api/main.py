"""
SmartRetail Intelligence — FastAPI Backend Server
====================================================
This is the API server that serves ML predictions to the dashboard
and any other client.

Endpoints:
- POST /predict/churn      → Predict if a customer will churn
- GET  /forecast/revenue    → Get revenue forecast for next N days
- GET  /recommend/{id}      → Get product recommendations for a customer
- GET  /health              → Check if the server is running

How to run:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Then open: http://localhost:8000/docs  (interactive API documentation)
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Import our Pydantic schemas
from api.schemas import (
    ChurnRequest, ChurnResponse,
    ForecastResponse, ForecastDataPoint,
    RecommendationResponse, ProductRecommendation,
    HealthResponse,
)

# Load environment variables
load_dotenv()

# ============================================
# INITIALIZE FASTAPI APP
# ============================================
app = FastAPI(
    title="SmartRetail Intelligence API",
    description="E-Commerce Analytics Platform with Churn Prediction, "
                "Sales Forecasting, and Product Recommendations",
    version="1.0.0",
    docs_url="/docs",    # Swagger UI at /docs
    redoc_url="/redoc",  # ReDoc at /redoc
)

# Allow cross-origin requests (so Streamlit can call this API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # In production, restrict this to your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# LOAD ML MODELS ON STARTUP
# ============================================
# These are global variables that hold our trained models.
# They're loaded once when the server starts, not on every request.
churn_model = None
forecast_model = None
reco_model = None
churn_predictions_df = None
forecast_df = None


def load_models():
    """
    Loads all saved ML model files from models/saved/.
    Called once when the server starts up.
    """
    global churn_model, forecast_model, reco_model
    global churn_predictions_df, forecast_df

    model_dir = os.path.join("models", "saved")

    # Load Churn Model
    churn_path = os.path.join(model_dir, "churn_model.pkl")
    if os.path.exists(churn_path):
        churn_model = joblib.load(churn_path)
        print("✅ Churn model loaded")
    else:
        print("⚠️  Churn model not found — run 'python models/train_churn.py' first")

    # Load Churn Predictions CSV (pre-computed for all customers)
    churn_csv_path = os.path.join(model_dir, "churn_predictions.csv")
    if os.path.exists(churn_csv_path):
        churn_predictions_df = pd.read_csv(churn_csv_path)
        print(f"✅ Churn predictions loaded ({len(churn_predictions_df):,} customers)")
    else:
        print("⚠️  Churn predictions CSV not found")

    # Load Forecast Model
    forecast_path = os.path.join(model_dir, "forecast_model.pkl")
    if os.path.exists(forecast_path):
        forecast_model = joblib.load(forecast_path)
        print("✅ Forecast model loaded")
    else:
        print("⚠️  Forecast model not found — run 'python models/train_forecast.py' first")

    # Load Forecast CSV (pre-computed)
    forecast_csv_path = os.path.join(model_dir, "revenue_forecast.csv")
    if os.path.exists(forecast_csv_path):
        forecast_df = pd.read_csv(forecast_csv_path)
        forecast_df["date"] = pd.to_datetime(forecast_df["date"])
        print(f"✅ Forecast data loaded ({len(forecast_df)} days)")
    else:
        print("⚠️  Forecast CSV not found")

    # Load Recommendation Model
    reco_path = os.path.join(model_dir, "reco_model.pkl")
    if os.path.exists(reco_path):
        reco_model = joblib.load(reco_path)
        print("✅ Recommendation model loaded")
    else:
        print("⚠️  Recommendation model not found — run 'python models/train_recommendations.py' first")


# Load models when the server starts
@app.on_event("startup")
async def startup_event():
    """Runs when the FastAPI server starts — loads all ML models."""
    print("\n🚀 Starting SmartRetail Intelligence API...")
    load_models()
    print("\n📡 API is ready! Open http://localhost:8000/docs to test endpoints\n")


# ============================================
# ENDPOINT: Health Check
# ============================================
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Health check endpoint — returns the status of the API and which models are loaded.
    Use this to verify the server is running and models are available.
    """
    return HealthResponse(
        status="healthy",
        models_loaded={
            "churn_model": churn_model is not None,
            "forecast_model": forecast_model is not None,
            "recommendation_model": reco_model is not None,
        },
        version="1.0.0"
    )


# ============================================
# ENDPOINT: Churn Prediction
# ============================================
@app.post("/predict/churn", response_model=ChurnResponse, tags=["Predictions"])
async def predict_churn(request: ChurnRequest):
    """
    Predicts the churn probability for a given customer.
    
    - **customer_id**: The customer_unique_id from the database
    - Returns: churn probability (0-1) and risk level (Low/Medium/High)
    """
    if churn_predictions_df is None:
        raise HTTPException(
            status_code=503,
            detail="Churn model not loaded. Run 'python models/train_churn.py' first."
        )

    # Look up pre-computed prediction
    customer_data = churn_predictions_df[
        churn_predictions_df["customer_unique_id"] == request.customer_id
    ]

    if customer_data.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Customer '{request.customer_id}' not found in predictions. "
                   f"Available customers: {len(churn_predictions_df):,}"
        )

    row = customer_data.iloc[0]

    return ChurnResponse(
        customer_id=request.customer_id,
        churn_probability=round(float(row["churn_probability"]), 4),
        risk_level=str(row["risk_level"]),
    )


# ============================================
# ENDPOINT: Revenue Forecast
# ============================================
@app.get("/forecast/revenue", response_model=ForecastResponse, tags=["Predictions"])
async def get_forecast(
    days: int = Query(default=30, ge=1, le=365, description="Number of days to forecast")
):
    """
    Returns revenue forecast for the next N days.
    
    - **days**: Number of days to forecast (1-365, default: 30)
    - Returns: daily predicted revenue with confidence intervals
    """
    if forecast_df is None or forecast_model is None:
        raise HTTPException(
            status_code=503,
            detail="Forecast model not loaded. Run 'python models/train_forecast.py' first."
        )

    # Get the Prophet model
    prophet_model = forecast_model["model"]
    last_date = pd.to_datetime(forecast_model["last_training_date"])

    # Generate forecast for requested number of days
    future = prophet_model.make_future_dataframe(periods=days)
    prediction = prophet_model.predict(future)

    # Filter to only future dates (after training data ends)
    future_predictions = prediction[prediction["ds"] > last_date].head(days)

    # Build response
    data_points = []
    for _, row in future_predictions.iterrows():
        data_points.append(ForecastDataPoint(
            date=row["ds"].strftime("%Y-%m-%d"),
            predicted_revenue=round(float(max(0, row["yhat"])), 2),
            lower_bound=round(float(max(0, row["yhat_lower"])), 2),
            upper_bound=round(float(max(0, row["yhat_upper"])), 2),
        ))

    total_revenue = sum(dp.predicted_revenue for dp in data_points)

    return ForecastResponse(
        forecast_days=len(data_points),
        total_predicted_revenue=round(total_revenue, 2),
        data=data_points,
    )


# ============================================
# ENDPOINT: Product Recommendations
# ============================================
@app.get("/recommend/{customer_id}", response_model=RecommendationResponse, tags=["Predictions"])
async def get_recommendations(customer_id: str):
    """
    Returns top 5 product recommendations for a customer.
    
    - **customer_id**: The customer_unique_id from the database
    - Returns: list of recommended products with categories and scores
    """
    if reco_model is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation model not loaded. Run 'python models/train_recommendations.py' first."
        )

    item_sim = reco_model["item_similarity"]
    product_to_idx = reco_model["product_to_idx"]
    idx_to_product = reco_model["idx_to_product"]
    product_categories = reco_model["product_categories"]
    customer_products = reco_model["customer_products"]

    if customer_id not in customer_products:
        raise HTTPException(
            status_code=404,
            detail=f"Customer '{customer_id}' not found in purchase history. "
                   f"Available customers: {len(customer_products):,}"
        )

    # Get customer's purchased products
    purchased = customer_products[customer_id]
    purchased_indices = [
        product_to_idx[pid] for pid in purchased if pid in product_to_idx
    ]

    if not purchased_indices:
        return RecommendationResponse(
            customer_id=customer_id,
            recommendations=[],
            total_recommendations=0,
        )

    # Calculate similarity scores
    similarity_scores = np.mean(item_sim[purchased_indices], axis=0)

    # Zero out already-purchased products
    for idx in purchased_indices:
        similarity_scores[idx] = -1

    # Get top 5
    top_indices = np.argsort(similarity_scores)[-5:][::-1]

    recommendations = []
    for idx in top_indices:
        if similarity_scores[idx] <= 0:
            continue

        product_id = idx_to_product[idx]
        category = product_categories.get(product_id, "unknown")
        score = float(similarity_scores[idx])

        # Normalize score to 0-1 range
        score = min(1.0, max(0.0, score))

        recommendations.append(ProductRecommendation(
            product_id=product_id,
            category=category,
            similarity_score=round(score, 4),
        ))

    return RecommendationResponse(
        customer_id=customer_id,
        recommendations=recommendations,
        total_recommendations=len(recommendations),
    )


# ============================================
# API ROOT — Welcome message
# ============================================
@app.get("/", tags=["System"])
async def root():
    """Welcome endpoint with links to documentation."""
    return {
        "message": "Welcome to SmartRetail Intelligence API",
        "docs": "http://localhost:8000/docs",
        "endpoints": {
            "health": "GET /health",
            "churn": "POST /predict/churn",
            "forecast": "GET /forecast/revenue?days=30",
            "recommend": "GET /recommend/{customer_id}"
        }
    }
