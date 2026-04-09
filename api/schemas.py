"""
SmartRetail Intelligence — API Request/Response Schemas
========================================================
This file defines "schemas" using Pydantic — they describe the exact
shape of data that goes INTO and comes OUT OF our API endpoints.

Why schemas?
- They validate incoming data automatically (wrong type = error)
- They generate API documentation for free
- They make the code self-documenting

How Pydantic works:
- You define a class with fields and types
- Pydantic auto-validates data against those types
- If someone sends bad data, they get a clear error message
"""

from pydantic import BaseModel, Field
from typing import List, Optional


# ============================================
# CHURN PREDICTION SCHEMAS
# ============================================

class ChurnRequest(BaseModel):
    """
    Request body for the churn prediction endpoint.
    The client sends a customer_id, and we return their churn risk.
    """
    customer_id: str = Field(
        ...,
        description="Unique customer identifier (customer_unique_id from the database)",
        examples=["customer_abc123"]
    )


class ChurnResponse(BaseModel):
    """
    Response from the churn prediction endpoint.
    Returns the probability of churn (0 to 1) and a risk level label.
    """
    customer_id: str = Field(description="The customer ID that was queried")
    churn_probability: float = Field(
        description="Probability of churn (0.0 = definitely staying, 1.0 = definitely leaving)",
        ge=0.0, le=1.0
    )
    risk_level: str = Field(
        description="Human-readable risk level: Low, Medium, or High"
    )
    features: Optional[dict] = Field(
        default=None,
        description="Customer features used for prediction (optional)"
    )


# ============================================
# SALES FORECAST SCHEMAS
# ============================================

class ForecastDataPoint(BaseModel):
    """A single data point in the forecast time series."""
    date: str = Field(description="Date in YYYY-MM-DD format")
    predicted_revenue: float = Field(description="Predicted revenue for this date")
    lower_bound: float = Field(description="Lower bound of 95% confidence interval")
    upper_bound: float = Field(description="Upper bound of 95% confidence interval")


class ForecastResponse(BaseModel):
    """
    Response from the sales forecast endpoint.
    Returns a list of predicted daily revenues for the requested time period.
    """
    forecast_days: int = Field(description="Number of days forecasted")
    total_predicted_revenue: float = Field(description="Sum of predicted revenue over forecast period")
    data: List[ForecastDataPoint] = Field(description="Daily forecast data points")


# ============================================
# RECOMMENDATION SCHEMAS
# ============================================

class ProductRecommendation(BaseModel):
    """A single product recommendation."""
    product_id: str = Field(description="Unique product identifier")
    category: str = Field(description="Product category name (in English)")
    similarity_score: float = Field(
        description="How relevant this product is (0 to 1, higher = more relevant)",
        ge=0.0, le=1.0
    )


class RecommendationResponse(BaseModel):
    """
    Response from the recommendation endpoint.
    Returns a list of recommended products for the customer.
    """
    customer_id: str = Field(description="The customer ID that was queried")
    recommendations: List[ProductRecommendation] = Field(
        description="List of recommended products, sorted by relevance"
    )
    total_recommendations: int = Field(description="Number of recommendations returned")


# ============================================
# HEALTH CHECK SCHEMA
# ============================================

class HealthResponse(BaseModel):
    """Response from the health check endpoint."""
    status: str = Field(description="Service status: 'healthy' or 'unhealthy'")
    models_loaded: dict = Field(
        description="Which ML models are loaded and ready"
    )
    version: str = Field(default="1.0.0", description="API version")
