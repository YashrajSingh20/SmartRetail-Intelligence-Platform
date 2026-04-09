"""
SmartRetail Intelligence — Sales Forecasting Model
=====================================================
This script trains a Facebook Prophet model to forecast future daily revenue.

What it does:
1. Pulls daily revenue data from the database
2. Trains a Prophet time series model
3. Generates a 30-day forecast with confidence intervals
4. Saves the model and forecast results

What is Prophet?
- Prophet is built by Facebook (Meta) for time series forecasting
- It automatically handles trends, seasonality, and holidays
- Perfect for business metrics like daily revenue

How to run:
    python models/train_forecast.py
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
import joblib
from sqlalchemy import create_engine, text
from prophet import Prophet
from dotenv import load_dotenv

# Suppress Prophet's verbose output and other warnings
warnings.filterwarnings("ignore")

import cmdstanpy
cmdstanpy.set_cmdstan_path(r"C:\Users\bayas\.cmdstan\cmdstan-2.38.0")

# Load database credentials
load_dotenv()


def get_database_engine():
    """Creates a connection to the Supabase PostgreSQL database."""
    connection_string = (
        f"postgresql://{os.getenv('SUPABASE_USER', 'postgres')}:"
        f"{os.getenv('SUPABASE_PASSWORD')}"
        f"@{os.getenv('SUPABASE_HOST')}:{os.getenv('SUPABASE_PORT', '5432')}"
        f"/{os.getenv('SUPABASE_DB', 'postgres')}?sslmode=require"
    )
    try:
        engine = create_engine(connection_string)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("✅ Connected to database")
        return engine
    except Exception as error:
        print(f"❌ Database connection failed: {error}")
        sys.exit(1)


def get_daily_revenue(engine):
    """
    Queries the database to get daily revenue totals.
    Prophet requires a DataFrame with two columns:
    - ds: the date (datetime)
    - y: the value to forecast (daily revenue)
    """
    print("📊 Fetching daily revenue data...")

    query = """
    SELECT
        DATE(o.order_purchase_timestamp) AS ds,
        ROUND(SUM(p.payment_value)::numeric, 2) AS y
    FROM orders o
    JOIN order_payments p ON o.order_id = p.order_id
    WHERE o.order_status = 'delivered'
        AND o.order_purchase_timestamp IS NOT NULL
    GROUP BY DATE(o.order_purchase_timestamp)
    HAVING SUM(p.payment_value) > 0
    ORDER BY ds
    """

    with engine.connect() as conn:
        revenue_df = pd.read_sql(text(query), conn)

    # Convert to proper datetime
    revenue_df["ds"] = pd.to_datetime(revenue_df["ds"])
    revenue_df["y"] = revenue_df["y"].astype(float)

    # Remove any outlier days (e.g., days with suspiciously low revenue)
    # Keep only dates with at least some meaningful revenue
    min_date = revenue_df["ds"].min().strftime("%Y-%m-%d")
    max_date = revenue_df["ds"].max().strftime("%Y-%m-%d")

    print(f"   Date range: {min_date} to {max_date}")
    print(f"   Total days: {len(revenue_df)}")
    print(f"   Avg daily revenue: R$ {revenue_df['y'].mean():,.2f}")
    print(f"   Max daily revenue: R$ {revenue_df['y'].max():,.2f}")

    return revenue_df


def train_prophet_model(revenue_df, forecast_days=30):
    """
    Trains a Prophet model on the daily revenue data and generates a forecast.
    
    Parameters:
    - revenue_df: DataFrame with 'ds' and 'y' columns
    - forecast_days: how many days into the future to forecast (default: 30)
    
    Returns:
    - model: the trained Prophet model
    - forecast_df: DataFrame with predictions and confidence intervals
    """
    print(f"\n🤖 Training Prophet model...")
    print(f"   Forecast horizon: {forecast_days} days")

    # Create and configure the Prophet model
    model = Prophet(
        daily_seasonality=False,       # Revenue doesn't vary much within a day
        weekly_seasonality=True,       # Revenue likely varies by day of week
        yearly_seasonality=True,       # Revenue may have yearly patterns
        changepoint_prior_scale=0.05,  # How flexible the trend is (lower = less flexible)
        seasonality_mode="multiplicative",  # Seasonal effects multiply (not add)
        interval_width=0.95,           # 95% confidence interval
        stan_backend="CMDSTANPY",
    )

    # Train the model
    model.fit(revenue_df)

    # Create a future DataFrame for predictions
    # This includes historical dates + forecast_days into the future
    future_df = model.make_future_dataframe(periods=forecast_days)

    # Generate predictions
    forecast_df = model.predict(future_df)

    # Show forecast summary
    future_only = forecast_df[forecast_df["ds"] > revenue_df["ds"].max()]
    print(f"\n   📈 Forecast Summary (next {forecast_days} days):")
    print(f"   Predicted avg daily revenue: R$ {future_only['yhat'].mean():,.2f}")
    print(f"   Predicted total revenue:     R$ {future_only['yhat'].sum():,.2f}")
    print(f"   Lower bound (95% CI):        R$ {future_only['yhat_lower'].sum():,.2f}")
    print(f"   Upper bound (95% CI):        R$ {future_only['yhat_upper'].sum():,.2f}")

    return model, forecast_df


def save_forecast(model, forecast_df, revenue_df):
    """
    Saves the trained model and forecast results to disk.
    """
    save_dir = os.path.join("models", "saved")
    os.makedirs(save_dir, exist_ok=True)

    # Save the Prophet model
    model_path = os.path.join(save_dir, "forecast_model.pkl")
    model_artifacts = {
        "model": model,
        "last_training_date": revenue_df["ds"].max().strftime("%Y-%m-%d"),
        "training_days": len(revenue_df),
    }
    joblib.dump(model_artifacts, model_path)
    print(f"\n💾 Model saved to: {model_path}")

    # Save forecast results as CSV for easy access
    # Only save the columns we need
    forecast_output = forecast_df[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    forecast_output.columns = ["date", "predicted_revenue", "lower_bound", "upper_bound"]
    forecast_output["predicted_revenue"] = forecast_output["predicted_revenue"].round(2)
    forecast_output["lower_bound"] = forecast_output["lower_bound"].round(2)
    forecast_output["upper_bound"] = forecast_output["upper_bound"].round(2)

    forecast_path = os.path.join(save_dir, "revenue_forecast.csv")
    forecast_output.to_csv(forecast_path, index=False)
    print(f"💾 Forecast saved to: {forecast_path}")

    # Also save actual revenue for comparison
    actual_path = os.path.join(save_dir, "actual_revenue.csv")
    revenue_df.to_csv(actual_path, index=False)
    print(f"💾 Actual revenue saved to: {actual_path}")


def main():
    """Main function to run the sales forecasting pipeline."""
    print("=" * 60)
    print("  SmartRetail Intelligence — Sales Forecasting Model")
    print("=" * 60)
    print()

    # Step 1: Connect and get data
    engine = get_database_engine()
    revenue_df = get_daily_revenue(engine)

    # Step 2: Train Prophet model
    model, forecast_df = train_prophet_model(revenue_df, forecast_days=30)

    # Step 3: Save everything
    save_forecast(model, forecast_df, revenue_df)

    print()
    print("=" * 60)
    print("  ✅ Sales forecasting model training complete!")
    print("  Next: run 'python models/train_recommendations.py'")
    print("=" * 60)


if __name__ == "__main__":
    main()
