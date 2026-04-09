"""
SmartRetail Intelligence — Churn Prediction Model
====================================================
This script trains an XGBoost classifier to predict which customers
are likely to stop buying (churn).

What is churn?
- We define "churned" as: a customer who has NOT purchased in the last
  90 days from the most recent date in the dataset.
- The model outputs a probability (0-1) of churn for each customer.

Features used:
- days_since_last_purchase: how many days since their last order
- order_count: total number of orders they've placed
- avg_order_value: average amount spent per order
- total_spend: total money spent across all orders
- avg_review_score: average review score they gave
- avg_delivery_days: how long deliveries usually take for them
- unique_products: how many different products they've bought

How to run:
    python models/train_churn.py
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
import joblib
from sqlalchemy import create_engine, text
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, 
    roc_auc_score, 
    confusion_matrix,
    accuracy_score
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from dotenv import load_dotenv

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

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


def build_feature_table(engine):
    """
    Queries the database to build a feature table for churn prediction.
    Each row = one customer, each column = one feature.
    
    Returns a pandas DataFrame with customer features and churn labels.
    """
    print("📊 Building feature table from database...")

    query = """
    WITH customer_features AS (
        SELECT
            c.customer_unique_id,
            
            -- Recency: days since last purchase
            EXTRACT(DAY FROM (
                (SELECT MAX(order_purchase_timestamp) FROM orders) 
                - MAX(o.order_purchase_timestamp)
            )) AS days_since_last_purchase,
            
            -- Frequency: total orders
            COUNT(DISTINCT o.order_id) AS order_count,
            
            -- Monetary: average and total spend
            ROUND(AVG(p.payment_value)::numeric, 2) AS avg_order_value,
            ROUND(SUM(p.payment_value)::numeric, 2) AS total_spend,
            
            -- Review behavior
            ROUND(AVG(r.review_score)::numeric, 2) AS avg_review_score,
            
            -- Delivery experience
            ROUND(AVG(
                EXTRACT(DAY FROM (
                    o.order_delivered_customer_date - o.order_purchase_timestamp
                ))
            )::numeric, 1) AS avg_delivery_days,
            
            -- Product diversity
            COUNT(DISTINCT oi.product_id) AS unique_products
            
        FROM customers c
        JOIN orders o ON c.customer_id = o.customer_id
        JOIN order_payments p ON o.order_id = p.order_id
        LEFT JOIN order_reviews r ON o.order_id = r.order_id
        LEFT JOIN order_items oi ON o.order_id = oi.order_id
        WHERE o.order_status = 'delivered'
        GROUP BY c.customer_unique_id
        HAVING COUNT(DISTINCT o.order_id) >= 1
    )
    SELECT
        customer_unique_id,
        days_since_last_purchase,
        order_count,
        avg_order_value,
        total_spend,
        COALESCE(avg_review_score, 3.0) AS avg_review_score,
        COALESCE(avg_delivery_days, 15.0) AS avg_delivery_days,
        unique_products,
        -- Churn label: 1 if no purchase in last 90 days, 0 otherwise
        CASE WHEN days_since_last_purchase > 90 THEN 1 ELSE 0 END AS churned
    FROM customer_features
    WHERE days_since_last_purchase IS NOT NULL
        AND avg_order_value IS NOT NULL
        AND total_spend > 0
    """

    with engine.connect() as conn:
        features_df = pd.read_sql(text(query), conn)

    print(f"   Built feature table: {len(features_df):,} customers")
    print(f"   Churned: {features_df['churned'].sum():,} "
          f"({100 * features_df['churned'].mean():.1f}%)")
    print(f"   Active:  {(features_df['churned'] == 0).sum():,} "
          f"({100 * (1 - features_df['churned'].mean()):.1f}%)")

    return features_df


def train_churn_model(features_df):
    """
    Trains an XGBoost classifier on the customer features.
    
    Steps:
    1. Split data into training (80%) and testing (20%) sets
    2. Scale the features (standardize to mean=0, std=1)
    3. Train XGBoost with tuned hyperparameters
    4. Evaluate on test set and print metrics
    5. Save the model to disk
    
    Returns the trained model, scaler, and feature names.
    """
    # Define feature columns (everything except ID and label)
    feature_columns = [
        "days_since_last_purchase",
        "order_count",
        "avg_order_value",
        "total_spend",
        "avg_review_score",
        "avg_delivery_days",
        "unique_products",
    ]

    # Separate features (X) and target (y)
    x_data = features_df[feature_columns].copy()
    y_data = features_df["churned"].copy()

    # Handle any remaining NaN values
    x_data = x_data.fillna(x_data.median())

    # Split into training and test sets
    # random_state=42 makes the split reproducible (same result every time)
    x_train, x_test, y_train, y_test = train_test_split(
        x_data, y_data, test_size=0.2, random_state=42, stratify=y_data
    )

    print(f"\n📦 Data split:")
    print(f"   Training: {len(x_train):,} customers")
    print(f"   Testing:  {len(x_test):,} customers")

    # Scale features (important for many ML models)
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Train XGBoost classifier
    print("\n🤖 Training XGBoost churn model...")
    model = XGBClassifier(
        n_estimators=200,        # Number of trees (more = better but slower)
        max_depth=5,             # How deep each tree goes
        learning_rate=0.1,       # How much each tree contributes
        min_child_weight=3,      # Minimum data in a leaf node
        subsample=0.8,           # Fraction of data used per tree
        colsample_bytree=0.8,    # Fraction of features used per tree
        random_state=42,
        eval_metric="logloss",   # Loss function to optimize
        use_label_encoder=False,
    )

    model.fit(
        x_train_scaled, y_train,
        eval_set=[(x_test_scaled, y_test)],
        verbose=False
    )

    # Evaluate the model
    y_pred = model.predict(x_test_scaled)
    y_pred_proba = model.predict_proba(x_test_scaled)[:, 1]

    print("\n📈 Model Performance:")
    print(f"   Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"   ROC AUC:   {roc_auc_score(y_test, y_pred_proba):.4f}")
    print()
    print("   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Active", "Churned"]))

    # Feature importance — which features matter most?
    importance = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    print("   🔑 Feature Importance:")
    for _, row in importance.iterrows():
        bar = "█" * int(row["Importance"] * 50)
        print(f"      {row['Feature']:30s} {row['Importance']:.4f} {bar}")

    return model, scaler, feature_columns


def save_model(model, scaler, feature_columns, features_df):
    """
    Saves the trained model, scaler, and metadata to disk.
    These files are loaded later by the FastAPI server to make predictions.
    """
    save_dir = os.path.join("models", "saved")
    os.makedirs(save_dir, exist_ok=True)

    # Save everything in one dictionary for easy loading
    model_artifacts = {
        "model": model,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "churn_threshold": 0.5,  # Probability above this = churned
    }

    model_path = os.path.join(save_dir, "churn_model.pkl")
    joblib.dump(model_artifacts, model_path)
    print(f"\n💾 Model saved to: {model_path}")

    # Also save customer predictions for the dashboard
    print("📊 Generating predictions for all customers...")
    x_all = features_df[feature_columns].fillna(features_df[feature_columns].median())
    x_all_scaled = scaler.transform(x_all)
    predictions = model.predict_proba(x_all_scaled)[:, 1]

    results_df = features_df[["customer_unique_id"]].copy()
    results_df["churn_probability"] = predictions.round(4)
    results_df["risk_level"] = pd.cut(
        results_df["churn_probability"],
        bins=[0, 0.3, 0.6, 1.0],
        labels=["Low", "Medium", "High"]
    )

    results_path = os.path.join(save_dir, "churn_predictions.csv")
    results_df.to_csv(results_path, index=False)
    print(f"💾 Predictions saved to: {results_path}")
    print(f"   High risk:   {(results_df['risk_level'] == 'High').sum():,} customers")
    print(f"   Medium risk: {(results_df['risk_level'] == 'Medium').sum():,} customers")
    print(f"   Low risk:    {(results_df['risk_level'] == 'Low').sum():,} customers")


def main():
    """Main function to run the full churn prediction pipeline."""
    print("=" * 60)
    print("  SmartRetail Intelligence — Churn Prediction Model")
    print("=" * 60)
    print()

    # Step 1: Connect and build features
    engine = get_database_engine()
    features_df = build_feature_table(engine)

    # Step 2: Train the model
    model, scaler, feature_columns = train_churn_model(features_df)

    # Step 3: Save model and predictions
    save_model(model, scaler, feature_columns, features_df)

    print()
    print("=" * 60)
    print("  ✅ Churn model training complete!")
    print("  Next: run 'python models/train_forecast.py'")
    print("=" * 60)


if __name__ == "__main__":
    main()
