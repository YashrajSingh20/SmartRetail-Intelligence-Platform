"""
SmartRetail Intelligence — Product Recommendation Model
=========================================================
This script trains a collaborative filtering model to recommend
products to customers based on their purchase history.

What is Collaborative Filtering?
- It finds patterns in what customers buy together
- "Customers who bought X also bought Y"
- We use item-item similarity (cosine similarity)

How it works:
1. Build a matrix: rows = customers, columns = products
2. Each cell = 1 if customer bought that product, 0 if not
3. Calculate how similar each product is to every other product
4. For each customer, recommend products similar to what they bought

How to run:
    python models/train_recommendations.py
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
import joblib
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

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


def get_purchase_data(engine):
    """
    Fetches customer purchase history from the database.
    Returns a DataFrame with customer_id, product_id, and product category.
    """
    print("📊 Fetching purchase history...")

    query = """
    SELECT DISTINCT
        c.customer_unique_id AS customer_id,
        oi.product_id,
        COALESCE(pct.product_category_name_english, p.product_category_name, 'unknown') 
            AS product_category,
        COUNT(*) OVER (PARTITION BY c.customer_unique_id, oi.product_id) AS purchase_count
    FROM customers c
    JOIN orders o ON c.customer_id = o.customer_id
    JOIN order_items oi ON o.order_id = oi.order_id
    JOIN products p ON oi.product_id = p.product_id
    LEFT JOIN product_category_translation pct 
        ON p.product_category_name = pct.product_category_name
    WHERE o.order_status = 'delivered'
    """

    with engine.connect() as conn:
        purchases_df = pd.read_sql(text(query), conn)

    print(f"   Total purchase records: {len(purchases_df):,}")
    print(f"   Unique customers: {purchases_df['customer_id'].nunique():,}")
    print(f"   Unique products: {purchases_df['product_id'].nunique():,}")
    print(f"   Product categories: {purchases_df['product_category'].nunique():,}")

    return purchases_df


def build_recommendation_model(purchases_df):
    """
    Builds an item-item collaborative filtering model using cosine similarity.
    
    Steps:
    1. Create customer-product interaction matrix (sparse for memory efficiency)
    2. Compute product-product cosine similarity
    3. Return the similarity matrix and mappings
    
    Returns:
    - item_similarity: product-product similarity matrix
    - product_index: mapping from product_id to matrix index
    - index_product: mapping from matrix index to product_id
    - product_categories: mapping from product_id to category name
    - customer_products: dict mapping customer_id to list of purchased product_ids
    """
    print("\n🤖 Building recommendation model...")

    # Create product and customer index mappings
    unique_products = purchases_df["product_id"].unique()
    unique_customers = purchases_df["customer_id"].unique()

    product_to_idx = {pid: idx for idx, pid in enumerate(unique_products)}
    customer_to_idx = {cid: idx for idx, cid in enumerate(unique_customers)}

    print(f"   Matrix dimensions: {len(unique_customers):,} customers × {len(unique_products):,} products")

    # Build sparse interaction matrix
    # Rows = customers, Columns = products, Values = purchase_count
    row_indices = purchases_df["customer_id"].map(customer_to_idx).values
    col_indices = purchases_df["product_id"].map(product_to_idx).values
    values = purchases_df["purchase_count"].values.astype(float)

    interaction_matrix = csr_matrix(
        (values, (row_indices, col_indices)),
        shape=(len(unique_customers), len(unique_products))
    )

    print(f"   Matrix sparsity: {100 * (1 - interaction_matrix.nnz / (interaction_matrix.shape[0] * interaction_matrix.shape[1])):.2f}%")

    # Compute item-item cosine similarity
    # This tells us how similar each product is to every other product
    # based on which customers buy them together
    print("   Computing product similarities (this may take a moment)...")
    item_similarity = cosine_similarity(interaction_matrix.T)

    # Build reverse mappings
    idx_to_product = {idx: pid for pid, idx in product_to_idx.items()}

    # Product categories lookup
    product_categories = (
        purchases_df
        .drop_duplicates("product_id")
        .set_index("product_id")["product_category"]
        .to_dict()
    )

    # Customer purchase history
    customer_products = (
        purchases_df
        .groupby("customer_id")["product_id"]
        .apply(list)
        .to_dict()
    )

    print("   ✅ Similarity matrix computed!")

    return {
        "item_similarity": item_similarity,
        "product_to_idx": product_to_idx,
        "idx_to_product": idx_to_product,
        "product_categories": product_categories,
        "customer_products": customer_products,
    }


def get_recommendations(model_data, customer_id, top_n=5):
    """
    Generates product recommendations for a specific customer.
    
    How it works:
    1. Look up what products the customer has already bought
    2. For each purchased product, find the most similar products
    3. Aggregate similarity scores across all purchased products
    4. Filter out products the customer already owns
    5. Return the top N most similar products
    
    Parameters:
    - model_data: dictionary with model artifacts
    - customer_id: the customer to recommend for
    - top_n: number of recommendations to return
    
    Returns: list of (product_id, category, score) tuples
    """
    item_sim = model_data["item_similarity"]
    product_to_idx = model_data["product_to_idx"]
    idx_to_product = model_data["idx_to_product"]
    product_categories = model_data["product_categories"]
    customer_products = model_data["customer_products"]

    # Get customer's purchased products
    if customer_id not in customer_products:
        return []

    purchased = customer_products[customer_id]
    purchased_indices = [
        product_to_idx[pid] for pid in purchased if pid in product_to_idx
    ]

    if not purchased_indices:
        return []

    # Calculate similarity scores for all products
    # Average the similarity scores across all purchased products
    similarity_scores = np.mean(item_sim[purchased_indices], axis=0)

    # Set already-purchased products to -1 so they won't be recommended
    for idx in purchased_indices:
        similarity_scores[idx] = -1

    # Get top N products by similarity score
    top_indices = np.argsort(similarity_scores)[-top_n:][::-1]

    recommendations = []
    for idx in top_indices:
        if similarity_scores[idx] <= 0:
            continue

        product_id = idx_to_product[idx]
        category = product_categories.get(product_id, "unknown")
        score = round(float(similarity_scores[idx]), 4)
        recommendations.append((product_id, category, score))

    return recommendations


def save_model(model_data):
    """
    Saves the recommendation model artifacts to disk.
    """
    save_dir = os.path.join("models", "saved")
    os.makedirs(save_dir, exist_ok=True)

    model_path = os.path.join(save_dir, "reco_model.pkl")
    joblib.dump(model_data, model_path)
    print(f"\n💾 Model saved to: {model_path}")

    # Generate sample recommendations for a few customers
    print("\n📋 Sample Recommendations:")
    sample_customers = list(model_data["customer_products"].keys())[:5]

    for customer_id in sample_customers:
        recs = get_recommendations(model_data, customer_id, top_n=5)
        if recs:
            print(f"\n   Customer: {customer_id[:12]}...")
            for product_id, category, score in recs:
                print(f"      → {category:30s} (score: {score:.4f})")


def main():
    """Main function to run the recommendation model pipeline."""
    print("=" * 60)
    print("  SmartRetail Intelligence — Product Recommendation Model")
    print("=" * 60)
    print()

    # Step 1: Connect and get purchase data
    engine = get_database_engine()
    purchases_df = get_purchase_data(engine)

    # Step 2: Build the model
    model_data = build_recommendation_model(purchases_df)

    # Step 3: Save model
    save_model(model_data)

    print()
    print("=" * 60)
    print("  ✅ Recommendation model training complete!")
    print("  All 3 models are now trained and saved in models/saved/")
    print("  Next: run 'uvicorn api.main:app --reload'")
    print("=" * 60)


if __name__ == "__main__":
    main()
