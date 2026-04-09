"""
SmartRetail Intelligence — ETL (Extract, Transform, Load) Script
=================================================================
This script reads the Olist Brazilian E-Commerce CSV files from data/raw/
and loads them into your Supabase PostgreSQL database.

What it does:
1. Connects to your Supabase database using credentials from .env
2. Creates the database tables with proper column types
3. Reads each CSV file and loads the data into the matching table
4. Prints progress so you can see what's happening

How to run:
    python etl/load_data.py
"""

import os
import sys
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# ============================================
# STEP 1: Load database credentials from .env
# ============================================
# load_dotenv() reads the .env file and makes the values available
# via os.getenv(). This keeps passwords out of our code.
load_dotenv()

SUPABASE_HOST = os.getenv("SUPABASE_HOST")
SUPABASE_PORT = os.getenv("SUPABASE_PORT", "5432")
SUPABASE_DB = os.getenv("SUPABASE_DB", "postgres")
SUPABASE_USER = os.getenv("SUPABASE_USER", "postgres")
SUPABASE_PASSWORD = os.getenv("SUPABASE_PASSWORD")


def get_database_engine():
    """
    Creates a SQLAlchemy engine that connects to Supabase PostgreSQL.
    The engine is like a 'bridge' between Python and the database.
    We use sslmode=require because Supabase needs a secure connection.
    """
    if not SUPABASE_HOST or not SUPABASE_PASSWORD:
        print("ERROR: Database credentials not found in .env file!")
        print("Please fill in your Supabase credentials in the .env file.")
        print("See the .env file for instructions on where to find them.")
        sys.exit(1)

    connection_string = (
        f"postgresql://{SUPABASE_USER}:{SUPABASE_PASSWORD}"
        f"@{SUPABASE_HOST}:{SUPABASE_PORT}/{SUPABASE_DB}"
        f"?sslmode=require"
    )

    try:
        engine = create_engine(connection_string, echo=False)
        # Test the connection by running a simple query
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("✅ Successfully connected to Supabase database!")
        return engine
    except Exception as error:
        print(f"❌ Failed to connect to database: {error}")
        print("\nTroubleshooting tips:")
        print("1. Check your .env file has the correct credentials")
        print("2. Make sure your Supabase project is active (not paused)")
        print("3. Check your internet connection")
        sys.exit(1)


def create_tables(engine):
    """
    Creates all the database tables needed for the Olist dataset.
    If tables already exist, they are dropped and recreated (fresh start).
    
    Tables created:
    - customers: customer info (ID, city, state)
    - orders: order metadata (dates, status)
    - order_items: products in each order (price, shipping)
    - order_payments: payment details per order
    - order_reviews: customer review scores and comments
    - products: product catalog (category, dimensions, weight)
    - sellers: seller info (city, state)
    - product_category_translation: Portuguese to English category names
    """
    create_sql = """
    -- Drop tables if they exist (order matters because of dependencies)
    DROP TABLE IF EXISTS order_reviews CASCADE;
    DROP TABLE IF EXISTS order_payments CASCADE;
    DROP TABLE IF EXISTS order_items CASCADE;
    DROP TABLE IF EXISTS orders CASCADE;
    DROP TABLE IF EXISTS customers CASCADE;
    DROP TABLE IF EXISTS products CASCADE;
    DROP TABLE IF EXISTS sellers CASCADE;
    DROP TABLE IF EXISTS product_category_translation CASCADE;

    -- Customers table
    CREATE TABLE customers (
        customer_id VARCHAR(50) PRIMARY KEY,
        customer_unique_id VARCHAR(50),
        customer_zip_code_prefix VARCHAR(10),
        customer_city VARCHAR(100),
        customer_state VARCHAR(5)
    );

    -- Products table
    CREATE TABLE products (
        product_id VARCHAR(50) PRIMARY KEY,
        product_category_name VARCHAR(100),
        product_name_length FLOAT,
        product_description_length FLOAT,
        product_photos_qty FLOAT,
        product_weight_g FLOAT,
        product_length_cm FLOAT,
        product_height_cm FLOAT,
        product_width_cm FLOAT
    );

    -- Sellers table
    CREATE TABLE sellers (
        seller_id VARCHAR(50) PRIMARY KEY,
        seller_zip_code_prefix VARCHAR(10),
        seller_city VARCHAR(100),
        seller_state VARCHAR(5)
    );

    -- Orders table
    CREATE TABLE orders (
        order_id VARCHAR(50) PRIMARY KEY,
        customer_id VARCHAR(50) REFERENCES customers(customer_id),
        order_status VARCHAR(20),
        order_purchase_timestamp TIMESTAMP,
        order_approved_at TIMESTAMP,
        order_delivered_carrier_date TIMESTAMP,
        order_delivered_customer_date TIMESTAMP,
        order_estimated_delivery_date TIMESTAMP
    );

    -- Order Items table (what products are in each order)
    CREATE TABLE order_items (
        order_id VARCHAR(50) REFERENCES orders(order_id),
        order_item_id INTEGER,
        product_id VARCHAR(50) REFERENCES products(product_id),
        seller_id VARCHAR(50) REFERENCES sellers(seller_id),
        shipping_limit_date TIMESTAMP,
        price FLOAT,
        freight_value FLOAT,
        PRIMARY KEY (order_id, order_item_id)
    );

    -- Order Payments table
    CREATE TABLE order_payments (
        order_id VARCHAR(50) REFERENCES orders(order_id),
        payment_sequential INTEGER,
        payment_type VARCHAR(30),
        payment_installments INTEGER,
        payment_value FLOAT,
        PRIMARY KEY (order_id, payment_sequential)
    );

    -- Order Reviews table
    CREATE TABLE order_reviews (
        review_id VARCHAR(50),
        order_id VARCHAR(50) REFERENCES orders(order_id),
        review_score INTEGER,
        review_comment_title TEXT,
        review_comment_message TEXT,
        review_creation_date TIMESTAMP,
        review_answer_timestamp TIMESTAMP,
        PRIMARY KEY (review_id, order_id)
    );

    -- Product Category Translation (Portuguese -> English)
    CREATE TABLE product_category_translation (
        product_category_name VARCHAR(100) PRIMARY KEY,
        product_category_name_english VARCHAR(100)
    );
    """

    try:
        with engine.connect() as conn:
            conn.execute(text(create_sql))
            conn.commit()
        print("✅ All database tables created successfully!")
    except Exception as error:
        print(f"❌ Error creating tables: {error}")
        sys.exit(1)


def load_csv_to_table(engine, csv_filename, table_name, data_dir="data/raw"):
    """
    Reads a single CSV file and loads its data into the specified database table.
    
    Parameters:
    - engine: SQLAlchemy database engine
    - csv_filename: name of the CSV file (e.g., 'olist_customers_dataset.csv')
    - table_name: name of the database table to load into (e.g., 'customers')
    - data_dir: folder where CSV files are stored
    """
    filepath = os.path.join(data_dir, csv_filename)

    if not os.path.exists(filepath):
        print(f"⚠️  File not found: {filepath} — skipping")
        return 0

    try:
        # Read the CSV file into a pandas DataFrame
        dataframe = pd.read_csv(filepath)
        row_count = len(dataframe)

        # Fix spelling typo from Kaggle dataset for products table
        if table_name == "products":
            dataframe.rename(columns={
                "product_name_lenght": "product_name_length",
                "product_description_lenght": "product_description_length"
            }, inplace=True)

        # Load DataFrame into the database table
        # if_exists='append' adds rows to existing table (we already created it)
        # index=False means don't add pandas row numbers as a column
        # chunksize=5000 loads data in batches to avoid memory issues
        dataframe.to_sql(
            name=table_name,
            con=engine,
            if_exists="append",
            index=False,
            chunksize=5000,
            method="multi"
        )

        print(f"   ✅ {table_name}: loaded {row_count:,} rows from {csv_filename}")
        return row_count

    except Exception as error:
        print(f"   ❌ Error loading {csv_filename} into {table_name}: {error}")
        return 0


def run_etl():
    """
    Main ETL function that orchestrates the entire data loading process.
    This is the function that runs when you execute: python etl/load_data.py
    """
    print("=" * 60)
    print("  SmartRetail Intelligence — ETL Pipeline")
    print("=" * 60)
    print()

    # Step 1: Connect to the database
    print("📡 Step 1: Connecting to Supabase database...")
    engine = get_database_engine()
    print()

    # Step 2: Create all tables
    print("🗄️  Step 2: Creating database tables...")
    create_tables(engine)
    print()

    # Step 3: Load CSV files into tables
    # The order matters! We load parent tables first (customers, products, sellers)
    # before child tables (orders, order_items) because of foreign key relationships.
    print("📦 Step 3: Loading CSV data into tables...")
    print("   (This may take 1-2 minutes for large files)")
    print()

    # Mapping: (CSV filename) -> (database table name)
    csv_table_pairs = [
        ("olist_customers_dataset.csv", "customers"),
        ("olist_products_dataset.csv", "products"),
        ("olist_sellers_dataset.csv", "sellers"),
        ("product_category_name_translation.csv", "product_category_translation"),
        ("olist_orders_dataset.csv", "orders"),
        ("olist_order_items_dataset.csv", "order_items"),
        ("olist_order_payments_dataset.csv", "order_payments"),
        ("olist_order_reviews_dataset.csv", "order_reviews"),
    ]

    total_rows = 0
    for csv_filename, table_name in csv_table_pairs:
        rows_loaded = load_csv_to_table(engine, csv_filename, table_name)
        total_rows += rows_loaded

    print()
    print("=" * 60)
    print(f"  ✅ ETL Complete! Total rows loaded: {total_rows:,}")
    print("=" * 60)


# ============================================
# This block runs when you type: python etl/load_data.py
# ============================================
if __name__ == "__main__":
    run_etl()
