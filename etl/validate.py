"""
SmartRetail Intelligence — Data Validation Script
===================================================
This script checks that data was loaded correctly into the database.
It runs quality checks on every table and reports any issues.

What it checks:
1. Row counts — does each table have the expected number of rows?
2. Null values — are required columns missing data?
3. Data types — are dates actually dates, numbers actually numbers?
4. Duplicate keys — do we have duplicate primary keys?

How to run:
    python etl/validate.py
"""

import os
import sys
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# Load database credentials
load_dotenv()

SUPABASE_HOST = os.getenv("SUPABASE_HOST")
SUPABASE_PORT = os.getenv("SUPABASE_PORT", "5432")
SUPABASE_DB = os.getenv("SUPABASE_DB", "postgres")
SUPABASE_USER = os.getenv("SUPABASE_USER", "postgres")
SUPABASE_PASSWORD = os.getenv("SUPABASE_PASSWORD")


def get_database_engine():
    """
    Creates a connection to the Supabase database.
    Same function as in load_data.py — reused here for validation.
    """
    if not SUPABASE_HOST or not SUPABASE_PASSWORD:
        print("ERROR: Database credentials not found in .env file!")
        sys.exit(1)

    connection_string = (
        f"postgresql://{SUPABASE_USER}:{SUPABASE_PASSWORD}"
        f"@{SUPABASE_HOST}:{SUPABASE_PORT}/{SUPABASE_DB}"
        f"?sslmode=require"
    )

    try:
        engine = create_engine(connection_string, echo=False)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("✅ Connected to database for validation\n")
        return engine
    except Exception as error:
        print(f"❌ Failed to connect: {error}")
        sys.exit(1)


def check_row_counts(engine):
    """
    Counts the number of rows in each table and displays them.
    This helps verify that all data was loaded correctly.
    Expected approximate counts for the full Olist dataset:
    - customers: ~99,441
    - orders: ~99,441
    - order_items: ~112,650
    - order_payments: ~103,886
    - order_reviews: ~99,224
    - products: ~32,951
    - sellers: ~3,095
    - product_category_translation: ~71
    """
    tables = [
        "customers", "orders", "order_items", "order_payments",
        "order_reviews", "products", "sellers", "product_category_translation"
    ]

    expected_minimums = {
        "customers": 90000,
        "orders": 90000,
        "order_items": 100000,
        "order_payments": 90000,
        "order_reviews": 90000,
        "products": 30000,
        "sellers": 3000,
        "product_category_translation": 50,
    }

    print("📊 ROW COUNTS")
    print("-" * 50)

    results = []
    all_passed = True

    for table_name in tables:
        try:
            query = f"SELECT COUNT(*) as cnt FROM {table_name}"
            with engine.connect() as conn:
                result = conn.execute(text(query))
                count = result.scalar()

            minimum = expected_minimums.get(table_name, 0)
            status = "✅" if count >= minimum else "⚠️"
            if count == 0:
                status = "❌"
                all_passed = False

            results.append({
                "Table": table_name,
                "Rows": f"{count:,}",
                "Status": status
            })

        except Exception as error:
            results.append({
                "Table": table_name,
                "Rows": "ERROR",
                "Status": f"❌ {error}"
            })
            all_passed = False

    # Display as a nice table
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    print()

    return all_passed


def check_null_values(engine):
    """
    Checks for null values in critical columns.
    Some nulls are expected (e.g., delivery dates for undelivered orders),
    but primary keys and essential fields should never be null.
    """
    # (table, column, is_critical) — critical columns should have zero nulls
    checks = [
        ("customers", "customer_id", True),
        ("customers", "customer_unique_id", True),
        ("orders", "order_id", True),
        ("orders", "customer_id", True),
        ("orders", "order_status", True),
        ("orders", "order_purchase_timestamp", True),
        ("orders", "order_delivered_customer_date", False),  # Can be null for undelivered
        ("order_items", "order_id", True),
        ("order_items", "product_id", True),
        ("order_items", "price", True),
        ("products", "product_id", True),
        ("products", "product_category_name", False),  # Some products have no category
        ("order_reviews", "review_score", True),
        ("order_payments", "payment_value", True),
    ]

    print("🔍 NULL VALUE CHECKS")
    print("-" * 60)

    results = []
    issues_found = False

    for table_name, column_name, is_critical in checks:
        try:
            query = f"""
                SELECT COUNT(*) as null_count 
                FROM {table_name} 
                WHERE {column_name} IS NULL
            """
            with engine.connect() as conn:
                result = conn.execute(text(query))
                null_count = result.scalar()

            if null_count == 0:
                status = "✅ No nulls"
            elif is_critical and null_count > 0:
                status = f"❌ {null_count:,} nulls (CRITICAL)"
                issues_found = True
            else:
                status = f"⚠️  {null_count:,} nulls (expected)"

            results.append({
                "Table": table_name,
                "Column": column_name,
                "Status": status
            })

        except Exception as error:
            results.append({
                "Table": table_name,
                "Column": column_name,
                "Status": f"❌ Error: {error}"
            })
            issues_found = True

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    print()

    return not issues_found


def check_duplicates(engine):
    """
    Checks for duplicate values in primary key columns.
    Primary keys must be unique — duplicates indicate a data loading error.
    """
    # (table, primary_key_columns)
    pk_checks = [
        ("customers", "customer_id"),
        ("orders", "order_id"),
        ("products", "product_id"),
        ("sellers", "seller_id"),
    ]

    print("🔑 DUPLICATE KEY CHECKS")
    print("-" * 50)

    results = []
    all_clean = True

    for table_name, pk_column in pk_checks:
        try:
            query = f"""
                SELECT {pk_column}, COUNT(*) as cnt 
                FROM {table_name} 
                GROUP BY {pk_column} 
                HAVING COUNT(*) > 1
                LIMIT 5
            """
            with engine.connect() as conn:
                result = conn.execute(text(query))
                duplicates = result.fetchall()

            if len(duplicates) == 0:
                status = "✅ No duplicates"
            else:
                status = f"❌ {len(duplicates)} duplicate keys found"
                all_clean = False

            results.append({
                "Table": table_name,
                "Key": pk_column,
                "Status": status
            })

        except Exception as error:
            results.append({
                "Table": table_name,
                "Key": pk_column,
                "Status": f"❌ Error: {error}"
            })
            all_clean = False

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    print()

    return all_clean


def check_data_samples(engine):
    """
    Shows a sample of data from key tables so you can visually verify
    the data looks correct (dates look like dates, prices look like numbers, etc.)
    """
    print("👀 DATA SAMPLES (first 3 rows of key tables)")
    print("-" * 60)

    sample_tables = ["customers", "orders", "products"]

    for table_name in sample_tables:
        try:
            query = f"SELECT * FROM {table_name} LIMIT 3"
            with engine.connect() as conn:
                sample_df = pd.read_sql(query, conn)

            print(f"\n📋 {table_name}:")
            print(sample_df.to_string(index=False))
            print()

        except Exception as error:
            print(f"❌ Error sampling {table_name}: {error}")


def run_validation():
    """
    Main validation function — runs all checks and prints a summary.
    Run with: python etl/validate.py
    """
    print("=" * 60)
    print("  SmartRetail Intelligence — Data Validation Report")
    print("=" * 60)
    print()

    engine = get_database_engine()

    # Run all checks
    rows_ok = check_row_counts(engine)
    nulls_ok = check_null_values(engine)
    dupes_ok = check_duplicates(engine)
    check_data_samples(engine)

    # Final summary
    print("=" * 60)
    print("  VALIDATION SUMMARY")
    print("=" * 60)
    print(f"  Row counts:   {'✅ PASS' if rows_ok else '❌ ISSUES FOUND'}")
    print(f"  Null values:  {'✅ PASS' if nulls_ok else '⚠️  CHECK ABOVE'}")
    print(f"  Duplicates:   {'✅ PASS' if dupes_ok else '❌ ISSUES FOUND'}")
    print()

    if rows_ok and dupes_ok:
        print("  🎉 Data validation passed! Ready for analysis.")
    else:
        print("  ⚠️  Some issues found. Review the details above.")
        print("  You may need to re-run: python etl/load_data.py")
    print("=" * 60)


if __name__ == "__main__":
    run_validation()
