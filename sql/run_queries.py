"""
SmartRetail Intelligence — SQL Query Runner
=============================================
This script runs SQL files from the sql/ folder against your Supabase database
and displays the results as pandas DataFrames.

What it does:
- Reads any .sql file you specify
- Executes the query on your database
- Shows the results in a nicely formatted table
- Optionally saves results to CSV

How to run:
    python sql/run_queries.py                    # Run all SQL files
    python sql/run_queries.py rfm_analysis       # Run a specific one
"""

import os
import sys
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# Load .env credentials
load_dotenv()

SUPABASE_HOST = os.getenv("SUPABASE_HOST")
SUPABASE_PORT = os.getenv("SUPABASE_PORT", "5432")
SUPABASE_DB = os.getenv("SUPABASE_DB", "postgres")
SUPABASE_USER = os.getenv("SUPABASE_USER", "postgres")
SUPABASE_PASSWORD = os.getenv("SUPABASE_PASSWORD")

# Directory where SQL files are stored
SQL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))


def get_database_engine():
    """
    Creates a connection to the Supabase PostgreSQL database.
    Returns a SQLAlchemy engine object.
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
        return engine
    except Exception as error:
        print(f"❌ Failed to connect: {error}")
        sys.exit(1)


def run_sql_file(engine, sql_filename, save_csv=False):
    """
    Reads a SQL file, executes it, and returns results as a DataFrame.
    
    Parameters:
    - engine: SQLAlchemy database engine
    - sql_filename: name of the SQL file (with or without .sql extension)
    - save_csv: if True, saves results to data/ folder as CSV
    
    Returns: pandas DataFrame with query results
    """
    # Add .sql extension if not provided
    if not sql_filename.endswith(".sql"):
        sql_filename += ".sql"

    filepath = os.path.join(SQL_DIR, sql_filename)

    if not os.path.exists(filepath):
        print(f"❌ SQL file not found: {filepath}")
        return None

    # Read the SQL file
    with open(filepath, "r", encoding="utf-8") as sql_file:
        raw_sql = sql_file.read()

    # Remove comments and split by semicolons to find executable queries
    # We take the last SELECT statement (the main query)
    # Filter out empty statements and comments-only blocks
    statements = [
        stmt.strip() 
        for stmt in raw_sql.split(";") 
        if stmt.strip() and not stmt.strip().startswith("--")
    ]

    # Filter to only SELECT statements (skip CREATE, DROP, etc.)
    select_statements = [
        stmt for stmt in statements 
        if "SELECT" in stmt.upper() and "/*" not in stmt[:5]
    ]

    if not select_statements:
        print(f"⚠️  No SELECT statements found in {sql_filename}")
        return None

    print(f"\n{'=' * 60}")
    print(f"  📊 Running: {sql_filename}")
    print(f"{'=' * 60}")

    all_results = []

    for idx, query in enumerate(select_statements):
        try:
            with engine.connect() as conn:
                result_df = pd.read_sql(text(query), conn)

            row_count = len(result_df)
            col_count = len(result_df.columns)
            print(f"\n  Query {idx + 1}: {row_count} rows × {col_count} columns")
            print(f"  Columns: {', '.join(result_df.columns.tolist())}")
            print()

            # Show first 20 rows
            if row_count <= 20:
                print(result_df.to_string(index=False))
            else:
                print(result_df.head(20).to_string(index=False))
                print(f"\n  ... and {row_count - 20} more rows")

            all_results.append(result_df)

            # Save to CSV if requested
            if save_csv:
                csv_name = sql_filename.replace(".sql", f"_result_{idx + 1}.csv")
                csv_path = os.path.join("data", csv_name)
                result_df.to_csv(csv_path, index=False)
                print(f"\n  💾 Saved to {csv_path}")

        except Exception as error:
            print(f"  ❌ Error executing query {idx + 1}: {error}")

    # Return the last result DataFrame (usually the main query)
    return all_results[-1] if all_results else None


def run_all_sql_files(engine, save_csv=False):
    """
    Finds all .sql files in the sql/ directory and runs them.
    Skips the run_queries.py file itself.
    """
    sql_files = sorted([
        f for f in os.listdir(SQL_DIR) 
        if f.endswith(".sql")
    ])

    if not sql_files:
        print("No .sql files found in the sql/ directory.")
        return

    print(f"\n🔍 Found {len(sql_files)} SQL files to run:")
    for sql_file in sql_files:
        print(f"   • {sql_file}")

    results = {}
    for sql_file in sql_files:
        result_df = run_sql_file(engine, sql_file, save_csv=save_csv)
        if result_df is not None:
            results[sql_file] = result_df

    print(f"\n{'=' * 60}")
    print(f"  ✅ Finished running {len(results)}/{len(sql_files)} SQL files")
    print(f"{'=' * 60}")

    return results


if __name__ == "__main__":
    engine = get_database_engine()

    # Check if user specified a particular SQL file
    if len(sys.argv) > 1:
        # Run specific SQL file
        sql_name = sys.argv[1]
        save = "--save" in sys.argv
        run_sql_file(engine, sql_name, save_csv=save)
    else:
        # Run all SQL files
        save = "--save" in sys.argv
        run_all_sql_files(engine, save_csv=save)
