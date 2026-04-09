import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()
engine = create_engine(f"postgresql://postgres:{os.getenv('SUPABASE_PASSWORD')}@{os.getenv('SUPABASE_HOST')}:5432/postgres?sslmode=require")

df = pd.read_csv('data/raw/olist_products_dataset.csv')
try:
    df.to_sql('products', engine, if_exists='append', index=False)
except Exception as e:
    with open('error_log.txt', 'w', encoding='utf-8') as f:
        f.write(str(e))
