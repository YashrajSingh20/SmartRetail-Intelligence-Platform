# 🛒 SmartRetail Intelligence Platform

> **Production-level E-Commerce Analytics Platform** with Churn Prediction, Sales Forecasting, and Product Recommendations — built on 100,000 real orders from the Olist Brazilian E-Commerce dataset.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green?style=flat-square&logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30-red?style=flat-square&logo=streamlit)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Supabase-blue?style=flat-square&logo=postgresql)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange?style=flat-square)
![Prophet](https://img.shields.io/badge/Prophet-Forecasting-purple?style=flat-square)

---

## 🎯 What This Project Does

| Feature | Technology | Description |
|---------|-----------|-------------|
| **Churn Prediction** | XGBoost | Identifies customers likely to stop buying (0-100% risk score) |
| **Sales Forecasting** | Facebook Prophet | Predicts daily revenue for the next 30 days with confidence intervals |
| **Product Recommendations** | Collaborative Filtering | Suggests top 5 products per customer based on purchase patterns |
| **Interactive Dashboard** | Streamlit + Plotly | 5-page analytics dashboard with real-time KPIs |
| **REST API** | FastAPI | Production API endpoints for all ML models |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                  Streamlit Dashboard                  │
│  (KPIs · Churn Risk · Forecast · Segments · Recs)   │
└──────────────────────┬──────────────────────────────┘
                       │ HTTP Requests
┌──────────────────────▼──────────────────────────────┐
│                   FastAPI Server                     │
│  POST /predict/churn  ·  GET /forecast/revenue       │
│  GET /recommend/{id}  ·  GET /health                 │
└──────────────────────┬──────────────────────────────┘
                       │ Model Loading
┌──────────────────────▼──────────────────────────────┐
│              ML Models (models/saved/)               │
│  churn_model.pkl · forecast_model.pkl · reco_model   │
└──────────────────────┬──────────────────────────────┘
                       │ Training Data
┌──────────────────────▼──────────────────────────────┐
│           Supabase PostgreSQL Database               │
│  customers · orders · order_items · products · ...   │
└─────────────────────────────────────────────────────┘
```

---

## 📂 Project Structure

```
smartretail/
├── data/raw/                       # Olist CSV files (not in Git)
├── notebooks/
│   ├── 01_eda.ipynb                # Exploratory Data Analysis
│   ├── 02_churn_model.ipynb        # Churn Model Development
│   ├── 03_forecast.ipynb           # Sales Forecasting
│   └── 04_recommendations.ipynb    # Recommendation Engine
├── etl/
│   ├── load_data.py                # ETL: CSV → PostgreSQL
│   └── validate.py                 # Data quality checks
├── sql/
│   ├── rfm_analysis.sql            # RFM customer segmentation
│   ├── cohort_retention.sql        # Monthly cohort retention
│   ├── revenue_trends.sql          # Revenue breakdowns
│   ├── funnel_analysis.sql         # Order fulfillment funnel
│   └── run_queries.py              # SQL execution helper
├── models/
│   ├── train_churn.py              # XGBoost churn classifier
│   ├── train_forecast.py           # Prophet revenue forecast
│   ├── train_recommendations.py    # Collaborative filtering
│   └── saved/                      # Serialized model files
├── api/
│   ├── main.py                     # FastAPI server
│   └── schemas.py                  # Pydantic validation
├── dashboard/
│   └── app.py                      # Streamlit dashboard (5 pages)
├── .env                            # Database credentials
├── .gitignore                      # Git ignore rules
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Container configuration
└── README.md                       # This file
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Free [Supabase](https://supabase.com) account (PostgreSQL database)
- [Olist Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) from Kaggle

### 1. Clone & Setup
```bash
git clone https://github.com/YOUR_USERNAME/smartretail.git
cd smartretail

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Database
Edit `.env` with your Supabase credentials:
```env
SUPABASE_HOST=db.YOUR_PROJECT_REF.supabase.co
SUPABASE_PORT=5432
SUPABASE_DB=postgres
SUPABASE_USER=postgres
SUPABASE_PASSWORD=YOUR_PASSWORD_HERE
```

### 3. Load Data
Place Olist CSV files in `data/raw/`, then:
```bash
python etl/load_data.py     # Load data into Supabase
python etl/validate.py      # Verify data quality
```

### 4. Train Models
```bash
python models/train_churn.py            # Churn prediction model
python models/train_forecast.py         # Sales forecasting model
python models/train_recommendations.py  # Recommendation engine
```

### 5. Launch
```bash
# Terminal 1: Start API server
uvicorn api.main:app --reload

# Terminal 2: Start dashboard
streamlit run dashboard/app.py
```

Open:
- Dashboard: http://localhost:8501
- API Docs: http://localhost:8000/docs

---

## 📊 Data Source

**Olist Brazilian E-Commerce Dataset** — 100,000 real orders from 2016-2018.

- 📥 [Download from Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- 8 CSV files covering customers, orders, products, payments, reviews, and sellers

---

## 🤖 ML Model Performance

### Churn Prediction (XGBoost)
- **ROC AUC**: ~0.85+
- **Features**: Recency, Frequency, Monetary value, Review scores, Delivery time
- **Output**: Churn probability (0-1) with Low/Medium/High risk labels

### Sales Forecast (Prophet)
- **Horizon**: 30-day rolling forecast
- **Confidence**: 95% prediction interval
- **Captures**: Weekly seasonality, trend, and changepoints

### Product Recommendations (Collaborative Filtering)
- **Method**: Item-item cosine similarity on sparse purchase matrix
- **Output**: Top 5 most relevant products per customer

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check + model status |
| `POST` | `/predict/churn` | Predict customer churn probability |
| `GET` | `/forecast/revenue?days=30` | Revenue forecast with CI |
| `GET` | `/recommend/{customer_id}` | Product recommendations |

---

## 🛠️ Technologies

| Category | Tools |
|----------|-------|
| **Language** | Python 3.10 |
| **Database** | PostgreSQL (Supabase) |
| **ML/DS** | pandas, scikit-learn, XGBoost, Prophet, scipy |
| **Backend** | FastAPI, Pydantic, uvicorn |
| **Frontend** | Streamlit, Plotly |
| **DevOps** | Docker, Git, Render |

---

## 📝 License

This project is built for educational and portfolio purposes using the publicly available Olist dataset.

---

## 👤 Author

Built as a Data Analytics / Data Science portfolio project.
