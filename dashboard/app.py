"""
SmartRetail Intelligence — Interactive Dashboard
===================================================
A beautiful 5-page Streamlit dashboard for visualizing
e-commerce analytics, churn predictions, sales forecasts,
customer segments, and product recommendations.

Pages:
1. 🏠 Home — KPI cards with key metrics
2. ⚠️ Churn Risk — Table of at-risk customers
3. 📈 Sales Forecast — Actual vs predicted revenue chart
4. 👥 Customer Segments — RFM scatter plot
5. 🎯 Recommendations — Enter customer ID, see recommendations

How to run:
    streamlit run dashboard/app.py
"""

import os
import sys
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================
# PAGE CONFIG & THEME
# ============================================
st.set_page_config(
    page_title="SmartRetail Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for premium dark theme styling
st.markdown("""
<style>
    /* ---- Import Google Font ---- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ---- Global Styles ---- */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ---- Sidebar Styling ---- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f23 0%, #1a1a3e 100%);
    }
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #e0e0ff !important;
    }

    /* ---- KPI Card Styling ---- */
    .kpi-card {
        background: linear-gradient(135deg, #1e1e3f 0%, #2a2a5e 100%);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        transition: all 0.3s ease;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(99, 102, 241, 0.2);
        border-color: rgba(99, 102, 241, 0.6);
    }
    .kpi-value {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 8px 0;
    }
    .kpi-label {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
    }
    .kpi-delta {
        font-size: 0.85rem;
        color: #4ade80;
        margin-top: 4px;
    }

    /* ---- Section Headers ---- */
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #c4b5fd;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 16px;
        padding-bottom: 8px;
        border-bottom: 2px solid rgba(99, 102, 241, 0.3);
    }

    /* ---- Risk Badge Styling ---- */
    .risk-high {
        background: linear-gradient(135deg, #ef4444, #dc2626);
        color: white;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .risk-medium {
        background: linear-gradient(135deg, #f59e0b, #d97706);
        color: white;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .risk-low {
        background: linear-gradient(135deg, #22c55e, #16a34a);
        color: white;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.8rem;
    }

    /* ---- Title Styling ---- */
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #818cf8, #a78bfa, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1rem;
        color: #94a3b8;
        text-align: center;
        margin-bottom: 2rem;
    }

    /* ---- Product Card ---- */
    .product-card {
        background: linear-gradient(135deg, #1e1e3f 0%, #2a2a5e 100%);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 12px;
        transition: all 0.3s ease;
    }
    .product-card:hover {
        border-color: rgba(99, 102, 241, 0.6);
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.15);
    }
    .product-category {
        font-size: 1.1rem;
        font-weight: 600;
        color: #e2e8f0;
    }
    .product-score {
        font-size: 0.9rem;
        color: #a78bfa;
        margin-top: 4px;
    }

    /* ---- Hide default Streamlit elements ---- */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
</style>
""", unsafe_allow_html=True)


# ============================================
# DATABASE CONNECTION
# ============================================
@st.cache_resource
def get_engine():
    """Creates and caches the database connection."""
    try:
        connection_string = (
            f"postgresql://{os.getenv('SUPABASE_USER', 'postgres')}:"
            f"{os.getenv('SUPABASE_PASSWORD')}"
            f"@{os.getenv('SUPABASE_HOST')}:{os.getenv('SUPABASE_PORT', '5432')}"
            f"/{os.getenv('SUPABASE_DB', 'postgres')}?sslmode=require"
        )
        engine = create_engine(connection_string)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return engine
    except Exception as error:
        st.error(f"❌ Database connection failed: {error}")
        return None


# ============================================
# API HELPER
# ============================================
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


def call_api(endpoint, method="GET", json_data=None):
    """Helper function to call the FastAPI backend."""
    try:
        url = f"{API_BASE_URL}{endpoint}"
        if method == "GET":
            response = requests.get(url, timeout=10)
        else:
            response = requests.post(url, json=json_data, timeout=10)

        if response.status_code == 200:
            return response.json()
        else:
            return None
    except requests.exceptions.ConnectionError:
        return None
    except Exception:
        return None


# ============================================
# SIDEBAR NAVIGATION
# ============================================
with st.sidebar:
    st.markdown("## 🛒 SmartRetail")
    st.markdown("**Intelligence Platform**")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🏠 Home", "⚠️ Churn Risk", "📈 Sales Forecast",
         "👥 Customer Segments", "🎯 Recommendations"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("##### ⚡ Quick Stats")

    # Check API health
    health = call_api("/health")
    if health:
        st.success("API: Online")
        models = health.get("models_loaded", {})
        for model_name, loaded in models.items():
            icon = "✅" if loaded else "❌"
            st.caption(f"{icon} {model_name.replace('_', ' ').title()}")
    else:
        st.warning("API: Offline")
        st.caption("Start with: `uvicorn api.main:app --reload`")


# ============================================
# PAGE 1: HOME — KPI Dashboard
# ============================================
if page == "🏠 Home":
    st.markdown('<div class="main-title">SmartRetail Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">E-Commerce Analytics Platform — Real-time KPIs</div>', unsafe_allow_html=True)

    engine = get_engine()

    if engine:
        try:
            with engine.connect() as conn:
                # Total Revenue
                total_revenue = conn.execute(text(
                    "SELECT COALESCE(SUM(payment_value), 0) FROM order_payments"
                )).scalar()

                # Total Customers
                total_customers = conn.execute(text(
                    "SELECT COUNT(DISTINCT customer_unique_id) FROM customers"
                )).scalar()

                # Total Orders
                total_orders = conn.execute(text(
                    "SELECT COUNT(*) FROM orders WHERE order_status = 'delivered'"
                )).scalar()

                # Average Order Value
                avg_order_value = conn.execute(text(
                    """SELECT ROUND(AVG(order_total)::numeric, 2) FROM (
                        SELECT order_id, SUM(payment_value) as order_total 
                        FROM order_payments GROUP BY order_id
                    ) t"""
                )).scalar()

                # Average Review Score
                avg_review = conn.execute(text(
                    "SELECT ROUND(AVG(review_score)::numeric, 2) FROM order_reviews"
                )).scalar()

            # Display KPI cards
            st.markdown('<div class="section-header">📊 Key Performance Indicators</div>', unsafe_allow_html=True)

            col1, col2, col3, col4, col5 = st.columns(5)

            with col1:
                st.markdown(f'''
                <div class="kpi-card">
                    <div class="kpi-label">Total Revenue</div>
                    <div class="kpi-value">R$ {total_revenue:,.0f}</div>
                    <div class="kpi-delta">Olist Dataset</div>
                </div>
                ''', unsafe_allow_html=True)

            with col2:
                st.markdown(f'''
                <div class="kpi-card">
                    <div class="kpi-label">Customers</div>
                    <div class="kpi-value">{total_customers:,}</div>
                    <div class="kpi-delta">Unique buyers</div>
                </div>
                ''', unsafe_allow_html=True)

            with col3:
                st.markdown(f'''
                <div class="kpi-card">
                    <div class="kpi-label">Delivered Orders</div>
                    <div class="kpi-value">{total_orders:,}</div>
                    <div class="kpi-delta">Successfully fulfilled</div>
                </div>
                ''', unsafe_allow_html=True)

            with col4:
                st.markdown(f'''
                <div class="kpi-card">
                    <div class="kpi-label">Avg Order Value</div>
                    <div class="kpi-value">R$ {avg_order_value:,.2f}</div>
                    <div class="kpi-delta">Per transaction</div>
                </div>
                ''', unsafe_allow_html=True)

            with col5:
                st.markdown(f'''
                <div class="kpi-card">
                    <div class="kpi-label">Avg Review</div>
                    <div class="kpi-value">{avg_review}⭐</div>
                    <div class="kpi-delta">Customer satisfaction</div>
                </div>
                ''', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Revenue trend chart
            st.markdown('<div class="section-header">📈 Monthly Revenue Trend</div>', unsafe_allow_html=True)

            with engine.connect() as conn:
                monthly_rev = pd.read_sql(text("""
                    SELECT 
                        DATE_TRUNC('month', o.order_purchase_timestamp)::date AS month,
                        ROUND(SUM(p.payment_value)::numeric, 2) AS revenue,
                        COUNT(DISTINCT o.order_id) AS orders
                    FROM orders o
                    JOIN order_payments p ON o.order_id = p.order_id
                    WHERE o.order_status = 'delivered'
                    GROUP BY DATE_TRUNC('month', o.order_purchase_timestamp)
                    ORDER BY month
                """), conn)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=monthly_rev["month"],
                y=monthly_rev["revenue"],
                mode="lines+markers",
                name="Revenue",
                line=dict(color="#818cf8", width=3),
                marker=dict(size=6, color="#c084fc"),
                fill="tozeroy",
                fillcolor="rgba(129, 140, 248, 0.1)",
            ))
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Month",
                yaxis_title="Revenue (R$)",
                height=400,
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Order status distribution
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown('<div class="section-header">📦 Order Status Distribution</div>', unsafe_allow_html=True)
                with engine.connect() as conn:
                    status_df = pd.read_sql(text("""
                        SELECT order_status, COUNT(*) as count
                        FROM orders
                        GROUP BY order_status
                        ORDER BY count DESC
                    """), conn)

                colors = ["#818cf8", "#a78bfa", "#c084fc", "#e879f9", "#f472b6",
                          "#fb923c", "#fbbf24", "#34d399"]
                fig_status = px.pie(
                    status_df, values="count", names="order_status",
                    color_discrete_sequence=colors,
                    hole=0.5
                )
                fig_status.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=350,
                    margin=dict(l=20, r=20, t=20, b=20),
                )
                st.plotly_chart(fig_status, use_container_width=True)

            with col_b:
                st.markdown('<div class="section-header">🏆 Top Product Categories</div>', unsafe_allow_html=True)
                with engine.connect() as conn:
                    top_cats = pd.read_sql(text("""
                        SELECT 
                            COALESCE(pct.product_category_name_english, p.product_category_name, 'unknown') AS category,
                            COUNT(*) AS sales,
                            ROUND(SUM(oi.price)::numeric, 2) AS revenue
                        FROM order_items oi
                        JOIN products p ON oi.product_id = p.product_id
                        LEFT JOIN product_category_translation pct 
                            ON p.product_category_name = pct.product_category_name
                        GROUP BY category
                        ORDER BY sales DESC
                        LIMIT 10
                    """), conn)

                fig_cats = px.bar(
                    top_cats, x="sales", y="category", orientation="h",
                    color="revenue",
                    color_continuous_scale=["#4338ca", "#818cf8", "#c084fc"],
                )
                fig_cats.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=350,
                    margin=dict(l=20, r=20, t=20, b=20),
                    yaxis=dict(autorange="reversed"),
                    xaxis_title="Number of Sales",
                    yaxis_title="",
                    coloraxis_colorbar_title="Revenue",
                )
                st.plotly_chart(fig_cats, use_container_width=True)

        except Exception as error:
            st.error(f"Error loading data: {error}")
    else:
        st.warning("⚠️ Database not connected. Please check your .env credentials.")


# ============================================
# PAGE 2: CHURN RISK
# ============================================
elif page == "⚠️ Churn Risk":
    st.markdown('<div class="main-title">Churn Risk Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Identify customers who are likely to stop buying</div>', unsafe_allow_html=True)

    # Load churn predictions
    churn_csv = os.path.join("models", "saved", "churn_predictions.csv")
    if os.path.exists(churn_csv):
        churn_df = pd.read_csv(churn_csv)

        # Risk level filter
        st.markdown('<div class="section-header">🎛️ Filter by Risk Level</div>', unsafe_allow_html=True)
        risk_filter = st.multiselect(
            "Select risk levels to display:",
            options=["High", "Medium", "Low"],
            default=["High", "Medium"],
            label_visibility="collapsed"
        )

        filtered_df = churn_df[churn_df["risk_level"].isin(risk_filter)].copy()
        filtered_df = filtered_df.sort_values("churn_probability", ascending=False)

        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            high_count = len(churn_df[churn_df["risk_level"] == "High"])
            st.markdown(f'''
            <div class="kpi-card">
                <div class="kpi-label">🔴 High Risk</div>
                <div class="kpi-value" style="color: #ef4444; -webkit-text-fill-color: #ef4444;">{high_count:,}</div>
            </div>
            ''', unsafe_allow_html=True)

        with col2:
            med_count = len(churn_df[churn_df["risk_level"] == "Medium"])
            st.markdown(f'''
            <div class="kpi-card">
                <div class="kpi-label">🟡 Medium Risk</div>
                <div class="kpi-value" style="color: #f59e0b; -webkit-text-fill-color: #f59e0b;">{med_count:,}</div>
            </div>
            ''', unsafe_allow_html=True)

        with col3:
            low_count = len(churn_df[churn_df["risk_level"] == "Low"])
            st.markdown(f'''
            <div class="kpi-card">
                <div class="kpi-label">🟢 Low Risk</div>
                <div class="kpi-value" style="color: #22c55e; -webkit-text-fill-color: #22c55e;">{low_count:,}</div>
            </div>
            ''', unsafe_allow_html=True)

        with col4:
            avg_churn = churn_df["churn_probability"].mean()
            st.markdown(f'''
            <div class="kpi-card">
                <div class="kpi-label">Avg Churn Rate</div>
                <div class="kpi-value">{avg_churn:.1%}</div>
            </div>
            ''', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Churn probability distribution
        st.markdown('<div class="section-header">📊 Churn Probability Distribution</div>', unsafe_allow_html=True)

        fig_hist = px.histogram(
            churn_df, x="churn_probability", nbins=50,
            color="risk_level",
            color_discrete_map={"High": "#ef4444", "Medium": "#f59e0b", "Low": "#22c55e"},
            barmode="overlay", opacity=0.7,
        )
        fig_hist.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis_title="Churn Probability",
            yaxis_title="Number of Customers",
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        # Customer table
        st.markdown('<div class="section-header">📋 At-Risk Customers</div>', unsafe_allow_html=True)
        st.dataframe(
            filtered_df.head(100).style.format({"churn_probability": "{:.4f}"}),
            use_container_width=True,
            height=400,
        )

    else:
        st.warning("⚠️ Churn predictions not found. Run `python models/train_churn.py` first.")


# ============================================
# PAGE 3: SALES FORECAST
# ============================================
elif page == "📈 Sales Forecast":
    st.markdown('<div class="main-title">Sales Forecast</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Revenue predictions powered by Facebook Prophet</div>', unsafe_allow_html=True)

    actual_csv = os.path.join("models", "saved", "actual_revenue.csv")
    forecast_csv = os.path.join("models", "saved", "revenue_forecast.csv")

    if os.path.exists(actual_csv) and os.path.exists(forecast_csv):
        actual_df = pd.read_csv(actual_csv)
        actual_df["ds"] = pd.to_datetime(actual_df["ds"])

        forecast_full = pd.read_csv(forecast_csv)
        forecast_full["date"] = pd.to_datetime(forecast_full["date"])

        # Separate historical predictions from future forecast
        max_actual_date = actual_df["ds"].max()
        forecast_future = forecast_full[forecast_full["date"] > max_actual_date]

        st.markdown('<div class="section-header">📊 Forecast Metrics</div>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            total_pred = forecast_future["predicted_revenue"].sum()
            st.markdown(f'''
            <div class="kpi-card">
                <div class="kpi-label">Predicted Revenue (30d)</div>
                <div class="kpi-value">R$ {total_pred:,.0f}</div>
            </div>
            ''', unsafe_allow_html=True)

        with col2:
            avg_daily = forecast_future["predicted_revenue"].mean()
            st.markdown(f'''
            <div class="kpi-card">
                <div class="kpi-label">Avg Daily Revenue</div>
                <div class="kpi-value">R$ {avg_daily:,.0f}</div>
            </div>
            ''', unsafe_allow_html=True)

        with col3:
            last_month_rev = actual_df.tail(30)["y"].sum()
            st.markdown(f'''
            <div class="kpi-card">
                <div class="kpi-label">Last 30 Days (Actual)</div>
                <div class="kpi-value">R$ {last_month_rev:,.0f}</div>
            </div>
            ''', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Main forecast chart
        st.markdown('<div class="section-header">📈 Actual vs Forecasted Revenue</div>', unsafe_allow_html=True)

        fig = go.Figure()

        # Actual revenue
        fig.add_trace(go.Scatter(
            x=actual_df["ds"],
            y=actual_df["y"],
            mode="lines",
            name="Actual Revenue",
            line=dict(color="#818cf8", width=1.5),
            opacity=0.7,
        ))

        # Forecast
        fig.add_trace(go.Scatter(
            x=forecast_future["date"],
            y=forecast_future["predicted_revenue"],
            mode="lines+markers",
            name="Forecast",
            line=dict(color="#c084fc", width=3, dash="dot"),
            marker=dict(size=4),
        ))

        # Confidence interval
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast_future["date"], forecast_future["date"][::-1]]),
            y=pd.concat([forecast_future["upper_bound"], forecast_future["lower_bound"][::-1]]),
            fill="toself",
            fillcolor="rgba(192, 132, 252, 0.1)",
            line=dict(color="rgba(192, 132, 252, 0.3)"),
            name="95% Confidence Interval",
        ))

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=500,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis_title="Date",
            yaxis_title="Revenue (R$)",
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        st.plotly_chart(fig, use_container_width=True)

        # Forecast data table
        with st.expander("📋 View Forecast Data"):
            st.dataframe(
                forecast_future.style.format({
                    "predicted_revenue": "R$ {:.2f}",
                    "lower_bound": "R$ {:.2f}",
                    "upper_bound": "R$ {:.2f}",
                }),
                use_container_width=True,
            )

    else:
        st.warning("⚠️ Forecast data not found. Run `python models/train_forecast.py` first.")


# ============================================
# PAGE 4: CUSTOMER SEGMENTS
# ============================================
elif page == "👥 Customer Segments":
    st.markdown('<div class="main-title">Customer Segments</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">RFM-based customer segmentation analysis</div>', unsafe_allow_html=True)

    engine = get_engine()

    if engine:
        try:
            with engine.connect() as conn:
                rfm_query = """
                WITH customer_orders AS (
                    SELECT
                        c.customer_unique_id,
                        MAX(o.order_purchase_timestamp) AS last_purchase_date,
                        COUNT(DISTINCT o.order_id) AS order_count,
                        SUM(p.payment_value) AS total_spend
                    FROM customers c
                    JOIN orders o ON c.customer_id = o.customer_id
                    JOIN order_payments p ON o.order_id = p.order_id
                    WHERE o.order_status = 'delivered'
                    GROUP BY c.customer_unique_id
                ),
                rfm_raw AS (
                    SELECT
                        customer_unique_id,
                        EXTRACT(DAY FROM (
                            (SELECT MAX(order_purchase_timestamp) FROM orders) - last_purchase_date
                        )) AS recency_days,
                        order_count AS frequency,
                        ROUND(total_spend::numeric, 2) AS monetary
                    FROM customer_orders
                ),
                rfm_scored AS (
                    SELECT *,
                        NTILE(5) OVER (ORDER BY recency_days DESC) AS r_score,
                        NTILE(5) OVER (ORDER BY frequency ASC) AS f_score,
                        NTILE(5) OVER (ORDER BY monetary ASC) AS m_score
                    FROM rfm_raw WHERE monetary > 0
                )
                SELECT *,
                    (r_score + f_score + m_score) AS rfm_total,
                    CASE
                        WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN 'Champions'
                        WHEN r_score >= 4 AND f_score >= 2 THEN 'Loyal'
                        WHEN r_score >= 3 AND f_score >= 3 THEN 'Potential Loyalists'
                        WHEN r_score >= 4 AND f_score <= 2 THEN 'New Customers'
                        WHEN r_score <= 2 AND f_score >= 3 THEN 'At Risk'
                        WHEN r_score <= 2 AND f_score <= 2 THEN 'Hibernating'
                        ELSE 'Need Attention'
                    END AS segment
                FROM rfm_scored
                LIMIT 10000
                """

                rfm_df = pd.read_sql(text(rfm_query), conn)

            # Segment counts
            st.markdown('<div class="section-header">📊 Segment Distribution</div>', unsafe_allow_html=True)

            segment_counts = rfm_df["segment"].value_counts().reset_index()
            segment_counts.columns = ["Segment", "Count"]

            segment_colors = {
                "Champions": "#22c55e",
                "Loyal": "#818cf8",
                "Potential Loyalists": "#a78bfa",
                "New Customers": "#38bdf8",
                "At Risk": "#f59e0b",
                "Hibernating": "#ef4444",
                "Need Attention": "#fb923c",
            }

            cols = st.columns(len(segment_counts))
            for idx, (_, row) in enumerate(segment_counts.iterrows()):
                color = segment_colors.get(row["Segment"], "#818cf8")
                with cols[idx % len(cols)]:
                    st.markdown(f'''
                    <div class="kpi-card" style="border-color: {color}40;">
                        <div class="kpi-label">{row["Segment"]}</div>
                        <div class="kpi-value" style="-webkit-text-fill-color: {color};">{row["Count"]:,}</div>
                    </div>
                    ''', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # RFM Scatter Plot
            st.markdown('<div class="section-header">🎯 RFM Scatter Plot</div>', unsafe_allow_html=True)

            fig_rfm = px.scatter(
                rfm_df.sample(min(5000, len(rfm_df)), random_state=42),
                x="recency_days",
                y="monetary",
                size="frequency",
                color="segment",
                color_discrete_map=segment_colors,
                hover_data=["customer_unique_id", "r_score", "f_score", "m_score"],
                size_max=20,
                opacity=0.7,
            )
            fig_rfm.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=500,
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis_title="Recency (days since last purchase)",
                yaxis_title="Monetary (total spend R$)",
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_rfm, use_container_width=True)

            # Segment summary table
            st.markdown('<div class="section-header">📋 Segment Summary Statistics</div>', unsafe_allow_html=True)

            segment_summary = rfm_df.groupby("segment").agg(
                customers=("customer_unique_id", "count"),
                avg_recency=("recency_days", "mean"),
                avg_frequency=("frequency", "mean"),
                avg_monetary=("monetary", "mean"),
            ).round(2).reset_index()

            st.dataframe(segment_summary, use_container_width=True)

        except Exception as error:
            st.error(f"Error loading RFM data: {error}")
    else:
        st.warning("⚠️ Database not connected.")


# ============================================
# PAGE 5: RECOMMENDATIONS
# ============================================
elif page == "🎯 Recommendations":
    st.markdown('<div class="main-title">Product Recommendations</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">AI-powered product suggestions based on purchase history</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">🔍 Enter Customer ID</div>', unsafe_allow_html=True)

    # Load recommendation model to get sample customer IDs
    reco_path = os.path.join("models", "saved", "reco_model.pkl")

    if os.path.exists(reco_path):
        import joblib
        reco_model = joblib.load(reco_path)
        sample_customers = list(reco_model["customer_products"].keys())[:10]

        st.info(f"💡 Sample customer IDs you can try: `{sample_customers[0]}`, `{sample_customers[1]}`, `{sample_customers[2]}`")

        customer_id = st.text_input(
            "Customer ID:",
            value=sample_customers[0] if sample_customers else "",
            placeholder="Enter customer_unique_id...",
        )

        if st.button("🔍 Get Recommendations", type="primary", use_container_width=True):
            if customer_id:
                # Try API first, fallback to direct model
                api_result = call_api(f"/recommend/{customer_id}")

                if api_result:
                    recommendations = api_result.get("recommendations", [])
                else:
                    # Direct model inference
                    from models.train_recommendations import get_recommendations
                    recs = get_recommendations(reco_model, customer_id, top_n=5)
                    recommendations = [
                        {"product_id": pid, "category": cat, "similarity_score": score}
                        for pid, cat, score in recs
                    ]

                if recommendations:
                    st.markdown(f'<div class="section-header">🎯 Top {len(recommendations)} Recommendations</div>', unsafe_allow_html=True)

                    for idx, rec in enumerate(recommendations, 1):
                        score_pct = rec["similarity_score"] * 100
                        st.markdown(f'''
                        <div class="product-card">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <div>
                                    <div class="product-category">#{idx} — {rec["category"].replace("_", " ").title()}</div>
                                    <div class="product-score">Product ID: {rec["product_id"][:20]}...</div>
                                </div>
                                <div>
                                    <div class="kpi-value" style="font-size: 1.5rem;">{score_pct:.1f}%</div>
                                    <div style="color: #94a3b8; font-size: 0.75rem; text-align: center;">match</div>
                                </div>
                            </div>
                        </div>
                        ''', unsafe_allow_html=True)
                else:
                    st.warning("No recommendations found for this customer.")
            else:
                st.warning("Please enter a customer ID.")

        # Show customer's purchase history
        if customer_id and customer_id in reco_model.get("customer_products", {}):
            with st.expander("📋 Customer's Purchase History"):
                purchased = reco_model["customer_products"][customer_id]
                categories = reco_model["product_categories"]

                history = pd.DataFrame({
                    "Product ID": purchased,
                    "Category": [categories.get(pid, "Unknown") for pid in purchased]
                })
                st.dataframe(history, use_container_width=True)

    else:
        st.warning("⚠️ Recommendation model not found. Run `python models/train_recommendations.py` first.")
