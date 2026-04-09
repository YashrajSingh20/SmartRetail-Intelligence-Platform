-- ============================================
-- SmartRetail Intelligence — RFM Analysis
-- ============================================
-- RFM stands for Recency, Frequency, Monetary
-- It's a popular way to segment customers into groups:
--   Recency:  How recently did they buy? (lower = better)
--   Frequency: How often do they buy? (higher = better)
--   Monetary:  How much do they spend? (higher = better)
--
-- Each customer gets a score from 1-5 for each metric,
-- then we combine them into segments like "Champions" or "At Risk"
-- ============================================

WITH customer_orders AS (
    -- Step 1: Get each customer's last order date, order count, and total spend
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
    -- Step 2: Calculate R, F, M values
    -- Recency = days between customer's last purchase and the dataset's latest date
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
    -- Step 3: Assign scores 1-5 using NTILE (splits into 5 equal groups)
    -- For Recency: lower days = more recent = higher score (so we reverse it)
    -- For Frequency & Monetary: higher = better = higher score
    SELECT
        customer_unique_id,
        recency_days,
        frequency,
        monetary,
        NTILE(5) OVER (ORDER BY recency_days DESC) AS recency_score,
        NTILE(5) OVER (ORDER BY frequency ASC) AS frequency_score,
        NTILE(5) OVER (ORDER BY monetary ASC) AS monetary_score
    FROM rfm_raw
    WHERE monetary > 0
)

-- Step 4: Combine scores and assign customer segments
SELECT
    customer_unique_id,
    recency_days,
    frequency,
    monetary,
    recency_score,
    frequency_score,
    monetary_score,
    (recency_score + frequency_score + monetary_score) AS rfm_total,
    CASE
        WHEN recency_score >= 4 AND frequency_score >= 4 AND monetary_score >= 4
            THEN 'Champions'
        WHEN recency_score >= 4 AND frequency_score >= 2
            THEN 'Loyal Customers'
        WHEN recency_score >= 3 AND frequency_score >= 3
            THEN 'Potential Loyalists'
        WHEN recency_score >= 4 AND frequency_score <= 2
            THEN 'New Customers'
        WHEN recency_score >= 3 AND frequency_score <= 2
            THEN 'Promising'
        WHEN recency_score <= 2 AND frequency_score >= 3 AND monetary_score >= 3
            THEN 'At Risk'
        WHEN recency_score <= 2 AND frequency_score >= 4 AND monetary_score >= 4
            THEN 'Cant Lose Them'
        WHEN recency_score <= 2 AND frequency_score <= 2
            THEN 'Hibernating'
        ELSE 'Need Attention'
    END AS customer_segment
FROM rfm_scored
ORDER BY rfm_total DESC;
