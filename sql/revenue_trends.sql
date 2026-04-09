-- ============================================
-- SmartRetail Intelligence — Revenue Trends
-- ============================================
-- This query calculates revenue at three time scales:
-- 1. Daily revenue (for detailed trends)
-- 2. Weekly revenue (for smoothed trends)
-- 3. Monthly revenue (for big-picture view)
--
-- Revenue = sum of all payment values for delivered orders
-- ============================================

-- ---- DAILY REVENUE ----
-- Shows revenue for each day. Useful for spotting spikes and dips.
SELECT
    DATE(o.order_purchase_timestamp) AS revenue_date,
    'daily' AS time_period,
    COUNT(DISTINCT o.order_id) AS order_count,
    COUNT(DISTINCT o.customer_id) AS customer_count,
    ROUND(SUM(p.payment_value)::numeric, 2) AS total_revenue,
    ROUND(AVG(p.payment_value)::numeric, 2) AS avg_order_value
FROM orders o
JOIN order_payments p ON o.order_id = p.order_id
WHERE o.order_status = 'delivered'
GROUP BY DATE(o.order_purchase_timestamp)

UNION ALL

-- ---- WEEKLY REVENUE ----
-- Shows revenue grouped by week. Smooths out daily fluctuations.
SELECT
    DATE_TRUNC('week', o.order_purchase_timestamp)::date AS revenue_date,
    'weekly' AS time_period,
    COUNT(DISTINCT o.order_id) AS order_count,
    COUNT(DISTINCT o.customer_id) AS customer_count,
    ROUND(SUM(p.payment_value)::numeric, 2) AS total_revenue,
    ROUND(AVG(p.payment_value)::numeric, 2) AS avg_order_value
FROM orders o
JOIN order_payments p ON o.order_id = p.order_id
WHERE o.order_status = 'delivered'
GROUP BY DATE_TRUNC('week', o.order_purchase_timestamp)

UNION ALL

-- ---- MONTHLY REVENUE ----
-- Shows revenue grouped by month. Best for high-level reporting.
SELECT
    DATE_TRUNC('month', o.order_purchase_timestamp)::date AS revenue_date,
    'monthly' AS time_period,
    COUNT(DISTINCT o.order_id) AS order_count,
    COUNT(DISTINCT o.customer_id) AS customer_count,
    ROUND(SUM(p.payment_value)::numeric, 2) AS total_revenue,
    ROUND(AVG(p.payment_value)::numeric, 2) AS avg_order_value
FROM orders o
JOIN order_payments p ON o.order_id = p.order_id
WHERE o.order_status = 'delivered'
GROUP BY DATE_TRUNC('month', o.order_purchase_timestamp)

ORDER BY time_period, revenue_date;
