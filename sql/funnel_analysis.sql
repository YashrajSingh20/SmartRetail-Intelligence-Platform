-- ============================================
-- SmartRetail Intelligence — Order Funnel Analysis
-- ============================================
-- A funnel shows how orders flow through different stages.
-- At each stage, some orders "drop off" (don't proceed).
--
-- The Olist dataset doesn't have browsing/session data,
-- so we track the ORDER FULFILLMENT funnel:
--   Stage 1: Orders Created (all orders placed)
--   Stage 2: Orders Approved (payment approved)
--   Stage 3: Orders Shipped (handed to carrier)
--   Stage 4: Orders Delivered (received by customer)
--
-- We also calculate the conversion rate at each stage
-- and the average time between stages.
-- ============================================

-- ---- OVERALL FUNNEL ----
WITH funnel_stages AS (
    SELECT
        COUNT(*) AS total_orders,
        
        -- Stage 1: All orders
        COUNT(*) AS orders_created,
        
        -- Stage 2: Orders that got approved
        COUNT(CASE WHEN order_approved_at IS NOT NULL THEN 1 END) AS orders_approved,
        
        -- Stage 3: Orders that were shipped
        COUNT(CASE WHEN order_delivered_carrier_date IS NOT NULL THEN 1 END) AS orders_shipped,
        
        -- Stage 4: Orders that were delivered
        COUNT(CASE WHEN order_delivered_customer_date IS NOT NULL THEN 1 END) AS orders_delivered,
        
        -- Orders that were canceled
        COUNT(CASE WHEN order_status = 'canceled' THEN 1 END) AS orders_canceled
    FROM orders
)

SELECT
    orders_created AS "Stage 1: Created",
    orders_approved AS "Stage 2: Approved",
    ROUND(100.0 * orders_approved / NULLIF(orders_created, 0), 2) AS "Approved Rate %",
    orders_shipped AS "Stage 3: Shipped",
    ROUND(100.0 * orders_shipped / NULLIF(orders_approved, 0), 2) AS "Shipped Rate %",
    orders_delivered AS "Stage 4: Delivered",
    ROUND(100.0 * orders_delivered / NULLIF(orders_shipped, 0), 2) AS "Delivered Rate %",
    orders_canceled AS "Canceled",
    ROUND(100.0 * orders_delivered / NULLIF(orders_created, 0), 2) AS "Overall Conversion %"
FROM funnel_stages;


-- ---- MONTHLY FUNNEL (uncomment to use) ----
-- Shows how the funnel performance changes month by month
/*
SELECT
    DATE_TRUNC('month', order_purchase_timestamp)::date AS month,
    COUNT(*) AS orders_created,
    COUNT(CASE WHEN order_approved_at IS NOT NULL THEN 1 END) AS orders_approved,
    COUNT(CASE WHEN order_delivered_carrier_date IS NOT NULL THEN 1 END) AS orders_shipped,
    COUNT(CASE WHEN order_delivered_customer_date IS NOT NULL THEN 1 END) AS orders_delivered,
    COUNT(CASE WHEN order_status = 'canceled' THEN 1 END) AS orders_canceled,
    ROUND(100.0 * COUNT(CASE WHEN order_delivered_customer_date IS NOT NULL THEN 1 END) 
        / NULLIF(COUNT(*), 0), 2) AS overall_conversion_pct
FROM orders
GROUP BY DATE_TRUNC('month', order_purchase_timestamp)
ORDER BY month;
*/


-- ---- AVERAGE TIME BETWEEN STAGES ----
-- How long does each stage take on average?
SELECT
    ROUND(AVG(EXTRACT(EPOCH FROM (order_approved_at - order_purchase_timestamp)) / 3600)::numeric, 1) 
        AS avg_hours_to_approve,
    ROUND(AVG(EXTRACT(EPOCH FROM (order_delivered_carrier_date - order_approved_at)) / 3600)::numeric, 1) 
        AS avg_hours_to_ship,
    ROUND(AVG(EXTRACT(EPOCH FROM (order_delivered_customer_date - order_delivered_carrier_date)) / 24 / 3600)::numeric, 1) 
        AS avg_days_to_deliver,
    ROUND(AVG(EXTRACT(EPOCH FROM (order_delivered_customer_date - order_purchase_timestamp)) / 24 / 3600)::numeric, 1) 
        AS avg_days_total
FROM orders
WHERE order_status = 'delivered'
    AND order_approved_at IS NOT NULL
    AND order_delivered_carrier_date IS NOT NULL
    AND order_delivered_customer_date IS NOT NULL;
