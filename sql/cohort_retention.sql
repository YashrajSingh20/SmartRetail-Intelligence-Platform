-- ============================================
-- SmartRetail Intelligence — Cohort Retention Analysis
-- ============================================
-- A cohort is a group of customers who first purchased in the same month.
-- Retention tracks what percentage of each cohort comes back
-- to purchase again in the following months.
--
-- Example: Of customers who first bought in Jan 2017,
-- what % bought again in Feb, Mar, Apr, etc.?
--
-- This helps answer: "Are we keeping our customers over time?"
-- ============================================

WITH first_purchase AS (
    -- Step 1: Find each customer's FIRST purchase month (their cohort)
    SELECT
        c.customer_unique_id,
        DATE_TRUNC('month', MIN(o.order_purchase_timestamp)) AS cohort_month
    FROM customers c
    JOIN orders o ON c.customer_id = o.customer_id
    WHERE o.order_status NOT IN ('canceled')
    GROUP BY c.customer_unique_id
),

customer_activity AS (
    -- Step 2: Get every month each customer made a purchase
    SELECT DISTINCT
        c.customer_unique_id,
        DATE_TRUNC('month', o.order_purchase_timestamp) AS activity_month
    FROM customers c
    JOIN orders o ON c.customer_id = o.customer_id
    WHERE o.order_status NOT IN ('canceled')
),

cohort_data AS (
    -- Step 3: Calculate the "month number" for each activity
    -- Month 0 = first purchase month, Month 1 = next month, etc.
    SELECT
        fp.cohort_month,
        ca.activity_month,
        EXTRACT(YEAR FROM AGE(ca.activity_month, fp.cohort_month)) * 12 +
        EXTRACT(MONTH FROM AGE(ca.activity_month, fp.cohort_month)) AS month_number,
        COUNT(DISTINCT fp.customer_unique_id) AS customer_count
    FROM first_purchase fp
    JOIN customer_activity ca ON fp.customer_unique_id = ca.customer_unique_id
    GROUP BY fp.cohort_month, ca.activity_month
),

cohort_sizes AS (
    -- Step 4: Count how many customers are in each cohort (Month 0 size)
    SELECT
        cohort_month,
        customer_count AS cohort_size
    FROM cohort_data
    WHERE month_number = 0
)

-- Step 5: Calculate retention rate as percentage of original cohort
SELECT
    TO_CHAR(cd.cohort_month, 'YYYY-MM') AS cohort,
    cs.cohort_size,
    cd.month_number,
    cd.customer_count AS retained_customers,
    ROUND(
        100.0 * cd.customer_count / NULLIF(cs.cohort_size, 0), 
        2
    ) AS retention_rate_pct
FROM cohort_data cd
JOIN cohort_sizes cs ON cd.cohort_month = cs.cohort_month
WHERE cd.month_number <= 12  -- Show up to 12 months of retention
ORDER BY cd.cohort_month, cd.month_number;
