-- ============================================================================
-- Retail Demand & Sales Intelligence Platform
-- Phase 1: Core KPI & Multi-Dimensional Analytical SQL Queries
-- ============================================================================

-- Query 1: Overall Executive Business KPIs (Open Store Days)
SELECT
    COUNT(*)                                                AS total_open_store_days,
    COUNT(DISTINCT store_id)                                AS active_stores,
    SUM(sales)                                              AS total_revenue,
    SUM(customers)                                          AS total_customers,
    ROUND(AVG(sales), 2)                                    AS avg_daily_sales_per_store,
    ROUND(CAST(SUM(sales) AS REAL) / NULLIF(SUM(customers), 0), 2) AS avg_revenue_per_customer
FROM sales
WHERE open = 1;


-- Query 2: Sales & KPI Breakdown by Store Type and Assortment
SELECT
    st.store_type,
    st.assortment,
    COUNT(DISTINCT st.store_id)                             AS store_count,
    SUM(s.sales)                                            AS total_revenue,
    ROUND(AVG(s.sales), 2)                                  AS avg_daily_sales,
    ROUND(CAST(SUM(s.sales) AS REAL) / NULLIF(SUM(s.customers), 0), 2) AS avg_spend_per_customer
FROM sales s
JOIN stores st ON s.store_id = st.store_id
WHERE s.open = 1
GROUP BY st.store_type, st.assortment
ORDER BY total_revenue DESC;


-- Query 3: Top 10 Highest-Performing Stores
SELECT
    s.store_id,
    st.store_type,
    st.assortment,
    SUM(s.sales)                                            AS total_revenue,
    SUM(s.customers)                                        AS total_customers,
    ROUND(AVG(s.sales), 2)                                  AS avg_daily_sales
FROM sales s
JOIN stores st ON s.store_id = st.store_id
WHERE s.open = 1
GROUP BY s.store_id, st.store_type, st.assortment
ORDER BY total_revenue DESC
LIMIT 10;


-- Query 4: Bottom 10% Underperforming Stores (Business KPI: Inventory & Store Rationalization)
WITH store_perf AS (
    SELECT
        s.store_id,
        st.store_type,
        st.assortment,
        SUM(s.sales)         AS total_revenue,
        ROUND(AVG(s.sales), 2) AS avg_daily_sales,
        NTILE(10) OVER (ORDER BY SUM(s.sales) ASC) AS revenue_decile
    FROM sales s
    JOIN stores st ON s.store_id = st.store_id
    WHERE s.open = 1
    GROUP BY s.store_id, st.store_type, st.assortment
)
SELECT
    store_id,
    store_type,
    assortment,
    total_revenue,
    avg_daily_sales
FROM store_perf
WHERE revenue_decile = 1
ORDER BY total_revenue ASC;


-- Query 5: Monthly Revenue Trend & Month-over-Month (MoM) Growth Rate
WITH monthly_sales AS (
    SELECT
        SUBSTR(sale_date, 1, 7) AS year_month,
        SUM(sales)              AS monthly_revenue,
        SUM(customers)          AS monthly_customers,
        ROUND(AVG(sales), 2)    AS avg_daily_sales
    FROM sales
    WHERE open = 1
    GROUP BY SUBSTR(sale_date, 1, 7)
)
SELECT
    year_month,
    monthly_revenue,
    monthly_customers,
    avg_daily_sales,
    LAG(monthly_revenue) OVER (ORDER BY year_month) AS prev_month_revenue,
    ROUND(
        100.0 * (monthly_revenue - LAG(monthly_revenue) OVER (ORDER BY year_month))
        / NULLIF(LAG(monthly_revenue) OVER (ORDER BY year_month), 0),
        2
    ) AS mom_growth_pct
FROM monthly_sales
ORDER BY year_month;


-- Query 6: Promo Effectiveness Analysis (Promo vs. Non-Promo Lift)
SELECT
    promo,
    COUNT(*)                                                AS open_store_days,
    SUM(sales)                                              AS total_revenue,
    ROUND(AVG(sales), 2)                                    AS avg_daily_sales,
    ROUND(AVG(customers), 2)                                AS avg_daily_customers,
    ROUND(CAST(SUM(sales) AS REAL) / NULLIF(SUM(customers), 0), 2) AS avg_spend_per_customer
FROM sales
WHERE open = 1
GROUP BY promo
ORDER BY promo DESC;


-- Query 7: Day-of-Week Seasonality Pattern
SELECT
    day_of_week,
    COUNT(*)                                                AS open_store_days,
    SUM(sales)                                              AS total_revenue,
    ROUND(AVG(sales), 2)                                    AS avg_daily_sales,
    ROUND(AVG(customers), 2)                                AS avg_daily_customers
FROM sales
WHERE open = 1
GROUP BY day_of_week
ORDER BY day_of_week;
