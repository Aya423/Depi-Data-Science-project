-- ============================================================================
-- Retail Demand & Sales Intelligence Platform
-- Phase 1: Relational Database Schema (SQLite / ANSI SQL Compatible)
-- ============================================================================

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS test_sales;
DROP TABLE IF EXISTS sales;
DROP TABLE IF EXISTS stores;

-- 1. Stores Dimension Table (from store.csv)
CREATE TABLE stores (
    store_id                    INTEGER PRIMARY KEY,
    store_type                  TEXT    NOT NULL CHECK (store_type IN ('a', 'b', 'c', 'd')),
    assortment                  TEXT    NOT NULL CHECK (assortment IN ('a', 'b', 'c')),
    competition_distance        REAL    CHECK (competition_distance IS NULL OR competition_distance >= 0),
    competition_open_since_month INTEGER CHECK (competition_open_since_month IS NULL OR (competition_open_since_month BETWEEN 1 AND 12)),
    competition_open_since_year  INTEGER,
    promo2                      INTEGER NOT NULL CHECK (promo2 IN (0, 1)),
    promo2_since_week           INTEGER CHECK (promo2_since_week IS NULL OR (promo2_since_week BETWEEN 1 AND 53)),
    promo2_since_year           INTEGER,
    promo_interval              TEXT
);

-- 2. Historical Sales Fact Table (from train.csv)
CREATE TABLE sales (
    sale_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    store_id       INTEGER NOT NULL,
    day_of_week    INTEGER NOT NULL CHECK (day_of_week BETWEEN 1 AND 7),
    sale_date      TEXT    NOT NULL, -- ISO-8601 format: YYYY-MM-DD
    sales          INTEGER NOT NULL CHECK (sales >= 0),
    customers      INTEGER NOT NULL CHECK (customers >= 0),
    open           INTEGER NOT NULL CHECK (open IN (0, 1)),
    promo          INTEGER NOT NULL CHECK (promo IN (0, 1)),
    state_holiday  TEXT    NOT NULL CHECK (state_holiday IN ('0', 'a', 'b', 'c')),
    school_holiday INTEGER NOT NULL CHECK (school_holiday IN (0, 1)),
    FOREIGN KEY (store_id) REFERENCES stores(store_id)
);

-- 3. Future/Test Sales Staging Table (from test.csv)
CREATE TABLE test_sales (
    id             INTEGER PRIMARY KEY,
    store_id       INTEGER NOT NULL,
    day_of_week    INTEGER NOT NULL CHECK (day_of_week BETWEEN 1 AND 7),
    sale_date      TEXT    NOT NULL,
    open           INTEGER CHECK (open IS NULL OR open IN (0, 1)),
    promo          INTEGER NOT NULL CHECK (promo IN (0, 1)),
    state_holiday  TEXT    NOT NULL CHECK (state_holiday IN ('0', 'a', 'b', 'c')),
    school_holiday INTEGER NOT NULL CHECK (school_holiday IN (0, 1)),
    FOREIGN KEY (store_id) REFERENCES stores(store_id)
);

-- ============================================================================
-- Indexes for Query Performance (Target: < 1 second aggregation latency)
-- ============================================================================
CREATE INDEX idx_sales_store_id      ON sales(store_id);
CREATE INDEX idx_sales_date          ON sales(sale_date);
CREATE INDEX idx_sales_store_date    ON sales(store_id, sale_date);
CREATE INDEX idx_sales_open_promo    ON sales(open, promo);
CREATE INDEX idx_stores_type_assort  ON stores(store_type, assortment);
CREATE INDEX idx_test_sales_store    ON test_sales(store_id);
