-- Query 1: Row count and date range
SELECT COUNT(*) AS total_rows, MIN(date) AS earliest_date, MAX(date) AS latest_date
FROM weather_raw;

-- Result from local PostgreSQL:
-- total_rows | earliest_date | latest_date
-- 366        | 2023-01-01    | 2026-11-28

-- Query 2: Rows with at least one missing weather value
SELECT COUNT(*) AS rows_with_missing_weather
FROM weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum IS NULL
   OR wind_speed_10m_max IS NULL;

-- Result from local PostgreSQL:
-- rows_with_missing_weather
-- 0

-- The local SQL row count and date range match the Python verification.
-- The 365 archive dates cover 2023-01-01 through 2023-12-31. The warmup
-- inserted one additional row dated 2026-11-28, which is the latest date.
-- Hosted results are pending because the Supabase Data API could not find
-- public.weather_raw. Run both queries in the Supabase SQL Editor after loading.
