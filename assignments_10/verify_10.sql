-- Query 1: Dates with no enrichment
SELECT raw.date
FROM weather_raw AS raw
LEFT JOIN weather_enriched AS enriched ON raw.date = enriched.date
WHERE enriched.date IS NULL
ORDER BY raw.date;

-- Before the first flow run, executed in PostgreSQL on a snapshot of
-- the live Supabase tables taken while weather_enriched was empty.
-- missing_dates | first_date | last_date
-- 366           | 2023-01-01 | 2026-11-28

-- After: 0 missing dates. There is no first or last date.

-- Query 2: Day counts by running classification
SELECT good_for_running, COUNT(*) AS day_count
FROM weather_enriched
GROUP BY good_for_running
ORDER BY good_for_running;

-- Result:
-- good_for_running | day_count
-- false            | 226
-- true             | 140

-- Missing dates went from 366 to 0, so the next incremental read found
-- all 366 dates already enriched and submitted zero rows for upsert.
-- Query 2's 140 good days match the Python verification count.
