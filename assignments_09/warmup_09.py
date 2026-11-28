import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from postgrest.exceptions import APIError
from supabase import create_client


# --- Supabase Connection ---

# Q1: The SDK needs the Project URL from the dashboard's Connect dialog and
# the anon or publishable API key from Settings > API Keys. Loading them from
# an ignored .env file keeps credentials out of source and Git history.


# Q2
def get_client():
    load_dotenv(Path(__file__).with_name(".env"))
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    missing = [name for name, value in (("SUPABASE_URL", url), ("SUPABASE_KEY", key)) if not value]
    if missing:
        raise ValueError(f"Set {', '.join(missing)} in assignments_09/.env or the environment.")
    return create_client(url, key)


# Q3: Row Level Security uses PostgreSQL policies to decide which rows a role
# can read or change. The course calls for disabling it so the weather scripts
# can use the public API key without setting up user authentication or policies.
# A multi-user app should keep RLS enabled so each user can access only their
# own records.

# --- supabase-py CRUD ---


# Q1: A second insert on the same day violates the primary key on date.
# Using upsert with on_conflict="date" makes reruns update that row.
def insert_test_record(supabase):
    record = {
        "date": datetime.now(ZoneInfo("America/New_York")).date().isoformat(),
        "temperature_2m_max": 12.5,
        "temperature_2m_min": 4.3,
        "precipitation_sum": 1.2,
        "wind_speed_10m_max": 18.0,
    }
    return supabase.table("weather_raw").insert(record).execute().data[0]


# Q2
def get_records_by_date_range(supabase, start, end):
    rows = []
    while True:
        page = (
            supabase.table("weather_raw")
            .select("*")
            .gte("date", start)
            .lte("date", end)
            .order("date")
            .range(len(rows), len(rows) + 499)
            .execute()
            .data
        )
        if not page:
            return rows
        rows.extend(page)


# Q3: Insert creates a new record and raises a duplicate-key error if it
# already exists. I would use it for a new reading where a duplicate signals
# a mistake. Upsert inserts a missing record or updates an existing one, which
# fits an archive backfill that I might run more than once.
def safe_upsert(supabase, records):
    if not records:
        print("Upserted 0 rows.")
        return
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date", count="exact", returning="minimal", default_to_null=False)
        .execute()
    )
    print(f"Upserted {response.count} rows.")


# --- Idempotency ---

# Q1: An idempotent pipeline leaves the same data after repeated runs. If an
# insert-only job crashed halfway through loading January, a restart would hit
# a duplicate date and could stop before reaching February. An upsert lets
# the restart update January's existing dates and finish the remaining work.


def main():
    supabase = get_client()
    today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    try:
        today = insert_test_record(supabase)["date"]
        print(f"Inserted the practice row for {today}.")
    except APIError as exc:
        if exc.code != "23505":
            raise
        print(f"A row for {today} already exists.")
    print(get_records_by_date_range(supabase, today, today))


if __name__ == "__main__":
    main()
