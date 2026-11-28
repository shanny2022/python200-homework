# Week 9: Data in the Cloud
# Video link: https://docs.google.com/document/d/1PcpSSt7h1ULouM_yaIQJ_9w9LTzheYe2z-3sGdAHHfw/edit?usp=drive_link


from datetime import date, timedelta
from pprint import pprint

import requests

from warmup_09 import get_client, safe_upsert


START = date(2023, 1, 1)
END = date(2023, 12, 31)
VERIFY_DATE = date(2023, 7, 4)
WEATHER_FIELDS = (
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
)


def extract_weather():
    response = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": 40.7128,
            "longitude": -74.0060,
            "start_date": START.isoformat(),
            "end_date": END.isoformat(),
            "daily": ",".join(WEATHER_FIELDS),
            "timezone": "America/New_York",
            "temperature_unit": "celsius",
            "precipitation_unit": "mm",
            "wind_speed_unit": "kmh",
        },
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    print(f"Open-Meteo returned {len(payload['daily']['time'])} daily readings for New York City.")
    print(f"Units: {payload['daily_units']}")
    return payload["daily"]


def to_records(daily):
    # Expected and received 365 days in hosted verification. Missing dates
    # would suggest a partial response or an API gap.
    expected_dates = [
        (START + timedelta(days=offset)).isoformat()
        for offset in range((END - START).days + 1)
    ]
    dates = daily["time"]
    if dates != expected_dates:
        raise ValueError(f"Expected all 365 dates in 2023 in order, received {len(dates)}.")
    rows = zip(dates, *(daily[field] for field in WEATHER_FIELDS), strict=True)
    return [dict(zip(("date", *WEATHER_FIELDS), row)) for row in rows]


def verify_load(supabase):
    table = supabase.table("weather_raw")
    earliest = table.select("date", count="exact").order("date").limit(1).execute()
    latest = table.select("date").order("date", desc=True).limit(1).execute()
    print(f"Total rows: {earliest.count}")
    if not earliest.data:
        return
    print(f"Earliest date: {earliest.data[0]['date']}")
    print(f"Latest date: {latest.data[0]['date']}")

    target = VERIFY_DATE.isoformat()
    before = table.select("*").lte("date", target).order("date", desc=True).limit(1).execute().data
    after = table.select("*").gt("date", target).order("date").limit(1).execute().data
    sample = min(before + after, key=lambda row: abs(date.fromisoformat(row["date"]) - VERIFY_DATE))
    print(f"Date requested: {target}. Row found: {sample['date']}.")
    pprint(sample)


def main():
    supabase = get_client()
    # Check that the Week 8 table is reachable before fetching the archive.
    supabase.table("weather_raw").select("date").limit(1).execute()
    records = to_records(extract_weather())
    print("First record:")
    pprint(records[0])
    print("Last record:")
    pprint(records[-1])
    # Each date is a primary key. An upsert updates the same date on reruns,
    # so rerunning the same year leaves the row count unchanged. Two hosted
    # runs both showed 366 rows: 365 archive dates and one practice row.
    safe_upsert(supabase, records)
    verify_load(supabase)


if __name__ == "__main__":
    main()
