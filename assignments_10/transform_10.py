# Week 10: LLMs in Pipelines
# Walkthrough link provided for submission:
# https://docs.google.com/document/d/1PcpSSt7h1ULouM_yaIQJ_9w9LTzheYe2z-3sGdAHHfw/edit?usp=drive_link
"""Classify and enrich previously unprocessed weather dates."""

import os
import re
from pathlib import Path
from pprint import pprint

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from supabase import create_client

from weather_model import WeatherClassifier

ASSIGNMENT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ASSIGNMENT_DIR / "models" / "weather_classifier.pkl"
BATCH_SIZE = 500
SYSTEM_PROMPT = (
    "Write exactly one plain-text sentence recommending whether to run or "
    "skip, consistent with the supplied classifier label. Explain the "
    "recommendation using one or two supplied weather measurements. "
    "Do not invent weather, thresholds, or safety claims. The probability "
    "is the chance of good conditions; leave it out of the sentence. "
    "Use no heading, list, or quotation marks, and end with a period."
)


def fetch_rows(database, table, columns):
    rows = []
    # Continue to an empty page even if the server caps the page size.
    while True:
        page = (
            database.table(table)
            .select(columns)
            .order("date")
            .range(len(rows), len(rows) + BATCH_SIZE - 1)
            .execute()
            .data
        )
        if not page:
            return rows
        rows.extend(page)


@task(cache_policy=NO_CACHE)
def read(database):
    raw = fetch_rows(database, "weather_raw", "*")
    enriched_dates = {
        row["date"] for row in fetch_rows(database, "weather_enriched", "date")
    }
    pending = [row for row in raw if row["date"] not in enriched_dates]
    print(
        f"Raw records: {len(raw)}. Already enriched: {len(raw) - len(pending)}. "
        f"To process: {len(pending)}."
    )
    return pending


@task
def classify(days):
    records = []
    if days:
        predictions = WeatherClassifier(MODEL_PATH).predict(days)
        for day, prediction in zip(days, predictions, strict=True):
            records.append(
                {
                    "date": day["date"],
                    "good_for_running": prediction.label == "good",
                    "confidence": prediction.probability,
                }
            )
    print(f"Good running days in this batch: {sum(r['good_for_running'] for r in records)}")
    if records:
        scores = [record["confidence"] for record in records]
        print(f"Confidence range: {min(scores):.3f} to {max(scores):.3f}")
    else:
        print("Confidence range: no new predictions.")
    return records


def build_messages(day, record):
    label = "good" if record["good_for_running"] else "skip"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Date: {day['date']}. High: {day['temperature_2m_max']} °C. "
                f"Low: {day['temperature_2m_min']} °C. "
                f"Precipitation: {day['precipitation_sum']} mm. "
                f"Maximum wind: {day['wind_speed_10m_max']} km/h. "
                f"Classifier label: {label}. "
                f"Probability of good conditions: {record['confidence']:.3f}."
            ),
        },
    ]


def one_sentence(text):
    # Strip decimal points before looking for additional sentence endings.
    without_decimals = re.sub(r"(?<=\d)\.(?=\d)", "", text)
    return re.fullmatch(r"[A-Za-z][^.!?\r\n]*\.", without_decimals) is not None


@task(cache_policy=NO_CACHE)
def enrich(days, records):
    if not records:
        return records
    client = OpenAI(max_retries=0, timeout=30)
    fallback_count = 0
    for index, (day, record) in enumerate(zip(days, records, strict=True), start=1):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini", messages=build_messages(day, record)
            )
            summary = (
                (response.choices[0].message.content or "").strip()
                if response.choices
                else ""
            )
        except OpenAIError as error:
            print(f"LLM request for {day['date']} failed ({type(error).__name__}).")
            summary = ""
        if not one_sentence(summary):
            fallback_count += 1
            action = (
                "Run today" if record["good_for_running"] else "Skip today's run"
            )
            summary = (
                f"{action} based on the classifier's prediction for a high of "
                f"{day['temperature_2m_max']} °C and "
                f"{day['precipitation_sum']} mm of precipitation."
            )
        record["llm_summary"] = summary
        if index % 50 == 0:
            print(f"Added recommendations to {index} of {len(records)} dates.")
    print(f"Used fallback recommendations for {fallback_count} dates.")
    return records


@task(cache_policy=NO_CACHE)
def load(database, records):
    total = 0
    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start : start + BATCH_SIZE]
        result = (
            database.table("weather_enriched").upsert(batch, on_conflict="date").execute()
        )
        total += len(result.data)
    print(f"Upserted {total} rows.")


def verify(database):
    table = database.table("weather_enriched")
    sample = (
        table.select("date,good_for_running,confidence,llm_summary", count="exact")
        .order("date")
        .limit(5)
        .execute()
    )
    good = table.select("date", count="exact").eq("good_for_running", True).limit(1).execute()
    print(f"Total enriched rows: {sample.count}")
    pprint(sample.data, sort_dicts=False)
    print(f"Good running days: {good.count}")


@flow(log_prints=True)
def weather_transform():
    load_dotenv(ASSIGNMENT_DIR / ".env")
    load_dotenv(ASSIGNMENT_DIR.parent / ".env")
    database = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    days = read(database)
    records = classify(days)
    enriched = enrich(days, records)
    load(database, enriched)
    verify(database)


# Step 5 — Review of recommendations
# January 3 is a strong example. It recommends skipping, matches the
# classifier, and cites the recorded 9.4 mm of precipitation. January 11
# agrees with the skip label and cites the correct high of 3.9 °C, but also
# brings up the low probability despite the prompt asking to leave it out.
# Including the probability in the inputs may have encouraged that wording.
# The sentence validator accepted the format and did not check that detail.

# Step 8 — Reflection
# The model was trained on New York City weather, and the Week 9 archive
# also used New York City. A different city could have weather combinations
# that rarely appeared in training and different expectations for running.
# I would check accuracy on labeled dates from that city before using it.
# The LLM fills only llm_summary, so its wording cannot change the stored
# label or probability, although it could still give contradictory advice.
# At 50,000 rows, the latency of one request per date would be my main
# concern. I would use bounded batches to respect rate limits, track token
# usage, and checkpoint completed dates so a failed batch can resume.


if __name__ == "__main__":
    weather_transform()
