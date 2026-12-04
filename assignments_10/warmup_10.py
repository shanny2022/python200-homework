"""Week 10 warmup: ML and LLMs in pipelines."""

import time


# ML vs. LLM in Pipelines — Question 1
# The classifier maps four measured weather features to a good/skip label
# and an estimated probability of good conditions, using labeled examples.
# The LLM turns those inputs and the model's result into a recommendation
# people can read. Swapping the roles would make labels depend on wording
# and generation choices, and the classifier has no output for prose.

# ML vs. LLM in Pipelines — Question 2
# 1. Use deterministic code because a calendar date has a fixed weekday.
# 2. Use an LLM because seniority can be implied by duties in freeform text.
# 3. Use a trained ML model because labeled examples can reveal how the
#    numeric features relate to churn.
# 4. Use deterministic code because a known alias map gives each spelling
#    the same canonical city name every time.
# 5. Use deterministic code because summing revenue is exact arithmetic.

# ML vs. LLM in Pipelines — Question 3
# Incremental processing compares raw dates with enriched dates and runs
# the transforms only for missing dates. Reprocessing all 365 dates would
# pay for 365 LLM calls again and could replace existing recommendations
# with different text or fallback messages even if the weather is unchanged.

# Prompt Design — Question 1
TWO_SENTENCE_PROMPT = (
    "Write exactly two plain-text sentences. In the first sentence, state "
    "whether the classifier predicts good running conditions or recommends "
    "skipping. In the second, explain the prediction using only the supplied "
    "weather measurements. Do not use a heading or list."
)
# Change the validator to require two complete sentences and handle decimal
# points in temperatures and wind speeds without counting them as boundaries.

# Prompt Design — Question 2
# Bounded retries are useful when a transient timeout interrupts a batch.
# In production I would monitor failures and use provider-aware backoff.


def call_with_retry(client, messages, max_retries=3):
    """Try once, then retry up to max_retries times after failures."""
    for attempt in range(max_retries + 1):
        try:
            return client.chat.completions.create(
                model="gpt-4o-mini", messages=messages
            )
        except Exception:
            if attempt == max_retries:
                return None
            time.sleep(2)
