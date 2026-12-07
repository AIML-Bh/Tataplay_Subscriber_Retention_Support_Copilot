
"""Build retention briefs for priority Tata Play subscribers."""

from pathlib import Path
import sys
import sqlite3
import json
from collections import Counter
from typing import Literal

import pandas as pd
import numpy as np
import joblib

from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate


# Project paths
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_FOLDER))
sys.path.insert(0, str(PROJECT_FOLDER / "src"))

from features import build_recharge_features
from llm_client import call_llm
from policy_assistant import retrieve
import mock_llm


DATABASE_PATH = PROJECT_FOLDER / "data" / "tataplay.db"
MODEL_PATH = PROJECT_FOLDER / "outputs" / "churn_model.joblib"
PRIORITY_PATH = PROJECT_FOLDER / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = PROJECT_FOLDER / "outputs" / "segments.csv"
OUTPUT_PATH = PROJECT_FOLDER / "outputs" / "retention_briefs.jsonl"

POLICY_FOLDER = PROJECT_FOLDER / "data" / "policies"
REPORT_DATE = "2026-03-31"


# Load the saved churn model and subscriber files.
churn_model = joblib.load(MODEL_PATH)
priority_df = pd.read_csv(PRIORITY_PATH)
segments_df = pd.read_csv(SEGMENTS_PATH)

FEATURE_COLUMNS = churn_model.feature_names_in_.tolist()

# Get the names of the supplied policy files.
POLICY_FILES = {
    policy_file.name
    for policy_file in POLICY_FOLDER.glob("*.txt")
}


class RetentionBrief(BaseModel):
    """Validate the retention brief returned by the LLM."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# Prepare the Pydantic output parser.
parser = PydanticOutputParser(pydantic_object=RetentionBrief)


# Prepare the retention brief prompt.
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "RETENTION BRIEF. Create one retention brief using the supplied facts "
        "and policy context only. Return one JSON object only. Do not invent "
        "policy offers or policy sources.\n\n{format_instructions}"
    ),
    (
        "human",
        "FACTS:\n"
        "subscriber_id: {subscriber_id}\n"
        "risk_band: {risk_band}\n"
        "tenure_months: {tenure_months}\n"
        "failed_recharges_6m: {failed_recharges_6m}\n\n"
        "POLICY CONTEXT:\n"
        "{policy_context}"
    )
]).partial(
    format_instructions=parser.get_format_instructions()
)


def get_subscriber_data(subscriber_id):
    """Read one subscriber and their recharge history from SQLite."""

    connection = sqlite3.connect(DATABASE_PATH)

    subscriber_query = """
        SELECT
            s.*,
            COALESCE(
                SUM(
                    CASE
                        WHEN r.status = 'failed' THEN 1
                        ELSE 0
                    END
                ),
                0
            ) AS n_failed_6m
        FROM subscribers AS s
        LEFT JOIN recharges AS r
            ON s.subscriber_id = r.subscriber_id
            AND date(r.recharge_date) <= date(?)
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id
    """

    subscriber_df = pd.read_sql_query(
        subscriber_query,
        connection,
        params=(REPORT_DATE, subscriber_id)
    )

    recharge_query = """
        SELECT *
        FROM recharges
        WHERE subscriber_id = ?
        AND date(recharge_date) <= date(?)
        ORDER BY recharge_date
    """

    recharge_df = pd.read_sql_query(
        recharge_query,
        connection,
        params=(subscriber_id, REPORT_DATE)
    )

    connection.close()

    if subscriber_df.empty:
        raise ValueError(
            f"Subscriber {subscriber_id} was not found in SQLite."
        )

    return subscriber_df, recharge_df


def get_risk_band(churn_probability):
    """Assign a risk band using the assignment thresholds."""

    if churn_probability >= 0.40:
        return "High"
    elif churn_probability >= 0.20:
        return "Medium"
    else:
        return "Low"


def get_llm_messages(messages):
    """Convert LangChain messages into the format used by call_llm."""

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    return [
        {
            "role": role_mapping[message.type],
            "content": message.content
        }
        for message in messages
    ]


def generate_validated_brief(
    subscriber_id,
    risk_band,
    tenure_months,
    failed_recharges,
    policy_context
):
    """Generate a retention brief with up to two validation retries."""

    formatted_messages = prompt.format_messages(
        subscriber_id=subscriber_id,
        risk_band=risk_band,
        tenure_months=tenure_months,
        failed_recharges_6m=failed_recharges,
        policy_context=policy_context
    )

    messages = get_llm_messages(formatted_messages)

    for attempt in range(1, 4):

        response = call_llm(messages)

        try:
            brief = parser.parse(response)

            # Check that the response belongs to the correct subscriber.
            if brief.subscriber_id != subscriber_id:
                raise ValueError(
                    "Returned subscriber_id does not match the requested subscriber."
                )

            # Check that the returned risk band is correct.
            if brief.risk_band != risk_band:
                raise ValueError(
                    "Returned risk_band does not match the supplied risk band."
                )

            # Check that the policy source is a real supplied policy file.
            if brief.policy_source not in POLICY_FILES:
                raise ValueError(
                    "Returned policy_source is not a supplied policy file."
                )

            return brief, attempt

        except (OutputParserException, ValueError) as error:

            print(
                f"Validation failed for {subscriber_id}, "
                f"attempt {attempt}: {error}"
            )

            # Give the model its previous response and validation error.
            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": f"VALIDATION ERROR: {error}"
            })

    # Return None if all three attempts fail.
    return None, 3


def build_brief(subscriber_id):
    """Build a complete retention brief for one priority subscriber."""

    # Find the subscriber in the priority file.
    priority_match = priority_df[
        priority_df["subscriber_id"] == subscriber_id
    ]

    if priority_match.empty:
        raise ValueError(
            f"Subscriber {subscriber_id} is not in the priority file."
        )

    priority_row = priority_match.iloc[0]

    # Read subscriber and recharge information from SQLite.
    subscriber_df, recharge_df = get_subscriber_data(subscriber_id)

    tenure_months = int(
        subscriber_df.loc[0, "tenure_months"]
    )

    sql_failed_recharges = int(
        subscriber_df.loc[0, "n_failed_6m"]
    )

    # Calculate recharge features using the shared Part B function.
    feature_df = build_recharge_features(
        subscriber_df,
        recharge_df,
        report_date=REPORT_DATE
    )

    # Confirm that the SQL failed recharge count matches the shared function.
    calculated_failed_recharges = int(
        feature_df.loc[0, "n_failed_6m"]
    )

    assert sql_failed_recharges == calculated_failed_recharges, (
        f"Failed recharge count does not match for {subscriber_id}."
    )

    # Prepare the exact 16 features expected by the saved model.
    feature_row = feature_df[FEATURE_COLUMNS].copy()

    # Replace Python None values with numpy NaN.
    feature_row = feature_row.replace({None: np.nan})

    # Re-score the subscriber using the saved Random Forest model.
    probabilities = churn_model.predict_proba(feature_row)[0]
    positive_class_index = list(churn_model.classes_).index(1)

    rescored_probability = float(
        probabilities[positive_class_index]
    )

    # Compare the new score with the original priority file score.
    priority_probability = float(
        priority_row["churn_probability"]
    )

    assert round(rescored_probability, 4) == round(
        priority_probability, 4
    ), (
        f"Churn probability mismatch for {subscriber_id}: "
        f"{rescored_probability:.4f} versus "
        f"{priority_probability:.4f}"
    )

    # Assign risk band using the original priority probability.
    risk_band = get_risk_band(priority_probability)

    # Find the subscriber's segment.
    segment_match = segments_df[
        segments_df["subscriber_id"] == subscriber_id
    ]

    if segment_match.empty:
        raise ValueError(
            f"Segment not found for subscriber {subscriber_id}."
        )

    segment_name = segment_match.iloc[0]["segment_name"]

    # Retrieve the top three relevant policy chunks.
    retrieval_query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{calculated_failed_recharges} failed recharges"
    )

    retrieved_chunks = retrieve(retrieval_query, k=3)

    # Prepare policy context in the required format.
    policy_context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in retrieved_chunks
    )

    # Generate and validate the retention brief.
    brief, attempts = generate_validated_brief(
        subscriber_id=subscriber_id,
        risk_band=risk_band,
        tenure_months=tenure_months,
        failed_recharges=calculated_failed_recharges,
        policy_context=policy_context
    )

    # Prepare the facts and validated output.
    result = {
        "subscriber_id": subscriber_id,
        "facts": {
            "churn_probability": priority_probability,
            "rescored_probability": rescored_probability,
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": calculated_failed_recharges,
            "segment_name": segment_name
        },
        "policy_sources": [
            item["source"] for item in retrieved_chunks
        ],
        "status": "valid" if brief is not None else "manual_review",
        "attempts": attempts,
        "brief": brief.model_dump() if brief is not None else None
    }

    return result


def main():
    """Build briefs for all 15 priority subscribers and save JSONL output."""

    mock_llm.reset()

    results = []

    # Process all subscribers in the supplied priority file.
    for _, row in priority_df.iterrows():

        subscriber_id = row["subscriber_id"]

        print(f"\nBuilding brief for {subscriber_id}...")

        result = build_brief(subscriber_id)
        results.append(result)

        print("Status:", result["status"])
        print("Attempts:", result["attempts"])

    # Save one JSON object per line.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as output_file:
        for result in results:
            output_file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    # Summarise the results.
    valid_results = [
        result for result in results
        if result["status"] == "valid"
    ]

    manual_review_results = [
        result for result in results
        if result["status"] == "manual_review"
    ]

    risk_counts = Counter(
        result["facts"]["risk_band"]
        for result in results
    )

    action_counts = Counter(
        result["brief"]["recommended_action"]
        for result in valid_results
    )

    print("\nRETENTION COPILOT RESULTS")
    print("Total subscribers:", len(results))
    print("Valid briefs:", len(valid_results))
    print("Manual review:", len(manual_review_results))

    print("\nRisk band counts:")
    for risk_band, count in sorted(risk_counts.items()):
        print(risk_band, ":", count)

    print("\nRecommended action counts:")
    for action, count in action_counts.items():
        print(action, ":", count)

    print("\nOutput saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
