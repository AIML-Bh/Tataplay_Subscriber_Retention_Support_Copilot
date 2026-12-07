
"""Classify readable support tickets using three prompt approaches."""

from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


PROJECT_FOLDER = Path(__file__).resolve().parent.parent
TICKETS_FILE = PROJECT_FOLDER / "data" / "raw" / "tickets.csv"
EXAMPLES_FILE = PROJECT_FOLDER / "data" / "raw" / "few_shot_examples.csv"
OUTPUT_FILE = PROJECT_FOLDER / "outputs" / "ticket_classification.csv"

VALID_LABELS = ["billing", "signal", "plan_change", "cancellation"]


def your_function(prompt_value):
    """Convert LangChain messages to the format required by call_llm."""
    messages = []

    for message in prompt_value.to_messages():
        role = {
            "system": "system",
            "human": "user",
            "ai": "assistant",
        }[message.type]

        messages.append({
            "role": role,
            "content": message.content,
        })

    return call_llm(messages)


def run_classifier(system_prompt, readable_tickets):
    """Run one classification prompt and report its results."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket_text}"),
    ])

    chain = prompt | your_function | StrOutputParser()

    mock_llm.reset()

    predictions = []

    for ticket_text in readable_tickets["text"]:
        prediction = chain.invoke({"ticket_text": ticket_text})
        predictions.append(prediction.strip())

    total_calls = mock_llm._state["calls"]
    recovered_rate_limits = total_calls - len(readable_tickets)

    valid_count = sum(
        prediction in VALID_LABELS for prediction in predictions
    )

    correct_count = sum(
        prediction == actual
        for prediction, actual in zip(
            predictions, readable_tickets["true_category"]
        )
    )

    print("\nValid predictions:", valid_count, "out of", len(readable_tickets))
    print("Correct predictions:", correct_count, "out of", len(readable_tickets))
    print("Accuracy:", round(correct_count / len(readable_tickets) * 100, 2), "%")
    print("Recovered rate-limited calls:", recovered_rate_limits)
    print("Total calls to mock:", total_calls)

    return predictions


def main():
    """Run weak, zero-shot and few-shot ticket classification."""
    tickets = pd.read_csv(TICKETS_FILE)
    examples = pd.read_csv(EXAMPLES_FILE)

    # Exclude only the four unreadable tickets.
    readable_tickets = tickets[
        tickets["text"].astype(str).str.strip() != "..."
    ].copy()

    # Weak prompt.
    weak_prompt = "TICKET CLASSIFIER. Classify the ticket."

    print("\n===== WEAK PROMPT =====")
    weak_predictions = run_classifier(
        weak_prompt, readable_tickets
    )

    # Strong zero-shot prompt.
    zero_shot_prompt = """
TICKET CLASSIFIER

Role: You are a support ticket classification assistant.

Task: Read the customer support ticket and classify it into exactly one
of the following four categories:

billing
signal
plan_change
cancellation

Return only the label. Do not provide an explanation.
Do not create any new labels.
"""

    print("\n===== STRONG ZERO-SHOT PROMPT =====")
    zero_shot_predictions = run_classifier(
        zero_shot_prompt, readable_tickets
    )

    # Few-shot prompt using all 13 supplied examples.
    example_text = ""

    for _, example in examples.iterrows():
        example_text += (
            f"Ticket: {example['text']}\n"
            f"Label: {example['label']}\n\n"
        )

    few_shot_prompt = f"""
TICKET CLASSIFIER

Role: You are a support ticket classification assistant.

Task: Read the customer support ticket and classify it into exactly one
of the following four categories:

billing
signal
plan_change
cancellation

Return only the label. Do not provide an explanation.
Do not create any new labels.

Use these examples:

{example_text}
"""

    print("\n===== FEW-SHOT PROMPT =====")
    few_shot_predictions = run_classifier(
        few_shot_prompt, readable_tickets
    )

    # Create the required output file.
    results = pd.DataFrame({
        "ticket_id": readable_tickets["ticket_id"].values,
        "true_category": readable_tickets["true_category"].values,
        "zero_shot": zero_shot_predictions,
        "few_shot": few_shot_predictions,
    })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved classification results to:", OUTPUT_FILE)
    print("\nFew-shot incorrect predictions:")

    wrong_predictions = results[
        results["few_shot"] != results["true_category"]
    ]

    print(wrong_predictions.to_string(index=False))


if __name__ == "__main__":
    main()
