
"""Validate structured information extracted from support tickets."""
import json
import pandas as pd

from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mock_llm

PROJECT_FOLDER = Path(__file__).resolve().parent.parent

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.exceptions import OutputParserException

from llm_client import call_llm


class TicketRecord(BaseModel):
    """Store and validate the required fields extracted from a ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# Create the Pydantic output parser
parser = PydanticOutputParser(pydantic_object=TicketRecord)

# Get the required JSON format instructions
format_instructions = parser.get_format_instructions()

print("\nPydantic output format instructions:")
print(format_instructions)

# Create the ticket extraction prompt
extraction_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "TICKET EXTRACTOR\n"
        "Extract the required information from the support ticket.\n"
        "Return only a valid JSON object.\n"
        "{format_instructions}"
    ),
    (
        "human",
        "{ticket_text}"
    )
]).partial(
    format_instructions=format_instructions
)

print("\nTicket extraction prompt created successfully.")

def extraction_function(prompt_value):
    """Send the formatted extraction prompt to the chat model."""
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


def extract_with_retry(ticket_text):
    """Extract and validate a ticket, retrying up to two times on parsing errors."""
    messages = extraction_prompt.invoke({
        "ticket_text": ticket_text
    }).to_messages()

    for attempt in range(1, 4):
        prompt_value = ChatPromptTemplate.from_messages(
            [("placeholder", "{messages}")]
        ).invoke({"messages": messages})

        response = extraction_function(prompt_value)

        try:
            record = parser.parse(response)
            return {
                "status": "valid",
                "attempts": attempt,
                "record": record
            }

        except OutputParserException as error:
            if attempt == 3:
                return {
                    "status": "manual_review",
                    "attempts": attempt,
                    "record": None
                }

            messages.append({
                "role": "assistant",
                "content": response
            })
            messages.append({
                "role": "user",
                "content": f"VALIDATION ERROR: {error}"
            })

    return {
        "status": "manual_review",
        "attempts": 3,
        "record": None
    }



# Manual validation tests

# Test 1: String urgency should be converted to an integer.
valid_record = TicketRecord(
    subscriber_id="TP00001",
    category="billing",
    urgency="3",
    wants_refund=True
)

print("Test 1 - Converted urgency:", valid_record.urgency)
print("Test 1 - Urgency data type:", type(valid_record.urgency).__name__)

# Test 2: Urgency outside the allowed range.
try:
    TicketRecord(
        subscriber_id="TP00002",
        category="billing",
        urgency=9,
        wants_refund=False
    )
except ValidationError as error:
    print("\nTest 2 - Validation error:")
    for item in error.errors():
        print("Field:", item["loc"][0], "| Error type:", item["type"])

# Test 3: Category outside the allowed list.
try:
    TicketRecord(
        subscriber_id="TP00003",
        category="refund",
        urgency=3,
        wants_refund=True
    )
except ValidationError as error:
    print("\nTest 3 - Validation error:")
    for item in error.errors():
        print("Field:", item["loc"][0], "| Error type:", item["type"])


# Test extraction using the first ticket
test_ticket = "Subscriber ID TP02169. Please cancel my subscription, I am shifting abroad. This is urgent."

# Create the prompt
prompt_value = extraction_prompt.invoke({
    "ticket_text": test_ticket
})

# Send the prompt to the LLM
llm_response = extraction_function(prompt_value)

print("\nLLM extraction response:")
print(llm_response)

# Validate the response using Pydantic
validated_record = parser.parse(llm_response)

print("\nValidated ticket record:")
print(validated_record)

# Test the retry function with one ticket
retry_result = extract_with_retry(
    "Subscriber ID TP02169. Please cancel my subscription, I am shifting abroad. This is urgent."
)

print("\nRetry function test:")
print("Status:", retry_result["status"])
print("Attempts:", retry_result["attempts"])
print("Record:", retry_result["record"])


# Process all 150 support tickets

# Reset the mock before starting the full dataset.
mock_llm.reset()

# Read the ticket dataset.
tickets = pd.read_csv(
    PROJECT_FOLDER / "data" / "raw" / "tickets.csv"
)

extraction_results = []

for _, ticket in tickets.iterrows():
    result = extract_with_retry(str(ticket["text"]))

    extraction_results.append({
        "ticket_id": ticket["ticket_id"],
        "status": result["status"],
        "attempts": result["attempts"],
        "record": (
            result["record"].model_dump()
            if result["record"] is not None
            else None
        )
    })

# Save one JSON object per line.
output_file = (
    PROJECT_FOLDER / "outputs" / "ticket_extractions.jsonl"
)

output_file.parent.mkdir(parents=True, exist_ok=True)

with open(output_file, "w", encoding="utf-8") as file:
    for item in extraction_results:
        file.write(json.dumps(item) + "\n")

# Calculate results.
valid_first_attempt = sum(
    item["status"] == "valid" and item["attempts"] == 1
    for item in extraction_results
)

valid_after_retry = sum(
    item["status"] == "valid" and item["attempts"] > 1
    for item in extraction_results
)

manual_review = sum(
    item["status"] == "manual_review"
    for item in extraction_results
)

total_attempts = sum(
    item["attempts"] for item in extraction_results
)

recovered_rate_limits = (
    mock_llm._state["calls"] - total_attempts
)

print("\n===== FULL TICKET EXTRACTION RESULTS =====")
print("Total tickets:", len(extraction_results))
print("Valid on first attempt:", valid_first_attempt)
print("Valid after retry:", valid_after_retry)
print("Manual review:", manual_review)
print("Recovered rate limits:", recovered_rate_limits)
print("Total mock calls:", mock_llm._state["calls"])
print("Saved file:", output_file)


