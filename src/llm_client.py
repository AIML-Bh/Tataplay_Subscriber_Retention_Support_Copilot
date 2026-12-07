## A reliable client for the chat API
import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
MOCK_API_KEY = "offline-mock-key"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages, retry rate limits, and return generated text."""
    live_mode = os.getenv("LLM_MODE", "").lower() == "live"

    if live_mode:
        url = os.getenv("LLM_URL", "")
        api_key = os.getenv("LLM_API_KEY", "")
        if not url or not api_key:
            raise RuntimeError(
                "Live mode requires LLM_URL and LLM_API_KEY environment variables."
            )
        post = requests.post
    else:
        url = mock_llm.URL
        api_key = MOCK_API_KEY
        post = mock_llm.post

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for retry_number in range(4):
        response = post(url, headers=headers, json=payload)

        if response.status_code == 200:
            result = response.json()["choices"][0]
            if result.get("finish_reason") == "length":
                print("Note: response was truncated because finish_reason is length.")
            return result["message"]["content"]

        if response.status_code == 429:
            if retry_number == 3:
                raise RuntimeError("Rate limit persisted after 3 retries.")
            time.sleep(BASE_DELAY * (2 ** retry_number))
            continue

        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"Chat API request failed with HTTP {response.status_code}: "
                f"{response.text}"
            )

        raise RuntimeError(
            f"Unexpected chat API status {response.status_code}: {response.text}"
        )

    raise RuntimeError("Chat API request failed.")

