import logging
import os
from typing import Any, Dict

import requests


logger = logging.getLogger("hf_api")

API_URL = "https://router.huggingface.co/v1/chat/completions"


def _get_headers() -> Dict[str, str]:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise EnvironmentError(
            "HF_TOKEN environment variable is not set. "
            "Set it to a valid HuggingFace Inference token."
        )
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def query(payload: Dict[str, Any]) -> Dict[str, Any]:
    headers = _get_headers()
    try:
        response = requests.post(
            API_URL,
            headers=headers,
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        logger.exception("Error while calling HuggingFace Router API: %s", exc)
        raise


def generate_ai_response(ticket_text: str) -> str:
    payload = {
        "messages": [
            {
                "role": "system",
                "content": "You are a professional customer support assistant.",
            },
            {"role": "user", "content": ticket_text},
        ],
        "model": "deepseek-ai/DeepSeek-R1:novita",
    }
    try:
        result = query(payload)
        return result["choices"][0]["message"]["content"]
    except KeyError as exc:
        logger.exception("Unexpected response format from HuggingFace API: %s", exc)
        return "LLM Error: Unexpected response format from HuggingFace API."
    except EnvironmentError as exc:
        return f"LLM Error: {exc}"
    except Exception as exc:
        logger.exception("LLM error: %s", exc)
        return f"LLM Error: {str(exc)}"

