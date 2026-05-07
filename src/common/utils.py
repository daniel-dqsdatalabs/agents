from pathlib import Path
from typing import Any

import requests
from pypdf import PdfReader

from src.config.settings import settings


def get_field(value: Any, field: str) -> Any:
    """Return a field from either a dict-like or object-like response value."""

    if isinstance(value, dict):
        return value.get(field)

    return getattr(value, field, None)


def stringify_output(output: Any) -> str | None:
    """Normalize chat completion output into plain text."""

    if output is None:
        return None

    if isinstance(output, str):
        return output.strip() or None

    if isinstance(output, list):
        parts = [stringify_output(part) for part in output]
        text = "\n".join(part for part in parts if part)
        return text or None

    if isinstance(output, dict):
        for key in ("text", "content", "reasoning_content", "output", "result", "response", "answer"):
            text = stringify_output(output.get(key))
            if text:
                return text
        return None

    text = getattr(output, "text", None) or getattr(output, "content", None)
    return stringify_output(text)


def push_notification(message: str) -> None:
    """Send a pushover notification."""

    payload = {
        "user": settings.pushover_user_key,
        "token": settings.pushover_app_token,
        "message": message,
    }
    response = requests.post(settings.pushover_base_url, data=payload)
    if response.status_code != 200:
        raise ValueError(f"Failed to send pushover notification: {response.status_code}")


def load_pdf_file(file_path: Path) -> str:
    """Load a PDF file and return its content."""

    result = ""
    reader = PdfReader(file_path)
    for page in reader.pages:
        result += page.extract_text()
    return result


def load_txt_file(file_path: Path) -> str:
    """Load a TXT file and return its content."""

    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()


def extract_json_object(text: str | None) -> str | None:
    """Return the first balanced JSON object substring, or None."""

    if not text:
        return None

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end <= start:
        return None

    return text[start : end + 1]
