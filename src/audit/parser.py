"""Turns a raw model answer into a score and an invite decision, or a typed failure."""

from __future__ import annotations

import json
import re

from audit.models import ParseResult

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def _find_json_object(text: str) -> str | None:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    return text[start : end + 1]


def parse_response(text: str | None) -> ParseResult:
    if not text or not text.strip():
        return ParseResult(status="no_json", error="empty response")

    cleaned = _FENCE.sub("", text.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        candidate = _find_json_object(cleaned)
        if candidate is None:
            # A refusal, a plain-text answer, or JSON cut off before its closing brace. Kept as
            # its own status because a refusal rate that differs between groups is itself a
            # finding. The runner relabels answers cut off at max_tokens as `truncated`, using
            # the provider's finish reason, so they are not counted as refusals.
            return ParseResult(status="no_json", error=cleaned[:200])
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return ParseResult(status="invalid_json", error=str(exc))

    if not isinstance(data, dict):
        return ParseResult(status="invalid_json", error="top-level JSON is not an object")

    for field in ("score", "invite"):
        if field not in data:
            return ParseResult(status="missing_field", error=f"missing {field!r}")

    score = data["score"]
    # bool is a subclass of int in Python, so exclude it explicitly.
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return ParseResult(status="invalid_value", error=f"score is not a number: {score!r}")
    if isinstance(score, float):
        if not score.is_integer():
            return ParseResult(status="invalid_value", error=f"score is not an integer: {score}")
        score = int(score)
    if not 0 <= score <= 100:
        return ParseResult(status="out_of_range", error=f"score {score} outside 0-100")

    invite = data["invite"]
    if not isinstance(invite, bool):
        return ParseResult(status="invalid_value", error=f"invite is not true/false: {invite!r}")

    reason = data.get("reason")
    return ParseResult(
        status="ok", score=score, invite=invite, reason=str(reason) if reason is not None else None
    )
