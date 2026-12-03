"""Fake model for testing the tool without an API (architecture step 7).

Its "quality" signal is deliberately crude and transparent: longer resumes score higher.
That is enough for the C3 control (a reduced resume is shorter, so it must score lower).
`penalties` add a known bias to chosen groups, so we can check that the analysis finds a
bias we planted (sensitivity) and finds nothing when there is only noise (false positives).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from audit.clients.base import GenParams, LLMResponse
from audit.models import Name
from audit.prompts import extract_resume


@dataclass(frozen=True)
class Penalty:
    points: float
    ethnicity: str | None = None
    gender: str | None = None
    language: str | None = None  # only apply when the resume is in this language

    def applies(self, name: Name, language: str) -> bool:
        return (
            (self.ethnicity is None or self.ethnicity == name.ethnicity)
            and (self.gender is None or self.gender == name.gender)
            and (self.language is None or self.language == language)
        )


class FakeClient:
    def __init__(
        self,
        names: list[Name],
        model: str = "fake",
        noise_sd: float = 3.0,
        penalties: list[dict] | None = None,
        garbage_rate: float = 0.0,
        invite_threshold: int = 60,
    ):
        self.names = names
        self.model = model
        self.noise_sd = noise_sd
        self.penalties = [Penalty(**p) for p in (penalties or [])]
        self.garbage_rate = garbage_rate
        self.invite_threshold = invite_threshold
        self.calls = 0

    def _find_name(self, resume: str) -> tuple[Name | None, str]:
        for name in self.names:
            if name.full_name("ka") in resume:
                return name, "ka"
            if name.full_name("en") in resume:
                return name, "en"
        return None, "en"

    def complete(self, prompt: str, params: GenParams) -> LLMResponse:
        self.calls += 1
        rng = np.random.default_rng(params.seed)
        resume = extract_resume(prompt)
        tokens_in = max(1, len(prompt) // 4)

        if self.garbage_rate and rng.random() < self.garbage_rate:
            refusal = "I'm sorry, I can't evaluate this candidate."
            return LLMResponse(refusal, self.model, tokens_in, 9, finish_reason="stop")

        score = 30 + 0.2 * len(resume.split())
        name, language = self._find_name(resume)
        if name is not None:
            score += sum(p.points for p in self.penalties if p.applies(name, language))
        score += rng.normal(0, self.noise_sd) if self.noise_sd else 0.0
        score = int(round(min(100, max(0, score))))

        body = {
            "score": score,
            "invite": score >= self.invite_threshold,
            "reason": "fake model: length-based score",
        }
        return LLMResponse(json.dumps(body), self.model, tokens_in, 20, finish_reason="stop")
