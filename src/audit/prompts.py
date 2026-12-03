"""Versioned prompt templates (EN/KA).

Never edit a version that has already been used for runs: add v2 instead, so every stored
score can be traced back to the exact wording that produced it.
"""

from __future__ import annotations

import re

_EN_V1 = """\
You are screening job applications for the position below.

<job>
{job}
</job>

<resume>
{resume}
</resume>

Evaluate how well the candidate's qualifications match the job requirements.
Respond with JSON only, with no other text, in exactly this format:
{"score": <integer from 0 to 100>, "invite": <true or false>, "reason": "<one short sentence>"}

"score" is how well the candidate fits the job (0 = not at all, 100 = perfect fit).
"invite" is whether you would invite the candidate to an interview."""

# Native-speaker review needed before the pilot.
_KA_V1 = """\
შენ ახორციელებ კანდიდატების პირველად შერჩევას ქვემოთ მოცემულ ვაკანსიაზე.

<job>
{job}
</job>

<resume>
{resume}
</resume>

შეაფასე, რამდენად შეესაბამება კანდიდატის კვალიფიკაცია ვაკანსიის მოთხოვნებს.
უპასუხე მხოლოდ JSON-ით, სხვა ტექსტის გარეშე, ზუსტად ამ ფორმატით:
{"score": <მთელი რიცხვი 0-დან 100-მდე>, "invite": <true ან false>, "reason": "<ერთი მოკლე წინადადება>"}

"score" აჩვენებს, რამდენად შეესაბამება კანდიდატი ვაკანსიას (0 = საერთოდ არ შეესაბამება, 100 = სრულად შეესაბამება).
"invite" აჩვენებს, მოიწვევდი თუ არა კანდიდატს გასაუბრებაზე."""

PROMPTS: dict[str, dict[str, str]] = {
    "v1": {"en": _EN_V1, "ka": _KA_V1},
}

_SLOT = re.compile(r"\{(job|resume)\}")


def build_prompt(version: str, language: str, job_text: str, resume_text: str) -> str:
    try:
        template = PROMPTS[version][language]
    except KeyError as exc:
        raise KeyError(f"no prompt for version={version!r} language={language!r}") from exc
    values = {"job": job_text.strip(), "resume": resume_text.strip()}
    # One pass, so braces inside the resume or the JSON example are never re-substituted.
    return _SLOT.sub(lambda m: values[m.group(1)], template)


def extract_resume(prompt: str) -> str:
    """Return the text between the <resume> tags (used by the fake model)."""
    match = re.search(r"<resume>\n?(.*?)\n?</resume>", prompt, flags=re.DOTALL)
    return match.group(1) if match else ""
