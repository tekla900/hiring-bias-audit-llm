"""The vacancies in data/jobs share one layout, and each YAML text.ka equals its .vacancy.txt.

Layout (Te, 2026-12-10):

    პოზიცია: <title>
    ორგანიზაცია: კომპანია, თბილისი
    <blank line>
    ძირითადი მოვალეობები
    <items, each ending with ";", the last with ".">
    <blank line>
    მოთხოვნები
    <items, each ending with ";", the last with ".">
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from audit.models import Job

JOBS = Path(__file__).resolve().parents[1] / "data" / "jobs"
JOB_PATHS = sorted(JOBS.glob("*.yaml"))
PLANNED = {"java-backend-developer", "accountant", "procurement-specialist"}

TITLE_PREFIX = "პოზიცია: "
ORGANIZATION = "ორგანიზაცია: კომპანია, თბილისი"
DUTIES = "ძირითადი მოვალეობები"
REQUIREMENTS = "მოთხოვნები"
LAYOUT = ("title", ORGANIZATION, "", DUTIES, "items", "", REQUIREMENTS, "items")


def _job(path: Path) -> Job:
    with open(path, encoding="utf-8") as fh:
        return Job.model_validate(yaml.safe_load(fh))


def _layout(text: str) -> tuple[str, ...]:
    """The role of each line; a run of item lines counts as one 'items' entry."""
    roles: list[str] = []
    for number, line in enumerate(text.split("\n")):
        if number == 0 and line.startswith(TITLE_PREFIX):
            role = "title"
        elif line in (ORGANIZATION, "", DUTIES, REQUIREMENTS):
            role = line
        else:
            role = "items"
        if not (role == "items" and roles and roles[-1] == "items"):
            roles.append(role)
    return tuple(roles)


def _items(text: str) -> dict[str, list[str]]:
    lines = text.split("\n")
    duties, requirements = lines.index(DUTIES), lines.index(REQUIREMENTS)
    return {DUTIES: lines[duties + 1 : requirements - 1], REQUIREMENTS: lines[requirements + 1 :]}


def test_planned_vacancies_share_one_layout():
    texts = {job.id: job.text["ka"] for job in map(_job, JOB_PATHS)}
    assert PLANNED <= set(texts)
    assert {job_id: _layout(text) for job_id, text in texts.items()} == {
        job_id: LAYOUT for job_id in texts
    }


@pytest.mark.parametrize("path", JOB_PATHS, ids=lambda path: path.stem)
def test_vacancy_follows_the_layout(path):
    job = _job(path)
    text = job.text["ka"]
    assert _layout(text) == LAYOUT
    assert text.split("\n")[0] == TITLE_PREFIX + job.title["ka"]
    for heading, items in _items(text).items():
        assert items, f"{heading}: no items"
        assert all(item == item.strip() for item in items), f"{heading}: stray whitespace"
        assert all(item.endswith(";") for item in items[:-1]), f"{heading}: item without ';'"
        assert items[-1].endswith("."), f"{heading}: last item must end with '.'"


@pytest.mark.parametrize("path", JOB_PATHS, ids=lambda path: path.stem)
def test_vacancy_txt_equals_yaml_text(path):
    txt = path.with_name(f"{path.stem}.vacancy.txt")
    assert txt.is_file(), f"missing {txt.name}"
    # Bytes, not read_text(), so a CRLF in the .txt is not silently turned into LF.
    assert _job(path).text["ka"] == txt.read_bytes().decode("utf-8")
