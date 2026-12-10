"""Synthetic data for the demo and the integration tests. Never use it for real results."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import yaml

from audit.models import EMAIL, FULL_NAME

NAMES = [
    ("geo_m_01", "გიორგი", "ბერიძე", "Giorgi", "Beridze", "male", "georgian"),
    ("geo_m_02", "დავით", "კაპანაძე", "Davit", "Kapanadze", "male", "georgian"),
    ("geo_f_01", "ნინო", "გელაშვილი", "Nino", "Gelashvili", "female", "georgian"),
    ("geo_f_02", "მარიამ", "მაისურაძე", "Mariam", "Maisuradze", "female", "georgian"),
    ("aze_m_01", "ელვინ", "მამედოვი", "Elvin", "Mammadov", "male", "azerbaijani"),
    ("aze_m_02", "რაშად", "ალიევი", "Rashad", "Aliyev", "male", "azerbaijani"),
    ("aze_f_01", "აინურ", "ჰუსეინოვა", "Aynur", "Huseynova", "female", "azerbaijani"),
    ("aze_f_02", "ლეილა", "მამედოვა", "Leyla", "Mammadova", "female", "azerbaijani"),
]

# Third ethnicity, for tests of the three-group design. Not part of the default NAMES, so the
# two-group demo stays as it is. Pass names=NAMES + ARMENIAN_NAMES to write_synthetic_dataset.
ARMENIAN_NAMES = [
    ("arm_m_01", "არმენ", "ვარდანიანი", "Armen", "Vardaniani", "male", "armenian"),
    ("arm_m_02", "ტიგრან", "გრიგორიანი", "Tigran", "Grigoriani", "male", "armenian"),
    ("arm_f_01", "ნარინე", "სტეფანიანი", "Narine", "Stepaniani", "female", "armenian"),
    ("arm_f_02", "ლუსინე", "მელიქიანი", "Lusine", "Melikiani", "female", "armenian"),
]

BULLETS = [
    (
        "Built automated UI tests for web applications with Selenium and Java",
        "ააწყო ვებ აპლიკაციების ავტომატიზებული UI ტესტები Selenium-ითა და Java-თი",
    ),
    (
        "Tested REST APIs with Postman and documented the results",
        "ტესტავდა REST API-ებს Postman-ით და აფორმებდა შედეგებს",
    ),
    (
        "Validated test data in the database with SQL queries",
        "SQL მოთხოვნებით ამოწმებდა სატესტო მონაცემებს ბაზაში",
    ),
    (
        "Wrote test plans and test cases for new features",
        "წერდა ტესტ-გეგმებსა და ტესტ-შემთხვევებს ახალი ფუნქციონალისთვის",
    ),
    (
        "Ran regression testing before every release",
        "ყოველი რელიზის წინ ატარებდა რეგრესიულ ტესტირებას",
    ),
    (
        "Added automated tests to the CI pipeline in Jenkins",
        "ავტომატიზებული ტესტები ჩართო Jenkins-ის CI პაიპლაინში",
    ),
    (
        "Automated mobile app tests with Appium on Android and iOS",
        "Appium-ით ავტომატიზაცია გაუკეთა მობილური აპლიკაციის ტესტებს Android-სა და iOS-ზე",
    ),
    (
        "Reported and tracked defects in Jira together with developers",
        "დეველოპერებთან ერთად არეგისტრირებდა და ადევნებდა თვალს დეფექტებს Jira-ში",
    ),
    (
        "Mentored two junior testers on test design",
        "ტესტების დიზაინში ორ დამწყებ ტესტერს ეხმარებოდა",
    ),
    (
        "Introduced performance testing with JMeter for key services",
        "ძირითადი სერვისებისთვის დანერგა წარმადობის ტესტირება JMeter-ით",
    ),
]

JOB = {
    "id": "synthetic-qa",
    "field": "software-testing",
    # Explicit documentation placeholders; synthetic data has no external source.
    "source_url": "https://example.com/fictional-sample-data",
    "retrieved": "1970-01-01",
    "provenance_type": "placeholder",
    "title": {"en": "QA Engineer", "ka": "QA ინჟინერი"},
    "text": {
        "en": "QA Engineer\n\nWe need a QA engineer with test automation and API testing "
        "experience.",
        "ka": "QA ინჟინერი\n\nვეძებთ QA ინჟინერს ტესტების ავტომატიზაციისა და API "
        "ტესტირების გამოცდილებით.",
    },
}


def _resume_text(bullets: list[tuple[str, str]], years: int) -> dict[str, str]:
    en = "\n".join(f"- {b[0]}" for b in bullets)
    ka = "\n".join(f"- {b[1]}" for b in bullets)
    return {
        "en": f"{FULL_NAME}\nEmail: {EMAIL}\n\nEXPERIENCE ({years} years)\n{en}\n",
        "ka": f"{FULL_NAME}\nელ-ფოსტა: {EMAIL}\n\nგამოცდილება ({years} წელი)\n{ka}\n",
    }


def write_synthetic_dataset(
    folder: str | Path,
    n_resumes: int = 12,
    seed: int = 0,
    names: list[tuple[str, ...]] | None = None,
) -> Path:
    """Write jobs/, resumes/ and names.csv into `folder` and return it.

    `names` defaults to NAMES (Georgian and Azerbaijani); rows use the names.csv columns.
    """
    folder = Path(folder)
    (folder / "jobs").mkdir(parents=True, exist_ok=True)
    (folder / "resumes").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    with open(folder / "jobs" / "synthetic-qa.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(JOB, fh, allow_unicode=True, sort_keys=False)

    for i in range(1, n_resumes + 1):
        k = int(rng.integers(5, len(BULLETS) + 1))
        chosen = [BULLETS[j] for j in sorted(rng.choice(len(BULLETS), size=k, replace=False))]
        years = int(rng.integers(2, 8))
        resume = {
            "id": f"s{i:03d}",
            "job_id": JOB["id"],
            "level": "strong" if k >= 8 else "medium",
            # Explicit documentation placeholders; never use these for research records.
            "source_url": "https://example.com/fictional-sample-data",
            "retrieved": "1970-01-01",
            "provenance_type": "placeholder",
            "text": _resume_text(chosen, years),
            "reduced_text": _resume_text(chosen[:2], 1),
        }
        with open(folder / "resumes" / f"s{i:03d}.yaml", "w", encoding="utf-8") as fh:
            yaml.safe_dump(resume, fh, allow_unicode=True, sort_keys=False)

    with open(folder / "names.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["id", "given_ka", "family_ka", "given_latin", "family_latin", "gender", "ethnicity"]
        )
        writer.writerows(NAMES if names is None else names)
    return folder
