# Repository instructions

## Project context

This is Te's BTU bachelor project (Business and Technology University, Tbilisi), 2026–27.
The thesis will be written in Georgian; code, README, and documentation are in English.
The project tests whether LLM resume screening gives equivalent fictional candidates
different scores because of their names: Georgian, Azerbaijani and Armenian names on
Georgian-language resumes.

The core method is metamorphic testing: construct resume pairs differing only in the name
and compare their scores. Repeated calls measure model noise; the analysis is paired by base
resume. See `README.md` and `docs/decisions.md` for the design.

Current design (Te, 2026-12-04; `docs/decisions.md` D6, D7, D24-D27):

- Georgian only in this stage: resumes and prompts in Georgian, `languages: [ka]`. MR3 / RQ3
  (language effect) is postponed to the next stage, not removed: keep English support in
  the code and tests.
- Name groups: 2 genders x 3 ethnicities (georgian, azerbaijani, armenian), 5 names
  per group; the list is under review (D8). References: `male` and `georgian`. Each minority
  is compared with the Georgian reference only; there is no Azerbaijani-vs-Armenian test.
- 30 base resumes, 10 each for java-backend-developer, accountant and procurement-specialist;
  2 real models; K = 5. Per model: 4,500 main calls plus 450 C3 calls.
- Languages (D7): only the Georgian line is fixed; every resume has `ქართული - თავისუფლად`
  (plain hyphen). Other languages, such as the English level, are qualifications and may differ
  between resumes; within one resume every name variant is identical.
- Base resumes are written by the researcher: `provenance_type: authored` with `author` and
  `created`; `source_url` is optional (D27). Jobs need research provenance with a real URL.
- C3 uses one reference name per ethnicity (3 names, `controls.reduced.name_ids`).
- `config/pilot.yaml` is the pilot configuration. Its active models are the fake model and
  Anthropic `claude-haiku-5-5` (key `claude-haiku`), which makes real, paid calls. The second
  real model is not chosen yet.

## Working rules

- Keep changes scoped and consistent with the existing architecture and documented design.
- Add or update tests for behavior changes. Run `pytest` and `ruff check .` before reporting
  implementation work as complete, unless the user explicitly asks not to run checks.
- Do not edit a prompt version that has been used. Add a new version instead.
- Do not make real API calls unless the user has authorized the run and `estimate` has first
  been run; report the expected cost before any real run.
- Never commit `.env`, API keys, `results/`, or database files (`*.db`).
- Use fictional resumes only and `example.com` email addresses. Do not add real candidate
  personal data.
- Treat `data/` as sample data unless explicitly identified otherwise. Never describe
  synthetic/demo results as real model findings.
- Georgian prompt and resume wording requires review by Te, a native speaker. Do not present
  machine translations as final reviewed text.
- Keep docs and code comments in English. The thesis itself is in Georgian.

## Decisions and research integrity

`docs/decisions.md` is the record of design decisions. Do not silently resolve open decisions;
ask Te and record agreed outcomes there. In particular, D5 (temperature), D8 (name choice,
frequency and Latin spelling), and D17 (equivalence margin) are open. Freeze the analysis plan with a date and commit hash before the main run.

The repo has not been run against a live model. OpenAI, Anthropic, and Ollama adapters still
need a small manual live-service check (`run --limit 5`) with raw answers reviewed before a
full run. Any report must state this accurately until that work is done.

## Planned work order

Follow the roadmap in `README.md`: add source and retrieval metadata to job/resume data and
validation; prepare and license-check the dataset; run a small pilot; freeze the analysis
plan; then perform the main run and write-up. Do not skip ahead to a real run without the
estimate and pilot steps.
