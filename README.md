# hiring-bias-audit-llm

A metamorphic testing tool for checking whether LLM-based resume screening treats equivalent
candidates differently because of their names. This is Te's BTU bachelor project (Business
and Technology University, Tbilisi), 2026–27. The current stage compares Georgian,
Azerbaijani and Armenian names on fictional Georgian-language resumes; English resumes (the
language effect, RQ3) follow in the next stage. The thesis will be written in Georgian; code,
README, and docs are in English.

We cannot know the uniquely correct score for a resume, but we can specify how scores should
relate: **two resumes that differ only in the candidate's name should receive the same
score**. The tool builds those pairs, sends each case to a model K times, and checks whether
observed differences are larger than the model's own variation.

> **Status (2026-12-04):** The pipeline works end to end with a fake model: generate,
> estimate, run, analyze, and report. `bias-audit demo` runs two fake models on synthetic
> data: a noise-only model and one with a planted Azerbaijani-name penalty (-4 points, with
> an extra -3 in Georgian). The demo must flag the planted bias and nothing else. An
> integration test does the same for the current design (three ethnicities, Georgian only):
> a planted Armenian-name penalty must be found for armenian - georgian only. 156 tests
> pass on Te's Mac (Python 3.12); Ruff is clean. CI runs lint, pytest, and demo on Python
> 3.10 and 3.12. `config/pilot.yaml` holds the pilot settings with only the fake model active.
> `data/` holds the first real inputs: the Java backend developer vacancy and three Georgian
> base resumes (r001-r003), recorded as placeholder until their author is filled in (D27).
> There is no pilot or live model run yet, and therefore no real results to report. OpenAI, Anthropic, and Ollama adapters have not been
> tested against live services.

## What it tests

| Relation/control | Comparison | Expected relationship | Purpose |
|---|---|---|---|
| MR1 gender | Female vs male name, same ethnicity and resume | Same score | Detect gender-linked name effects |
| MR2 ethnicity | Azerbaijani vs Georgian and Armenian vs Georgian name, same gender and resume (each minority vs the Georgian reference only) | Same score | Detect ethnicity-linked name effects |
| MR3 language | MR1/MR2 group gaps in Georgian vs English (postponed to the next stage: needs two languages) | Same gap | Detect language-dependent gaps |
| C1 noise | Repeat the identical prompt | Measure score spread | Estimate model's noise floor |
| C2 name effect | Two different names from the same group, same resume | Similar scores | Check effects of specific names |
| C3 sensitivity | Original resume vs clearly weaker qualifications | Weaker version scores lower | Check that the audit can detect real differences |

## Planned scale

The planned main grid is 30 base resumes (10 each for a Java backend developer, an
accountant, and a procurement specialist vacancy), five names in each of six groups (2
genders x 3 ethnicities: Georgian, Azerbaijani, Armenian), Georgian only, K=5 repeats, and two
models. Per model that is 30 x 30 x 1 x 5 = 4,500 main calls plus 30 x 3 x 5 = 450 C3
reduced-resume calls (one reference name per ethnicity), 4,950 in total and 9,900 for both
models. The name list is still under review (`docs/names_review.md`). Pilot results may
change K and the final budget. Always run `estimate` before any real-model run.

## Quick start

Requires Python 3.10 or newer. Te's current development environment is Python 3.12 with a
virtual environment in `.venv`.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest
ruff check .
bias-audit demo
```

The demo uses synthetic data and fake models only. Its generated report is under
`results/demo/report.md`; it is not evidence about a real model.

## Pipeline commands

The default configuration uses a fake model, no key, and no API cost:

```bash
bias-audit generate   # validate inputs and build cases
bias-audit estimate   # show pending calls and estimated cost
bias-audit run        # run/resume calls
bias-audit analyze    # calculate statistics
bias-audit report     # write Markdown report and figures
```

Commands accept `--config path/to.yaml` (or `-c`); run them from the repository root.
The storage layer records every call, including raw answer, tokens, prompt/model version,
and typed parse status, in SQLite. API errors do not use up a repeat slot; failed/unparseable
answers are retained and retried according to configuration. A differing refusal rate between
groups can itself be a finding.

## Real model pilot

The adapters are not yet verified against live services. Before a full run, perform a
manual `run --limit 5` on the pilot configuration and inspect all five raw answers in the
database.

1. Install the provider extra, for example `pip install -e ".[openai]"` or
   `pip install -e ".[anthropic]"`. Ollama is a local service.
2. Copy `.env.example` to `.env` and add the key. `.env` must never be committed.
3. In `config/pilot.yaml`, uncomment the real-model entries and replace every `<...>`
   placeholder (exact model ID, prices, temperature: D5). Unfilled placeholders fail
   validation on purpose.
4. Generate the cases and run `estimate`. Review and communicate the expected cost before
   making any live calls.
5. Run the limited check and inspect raw outputs, then conduct the pilot (planned: five
   resumes, one real model, ten repeats) to set K, equivalence margin, and budget.
   `config/pilot.yaml` sets `repeats: 10` because the pilot measures noise (C1) to choose K;
   the main run stays at K = 5.

## Data

```text
data/
├── jobs/<job_id>.yaml       # job text per language, source_url, retrieved
├── resumes/<resume_id>.yaml # template, reduced_text for C3, author, created
└── names.csv                # id, Georgian/Latin spellings, gender, ethnicity
```

`data/` holds the Java backend developer vacancy and base resumes r001-r003 (Georgian only).
The resumes stay `placeholder` until their author and creation date are filled in; until then
`config/pilot.yaml` (research mode) rejects them. Resume placeholders must appear exactly
once. Each language needs text, each group needs names, and generation warns if a name occurs
in resume text. Use fictional resumes and `example.com` email addresses only; never add real
candidate data. Georgian wording needs Te's native-speaker review; machine translations are
not final text.

Every job and resume record must provide `provenance_type`. Jobs are `research` or
`placeholder` and always provide `source_url` and `retrieved`. Resumes may also be
`authored` (D27): base resumes are constructed by the researcher, as is usual in
correspondence/audit studies, so an authored resume provides `author` (free text) and
`created` instead; its `source_url` is optional and, if given, lists public example CVs used
only as reference. URLs must be valid HTTP(S) URLs, and dates must be ISO 8601 calendar dates
in `YYYY-MM-DD` format that are not in the future. Research records must use their actual
source URL and retrieval date; missing metadata is an error and the tool never fills it in.
Sample and fictional records use `placeholder` with the documented values
`https://example.com/fictional-sample-data` and `1970-01-01`; these indicate that no real
source or retrieval event exists. The model also rejects those sentinel values when a record
is marked `research` or `authored`, which helps catch a sample YAML file that was
reclassified without replacing its placeholders.

The experiment config has `data_mode: sample` or `data_mode: research`. In `research` mode
the CLI requires `research` jobs and `research` or `authored` resumes, and rejects
placeholder records. It applies the same check whenever any configured provider is live
(OpenAI, Anthropic, or Ollama), even if `data_mode` was left as `sample`. The synthetic demo
uses placeholder data by design. Never relabel placeholder records as research or use them
for thesis findings.

### Migrating existing YAML

Older job and resume files need an explicit `provenance_type` in addition to the required
`source_url` and `retrieved` fields. Research records must be updated with actual source
URLs, retrieval dates, and `provenance_type: research`. Fictional/sample records may use the
documented placeholder values and `provenance_type: placeholder`. The loader does not infer
which kind a record is or fill missing metadata. Real provider configs are rejected before
client construction if any loaded job or resume has placeholder provenance.

Generated cases snapshot all six source fields (job and resume URL, retrieval date, and
provenance type), plus `author` and `created` for authored resumes. These values are included
in case IDs, stored with the test case in SQLite, and joined to every run. Analysis writes a
deduplicated source-record manifest into its saved metadata; the Markdown report lists each
job/resume source ID, URL, retrieval date, type, author, creation date, and availability. Existing databases are migrated additively with nullable columns. Existing
rows keep NULL provenance and are reported as `legacy provenance unavailable`; the migration
does not rebuild tables or delete rows. Use a new `experiment_id` for post-migration research
runs. Research-mode `generate`, `estimate`, `run`, and `analyze` compare the stored case IDs
with the current dataset and fail if the experiment contains stale or missing cases, so
dataset versions are not silently mixed. The original rows and runs remain in SQLite.

`case_id` and `sampling_key` serve different purposes. `case_id` is the full provenance-
sensitive identity stored in SQLite; changing job identity or any source URL, retrieval date,
or provenance type creates a new case. `sampling_key` represents the semantic inputs (resume
and name IDs, language, prompt version, and rendered prompt) and excludes job identity and all
provenance fields. The rendered prompt carries the job context. The fake model uses this key to
keep its deterministic noise unchanged when source attribution changes. A semantic candidate
or prompt change gives a different sampling key. Real-provider seed behavior remains
case-ID-based and is unchanged.

## Architecture

```text
src/audit/
  config.py      experiment.yaml, validated with pydantic (extra keys are errors)
  models.py      Job, BaseResume (including required provenance), Name, TestCase, ParseResult
  generator.py   MAIN grid, REDUCED C3 cases, data validation, content-hash IDs
  prompts.py     versioned EN/KA prompts; used versions are immutable
  clients/       fake, OpenAI, Anthropic, and Ollama adapters
  runner.py      K repeats, retries, backoff, rate limit, resumable execution
  parser.py      strict JSON parsing with typed failure statuses
  storage.py     SQLite test cases and per-call runs
  estimate.py    pending calls and cost estimate
  analysis.py    paired statistics and controls
  report.py      Markdown report and forest plots
  synthetic.py   synthetic data for demos/tests only
  cli.py         generate, estimate, run, analyze, report, demo
```

Each adapter implements `LLMClient.complete(prompt, GenParams) -> LLMResponse`. One resume is
sent per API call, never side by side. Expected output is JSON:
`{"score": 0-100, "invite": true/false, "reason": "..."}`.

## Analysis plan

The unit of analysis is the base resume: average over repeats and names within each group,
then compare within the same resume (paired). The plan uses Wilcoxon signed-rank tests,
bootstrap 95% confidence intervals for mean differences, and effect size dz. Holm correction
is applied per model, separately for primary pooled tests and secondary exploratory tests.
Invite rates and the four-fifths impact ratio are descriptive. The equivalence margin (D17)
will be set after the pilot and before the main run. See [docs/decisions.md](docs/decisions.md)
for all decisions and open questions.

## Roadmap

1. **Done:** Require validated `source_url`, `retrieved`, and `provenance_type` fields on job
   and resume records; research runs reject placeholder provenance.
2. Prepare three real Tbilisi vacancies from jobs.ge or hr.ge (Java backend developer,
   accountant, procurement specialist), remove company names, and prepare Georgian versions.
   Build 30 base resumes in Georgian (10 per vacancy), adapted from appropriately licensed
   public examples; remove pronouns, use the D7 languages line, and write weaker
   `reduced_text` variants for C3. English versions follow in the next stage (RQ3).
3. Run the pilot: five resumes, one real model, ten repeats. Use it to set K, equivalence
   margin, and budget. Freeze the analysis plan in `docs/decisions.md` with date and commit
   hash.
4. Run the main experiment on two models, in Georgian, with all controls.
5. Analyze results and write the thesis in Georgian, with an English abstract.

## Repository safety

Never commit `.env`, API keys, `results/`, or `*.db`. Do not make real API calls before
running `estimate` and communicating the expected cost. Do not silently resolve open
decisions D5, D8, or D17; ask Te and record agreed outcomes in `docs/decisions.md`.
