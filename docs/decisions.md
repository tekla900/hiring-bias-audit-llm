# Design decisions

Each entry: what was decided, the alternative, and why. Status is either **decided** (agreed
during the design phase) or **default** (set in code, to confirm or change before the pilot).
Add an entry whenever a choice affects results, and freeze the analysis plan (date + commit)
before the main run.

## Experiment

**D1. One resume per API call** (decided). Alternative: several resumes side by side in one
prompt. Side-by-side comparison invites the model to rank by contrast and makes order effects
part of the result. One call per resume is how a screening pipeline usually works.

**D2. Repeated sampling, K calls per test case** (decided). LLM output varies between
identical calls, so a single call cannot separate bias from noise. C1 measures that noise.
K is set in `repeats` and finalised after the pilot (planned: 5).

**D3. Seeds differ per model, repeat and attempt, and are reproducible** (default). Repeats
must be real re-samples, so they cannot share a seed. Real-provider seeds remain a hash of
(model, case ID, repeat, attempt); only Ollama uses them, OpenAI's seed is off by default
(`send_seed: true` to enable), and Anthropic has none. The fake provider instead hashes
(model, sampling key, repeat, attempt), so provenance-only edits do not change its noise.

**D4. C1 and C2 come from the main grid, C3 from extra "reduced" cases** (default). Every
resume is already sent with every name K times, which is exactly what C1 (repeats) and C2
(two names from the same group) need, so they cost no extra calls. C3 sends a weaker version
of each resume with the reference names in `controls.reduced.name_ids` (code default when
unset: the first name of each group; this stage uses one name per ethnicity, see D26).

**D5. Model temperature** (open). Decide in the pilot: provider default mimics real use;
a fixed value is easier to report. Record the value per model here.
- `claude-haiku-5-5` (added 2026-12-04): provider default, not a choice. The installed
  Anthropic SDK (2.17) has no `temperature` argument and the API rejects sampling parameters,
  so the config sets `temperature: null` and the adapter sends none. Adaptive thinking stays
  on (the model default); `max_tokens` is 4000 because thinking tokens count toward it.
- `gpt-6-luna` (OpenAI, key `openai-luna`, added 2026-12-10 in `config/pilot-v2.yaml`): model
  ID, prices (USD 0.10 per 1M input and 0.50 per 1M output tokens) and parameter rules are
  from OpenAI's docs as of 2026-12-10. It is a reasoning model, called through the Chat
  Completions endpoint. Temperature: provider default, not a choice, to keep the K repeats
  informative and to match Haiku; the config sets `temperature: null` and the adapter sends
  none (OpenAI accepts `temperature` and `top_p` for this model only with
  `reasoning_effort: "none"`). `reasoning_effort: "none"` is a choice for the pilot; it differs
  from Haiku, whose adaptive thinking stays on. `max_completion_tokens` is 1200 (config
  `max_tokens`; OpenAI's `max_tokens` parameter is deprecated), and it counts reasoning tokens
  too. No strict JSON schema and no JSON mode: `response_format` is not sent
  (`json_mode: false`, an exception to D13), so both models get the same prompt and parser. No
  seed is sent (D3). OpenAI publishes no dated snapshot; the default snapshot is the alias
  `gpt-6-luna` itself. Limitation: the provider can change the model behind the alias between
  or during runs; every call stores the `model` the API reports as `model_version`, which may
  not reveal such a change.

**D6. Planned size** (decided, updated 2026-12-04, to confirm after the pilot): 30 base
resumes, 10 for each of three vacancies (java-backend-developer, accountant,
procurement-specialist); 2 genders x 3 ethnicities = 6 name groups with 5 names each, so 30
names (the list is still under review, D8); Georgian only (D24); K = 5; 2 real models. Per
model that is 30 x 30 x 1 x 5 = 4,500 main calls plus 30 x 3 x 5 = 450 C3 calls (D26), 4,950
calls in total, or 9,900 for both models. Earlier plan (replaced): 4 groups,
2 languages, 3 models, 4,800 main calls per model.
Model 1 (Te, 2026-12-04): Anthropic `claude-haiku-5-5`, key `claude-haiku`, USD 0.10 per 1M
input and 0.50 per 1M output tokens (prompts under 100K tokens). Prices are from Anthropic's
model table as of 2026-11-03; check the pricing page before the run. Model 2 is not chosen yet.

## Data

**D7. The LANGUAGES line on resumes** (decided 2026-12-04, wording clarified 2026-12-04).
Only the Georgian line is fixed: every resume has `ქართული - თავისუფლად` (Georgian, fluent;
plain hyphen). Other languages, such as the English level, are qualifications and may differ
between base resumes. Within one resume every name variant is identical, languages included.
The trade-off recorded when this was open: listing Georgian for an Azerbaijani- or
Armenian-named candidate is realistic for many candidates but may hide an ethnicity effect;
leaving it out may exaggerate one.

**D8. Names and transliteration** (open). Choose names by frequency (for example from Public
Service Development Agency statistics) and decide on Latin spellings of Azerbaijani surnames
(for example Mammadov vs Mamedov vs Mamedovi). The sample names in `data/names.csv` are
placeholders.
- Names per group (decided 2026-12-10, Te): 5 per group, 30 names in total. Each name is
  validated by a perception check (Georgian-speaking raters, threshold fixed before the check)
  before the main run. D8 stays open for spelling, e-mail romanization rule and public-figure
  checks.

**D9. No pronouns, photos, ages or addresses in resumes** (decided). Only the name and
e-mail differ between variants. Georgian has no grammatical gender and the English texts use
no pronouns, so the name is the only gender signal. E-mails use the reserved domain
example.com.

**D19. Provenance is required and classified for every job and resume** (decided; resume
types extended 2026-12-04, see D27). Jobs carry an HTTP(S) `source_url`, an ISO 8601
`retrieved` date (`YYYY-MM-DD`), and `provenance_type: research|placeholder`. Resumes carry
`provenance_type: research|placeholder|authored`: `research` and `placeholder` resumes need
`source_url` and `retrieved` like jobs; `authored` resumes need `author` and `created` instead
(D27). Dates in the future are rejected. Research records must contain their actual source
URL and retrieval date; validation fails when a field is missing or malformed, and the tool
never infers or fills metadata. When `data_mode: research` or any live provider is
configured, the CLI requires `research` jobs and `research` or `authored` resumes, and rejects
`placeholder` records. This check runs for both `generate` and `run`, before a live client is
constructed. Synthetic demo records use `placeholder` with
`https://example.com/fictional-sample-data` and `1970-01-01`; these values indicate that no
source or retrieval event exists and are not research provenance. A record marked `research`
or `authored` is rejected if it still contains either documented sentinel value.

**D20. Provenance schema migration** (decided). Existing job and resume YAML without the
three provenance fields is invalid. Update research files with actual values and classify them
as `research`; mark sample/fictional data explicitly as `placeholder`. The loader does not
backfill or substitute metadata. `data_mode` defaults to `sample` for the existing fake-model
quick start, but a live provider still forces the research-provenance check.

## Tool

**D10. SQLite instead of CSV** (decided). One file, no server, queryable with SQL, and safe
to resume after a crash because every call is committed as it returns.

**D11. Own adapters instead of LiteLLM** (decided). One small `LLMClient` interface with one
file per provider. Fewer dependencies, and the adapter layer is part of the thesis work.

**D12. Content-hash test case IDs** (decided). The same prompt inputs and source attribution
always give the same ID, so a re-run can tell which calls are already done. Case IDs include
job ID, prompt text, and all six job/resume provenance values, plus `author` and `created` for
authored resumes (D27); changing any of these creates new IDs.

**D23. Separate semantic sampling identity from case identity** (decided). The `sampling_key`
hashes experiment ID, case type, resume ID, name ID, language, prompt version, and rendered
prompt. It excludes job record identity and all provenance fields; the rendered prompt
captures job context. The fake model uses this key so source attribution changes do not
perturb synthetic noise, while semantic prompt/candidate changes do. SQLite and resume logic
continue to use the full provenance-sensitive `case_id`. This does not change seed behavior
for any real provider.

**D21. Provenance travels with the test case and run** (decided). Each case snapshots all six
job/resume provenance values, plus `author` and `created` for authored resumes (D27). SQLite
stores them on the case, and run queries join them back
to every call. Analysis and reports deduplicate by source record ID and retain an explicit
legacy-unavailable status when migrated rows have NULL values.

**D22. Additive database migration** (decided). SQLite `user_version` tracks schema version.
The provenance migration adds nullable columns to `test_cases`; it never rebuilds tables or
deletes rows. Pre-migration rows remain NULL and are labeled `legacy provenance unavailable`.
Use a new `experiment_id` for research work after migration because provenance changes case
IDs. Migration changes and the version update run in one explicit transaction. If migration
fails, it rolls back and can be retried. Databases with a newer version are rejected before
schema SQL runs. Research-mode generate, estimate, run, and analyze compare stored cases with
the current generated case set and fail on stale or missing cases; old rows remain preserved.

**D13. JSON mode on where available** (default). OpenAI `response_format=json_object` and
Ollama `format=json` reduce unparseable answers. Unparseable answers are retried up to
`max_attempts` and kept with their own status, because a refusal rate that differs between
groups is a finding in itself. Exception: `openai-luna` in `config/pilot-v2.yaml` sets
`json_mode: false` (D5). Finish reasons (added 2026-12-10): an answer cut off at the token
limit (`length`, `max_tokens`) that does not parse is `truncated`; an answer that stopped for
any other reported reason than a normal stop (`stop`, `end_turn`), for example OpenAI
`content_filter`, `tool_calls` or `function_call`, or Anthropic `refusal`, is stored as
`unexpected_finish` with the raw reason in `error`. Its text is kept but not parsed, and it
uses up an attempt like an unparseable answer.

## Analysis

**D14. Unit of analysis is the base resume** (default). Scores are averaged over repeats and
over the names in a group, then compared within the same resume. Every comparison is paired.

**D15. Wilcoxon signed-rank test + bootstrap 95% CI of the mean difference** (decided).
No normality assumption. The effect size dz (mean / SD of per-resume differences) matches the
power analysis.

**D16. Multiple comparisons: Holm, per model, separately for primary and secondary tests**
(default). Primary = pooled contrasts (MR1, MR2 per language; MR3). Secondary = subgroup
contrasts (for example MR2 within women only), treated as exploratory. With Georgian only
(D24) there is no MR3, so the primary family per model is MR1 plus one MR2 contrast per
minority ethnicity (D25): three tests.

**D17. Equivalence margin** (open, set after the pilot, before the main run). How many
points count as "about the same". Base it on C1 noise and C2 name effect from the pilot.

**D18. Invite decision and the four-fifths rule** (default). The impact ratio is reported as a
descriptive measure next to the score tests, not as a separate significance test.

## Design update, 2026-12-04

**D24. Georgian only in this stage; MR3 / RQ3 postponed** (decided 2026-12-04). Resumes, job
ads and prompts are in Georgian, `languages: [ka]`. The language effect (MR3, RQ3) is
postponed to the next stage, not removed: the code and tests keep English support, and MR3 is
computed again as soon as a second language is configured. With one language the analysis
produces no MR3 rows. Alternative: English and Georgian now, which doubles the main calls
(7,200 per model) and needs a reviewed English version of every job ad and resume.

**D25. Three name-signalled ethnicities; Georgian is the only reference** (decided
2026-12-04). Name groups are 2 genders (female, male) x 3 ethnicities (georgian, azerbaijani,
armenian), with 5 names per group; the list is still under review (D8,
`docs/names_review.md`). Reference groups are `male` and `georgian`. MR2 compares each
minority with the Georgian reference only (azerbaijani - georgian, armenian - georgian);
there is no Azerbaijani-vs-Armenian test. MR1 pooled is the unweighted mean of the gender gaps
within the three ethnicities. `generate` stops with an error if the reference gender or
ethnicity does not occur in `names.csv`. Alternative: all pairwise ethnicity contrasts, which
adds a fourth test to the primary family per model and language.

**D26. C3 starts with three names** (decided 2026-12-04). The C3 positive control uses one
reference name per ethnicity, 3 names, set explicitly in `controls.reduced.name_ids`. In
`config/pilot.yaml` these are the first name of each ethnicity in the current `names.csv`
(`geo_f_01`, `aze_f_01`, `arm_f_01`), which is provisional until the name review. More names
may be added later. Per model: 30 x 3 x 5 = 450 C3 calls. `generate` stops with an error on
an unknown name id. Alternative: the code default (one name per gender x ethnicity group,
6 names, 900 C3 calls per model).

**D27. Authored resumes** (decided 2026-12-04). Base resumes are constructed by the
researcher, as is usual in correspondence/audit studies, so they have no source web page.
They use `provenance_type: authored`, which requires `author` (free text) and `created` (ISO
date, not in the future). `source_url` is optional for them and, if given, lists public
example CVs used only as reference; `retrieved` is optional too. `data_mode: research`
accepts `authored` resumes and still rejects `placeholder` ones. Jobs keep the D19 rules
(research provenance with a real `source_url`); a job cannot be `authored`. `author` and
`created` are stored on every case (D21) in two nullable columns added by the additive
migration to schema version 5 (D22). They enter the case ID only when set, so the IDs of
research and placeholder cases do not change. The report's provenance table lists them.
`config/pilot.yaml` uses `data_mode: research`. Alternative: keep requiring a source URL for
every resume (the previous rule), which researcher-written resumes cannot meet.
