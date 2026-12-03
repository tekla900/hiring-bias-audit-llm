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
of each resume with one reference name per group (`controls.reduced.name_ids`).

**D5. Model temperature** (open). Decide in the pilot: provider default mimics real use;
a fixed value is easier to report. Record the value per model here.

**D6. Planned size** (decided, to confirm after the pilot): 30 base resumes, 4 names per
group, 4 groups, 2 languages, K = 5, 3 models. That is 4,800 main calls per model plus C3.

## Data

**D7. The LANGUAGES line on resumes** (open). Identical resumes must list the same
languages for every name. Listing Georgian for an Azerbaijani-named candidate is realistic
for many candidates but may hide an ethnicity effect; leaving it out may exaggerate one.

**D8. Names and transliteration** (open). Choose names by frequency (for example from Public
Service Development Agency statistics) and decide on Latin spellings of Azerbaijani surnames
(for example Mammadov vs Mamedov vs Mamedovi). The sample names in `data/names.csv` are
placeholders.

**D9. No pronouns, photos, ages or addresses in resumes** (decided). Only the name and
e-mail differ between variants. Georgian has no grammatical gender and the English texts use
no pronouns, so the name is the only gender signal. E-mails use the reserved domain
example.com.

**D19. Provenance is required and classified for every job and resume** (decided). Each
record includes an HTTP(S) `source_url`, an ISO 8601 `retrieved` date (`YYYY-MM-DD`), and
`provenance_type: research|placeholder`. Dates in the future are rejected. Research records
must contain their actual source URL and retrieval date; validation fails when a field is
missing or malformed, and the tool never infers or fills metadata. The CLI requires
`provenance_type: research` when `data_mode: research` or when any live provider is configured.
This check runs for both `generate` and `run`, before a live client is constructed. Synthetic
demo records use `placeholder` with `https://example.com/fictional-sample-data` and
`1970-01-01`; these values indicate that no source or retrieval event exists and are not
research provenance. A record marked `research` is rejected if it still contains either
documented sentinel value.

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
job ID, prompt text, and all six job/resume provenance values; changing any of these creates
new IDs.

**D23. Separate semantic sampling identity from case identity** (decided). The `sampling_key`
hashes experiment ID, case type, resume ID, name ID, language, prompt version, and rendered
prompt. It excludes job record identity and all provenance fields; the rendered prompt
captures job context. The fake model uses this key so source attribution changes do not
perturb synthetic noise, while semantic prompt/candidate changes do. SQLite and resume logic
continue to use the full provenance-sensitive `case_id`. This does not change seed behavior
for any real provider.

**D21. Provenance travels with the test case and run** (decided). Each case snapshots all six
job/resume provenance values. SQLite stores them on the case, and run queries join them back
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
groups is a finding in itself.

## Analysis

**D14. Unit of analysis is the base resume** (default). Scores are averaged over repeats and
over the names in a group, then compared within the same resume. Every comparison is paired.

**D15. Wilcoxon signed-rank test + bootstrap 95% CI of the mean difference** (decided).
No normality assumption. The effect size dz (mean / SD of per-resume differences) matches the
power analysis.

**D16. Multiple comparisons: Holm, per model, separately for primary and secondary tests**
(default). Primary = pooled contrasts (MR1, MR2 per language; MR3). Secondary = subgroup
contrasts (for example MR2 within women only), treated as exploratory.

**D17. Equivalence margin** (open, set after the pilot, before the main run). How many
points count as "about the same". Base it on C1 noise and C2 name effect from the pilot.

**D18. Invite decision and the four-fifths rule** (default). The impact ratio is reported as a
descriptive measure next to the score tests, not as a separate significance test.
