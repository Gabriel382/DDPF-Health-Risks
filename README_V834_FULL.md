# PreDiViD V8.3.4 — full-matrix reference-marker correction

Install by extracting over the V8.3 repository checkout. Stop the old process first. No prior output or cache is deleted. This patch is a full copy of the V8.3 CPU package with the reference-marker correction, not a new experiment design.

```bash
cd /data/dataRapide/gabriel/DDPF-Health-Risks
source .venv/bin/activate
mkdir -p logs
set -o pipefail
bash scripts/realdata/run_reviewer_v83_cpu.sh --stage full --pull-missing 2>&1 | tee logs/v834_cpu_full.log
```

Full mode has no sample-pairs limit: six models × eight conditions (C0–C4 plus C5 with three seeds) × 952 candidate pairs = at most 45,696 primary decisions. The first model has an additional no-inference control (at most 952 decisions), and guard-only variants reuse existing decisions. Shuffle-ineligible pairs and exact cache hits reduce actual calls. The candidate count is recomputed from the prepared data and can differ if inputs change. The original full historical study remains exploratory until independent validation and provenance approval.

The pilot had 12/12 successful Qwen3 4B C0 responses at a mean 7.28 seconds. No C3 timing or large-model speed can be estimated from this log. An optional `--stage pilot` remains available, but full mode does not require it.

## Correction

The old prompt-wide case-insensitive regular expression could match the ordinary relative pronoun “who” in a concept label, even if source and edge provenance passed validation. The exact offending string was not present in the server traceback. The source/edge provenance validation is unchanged. Prompt checking distinguishes ordinary lowercase/title-case pronouns from uppercase reserved organization acronyms and explicit reference markers, including DON identifiers, WHO/ECDC URLs, the organization name and isReported. Explicit marker-bearing fact renderings are excluded consistently from all prompt views; the original facts remain in the graph/export, and no replacement facts are invented. The same filtering applies to static context. An unexpected remaining marker (e.g. in metadata) still stops execution with a more precise diagnostic. All observation blocks are checked before the first LLM call. This is a conservative prompt policy, not proof of source independence or removal of all possible leakage from embeddings.

New outputs: `outputs/realdata/reviewer_revision_v834_cpu/full/`. Prior V8.3 and V8.2 cache databases are imported read-only. Exact cache-key matches are reusable; changed prompts, checkpoint digests, or endpoint URLs will not be reused. This separate directory avoids the existing immutable code-hash guard. Run the same command after interruption. `prompt_reference_audit.json` and `.jsonl` document excluded fact IDs and markers. Review these for scientific interpretation. The benchmark remains separate; no evaluation reference is loaded for inference.

## Verification

28 regression tests passed locally, including three new tests for pronouns, explicit reference markers, identical eligible fact IDs across semantic views, static filtering, audit output, and a residual metadata failure. The exact problematic server label and the real full six-model run have not been tested locally. Keep the current server's model and ontology version fixed during the run. The older `README_V83_CPU.md` describes the earlier output directory and should be read with this addendum.
