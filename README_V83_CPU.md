# PreDiViD V8.3 — CPU execution patch

Additive patch based on the actual V8.2 archive. Extract at repository root; the `reviewer_v8_ddpf` module and all V8.2 outputs remain unchanged. V8.3 code lives under `scripts/realdata/reviewer_v83_ddpf`, outputs under `outputs/realdata/reviewer_revision_v83_cpu`. No need to install GPU drivers on this CPU-only server. Use the already-installed V8.2 dependencies.

## Start with the common timed pilot

Stop the old V8.2 job first (Ctrl+C); keep its SQLite DB. Then:

```bash
cd /data/dataRapide/gabriel/DDPF-Health-Risks
source .venv/bin/activate
mkdir -p logs
set -o pipefail
bash scripts/realdata/run_reviewer_v83_cpu.sh --stage pilot --pull-missing \
  2>&1 | tee logs/v83_cpu_pilot.log
```

This selects 12 pairs with a fixed seed from the existing 952-pair retrieval plan, independently of official reference labels. Both model families and all six checkpoints run C0 and C3 on the same pairs: 144 primary decisions plus up to 12 first-model no-inference decisions. Existing graph audit, embedding and retrieval code is retained. The wrapper imports content-addressed cache rows from earlier runs (read-only source) so compatible embeddings and V8.3 decisions can be reused. V8.2 generative decisions have different signatures and are not mixed with compact V8.3 decisions. A resumed run uses the same stage, config, ontology and output directory. Changing code/config/digests requires a new output directory; see the runner's safeguards.

The pilot is exploratory, not a final benchmark or a formal equivalence comparison with V8.2. Read `outputs/realdata/reviewer_revision_v83_cpu/pilot/cpu_timing_report.json`, `llm_errors.jsonl` if present, `semantic_audit.json`, and `model_run_progress.json`. Send the timing report and error log to determine actual runtime. Do not launch the large run if the pilot has high technical failure rates (aim below 5%; on a 12-pair smoke sample, even one failure warrants investigation). Check that actual ontology/static context exists. Zero errors on 12 pairs is not strong statistical assurance.

## CPU settings

* Dual Xeon Silver 4210R: 20 physical cores, 40 logical CPUs, two NUMA nodes; 125 GiB RAM, 96 GiB available in supplied log. Start with `num_thread=20`, sequential model inference. This is a proposed setting, not a measured optimum. A controlled 10/20/40-thread benchmark is recommended before full execution. A modified configuration requires separate output and explicit configuration identity.
* `num_ctx=8192`, not 16384, to reduce KV-cache footprint; all selected facts retained. Conservative character guard rejects oversized payloads instead of knowingly truncating; if real input fails this gate, inspect errors and use a separately frozen larger context. Context length is not a guaranteed speedup.
* Qwen thinking disabled (already disabled in V8.2). Compact JSON with integer relation/subtype/confidence, at most four short fact aliases and a short rationale. Aliases reverse to real IDs before guards/scoring; schema checks reject invalid output. 128-token first budget and one 256-token retry; HTTP/transport failures are not retried blindly. 180-second request timeout, actual retry timing included. No multi-pair batching yet: changing inference granularity would need a separate equivalence check.
* New prompt/score discretization means a new experiment, not byte-identical V8.2 replication. No false guarantee of faster or more accurate inference; test the actual Ollama models.

## Ontology

The three files have different SHA-256 hashes. The wrapper explicitly defaults to the published Zenodo `data/zenodo/10214515/PropaPhen.owl` with expected hash `339f563bd73c3e817483ca21ebec9f92e60b32889a2915c6524f9f56899790ce`. This is a provisional reproducibility choice, not proof this is the exact ontology used to create BioPropaPhenKG+. Confirm lineage and mapping; inspect `semantic_audit.json`. For a verified alternative use `--ontology PATH` before a new study. The input hash is bound in the frozen config. Do not merge the three files silently. The runner retrieves allowlisted static relationships from Neo4j; it does not parse the entire giant BioPropaPhen RDF by default.

## Stages (explicit opt-in)

```bash
bash scripts/realdata/run_reviewer_v83_cpu.sh --stage matrix --pull-missing
bash scripts/realdata/run_reviewer_v83_cpu.sh --stage core --pull-missing
# Only after cost/quality review, if all-pair factorial is affordable:
bash scripts/realdata/run_reviewer_v83_cpu.sh --stage full --pull-missing
```

- `matrix`: fixed 100 candidate pairs, all 6 checkpoints × all 6 conditions (C5 uses three seeds); upper bound 4,800 primary decisions plus 100 no-inference calls; skips unavailable shuffles and reuses matching caches. This is a controlled exploratory ablation subset, not a full forest result.
- `core`: C3 for all selected pairs and six models; up to 5,712 primary decisions + 952 first-model no-inference decisions for current plan. Produces full candidate-pool forests/DAGs and baselines. This is distinct from the sampled matrix.
- `full`: original full-pool factorial: up to 45,696 primary decisions + 952 no-inference decisions before cache hits/eligibility; not the default. CPU cost may remain prohibitive. Do not claim a completed full factorial from the smaller stages.

The pilot and matrix sample use the same seed but are not necessarily nested. All models/conditions within a stage share the same fixed sample. Only score full-forest endpoints on complete runs with appropriately adjudicated reference; report sampled controlled-pair metrics for matrix. Use the existing independent V8.2 gold directory, not inference prompts. Existing V8.2 baseline commands for BoW, Qwen3 embeddings, Node2Vec, and prior auxiliary analyses remain available; the V8.3 wrapper focuses on generative cost and main representation. Gold still requires independent human verification; missing extraction levels and limited document-level provenance remain limitations.

## Local verification

25 unit/regression tests passed. Mocked HTTP CLI smoke test covered compact schema, two families, deterministic pair subset, explicit ontology, same-stage cache resume and timing reporting. Real Neo4j, ontology compatibility and actual model throughput have not been tested here. A real failure could require a new adapter or revised model settings.
