#!/usr/bin/env bash
# V8.3 CPU-specific study; original V8.2 code and outputs untouched.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stage=pilot; ontology=data/zenodo/10214515/PropaPhen.owl; explicit=false; pull=(); config=configs/reviewer_v83_ddpf/cpu.json
while (($#)); do
 case "$1" in
   --stage) stage="$2"; shift;;
   --ontology) ontology="$2"; explicit=true; shift;;
   --config) config="$2"; shift;;
   --pull-missing) pull=(--pull-missing);;
   *) echo "Unknown argument: $1" >&2; exit 2;;
 esac
 shift
done
[[ -f "$ontology" ]] || { echo "Ontology missing: $ontology" >&2; exit 1; }
if ! $explicit; then
 actual=$(sha256sum "$ontology" | cut -d' ' -f1)
 [[ "$actual" = 339f563bd73c3e817483ca21ebec9f92e60b32889a2915c6524f9f56899790ce ]] || { echo 'Published ontology hash differs from supplied server log. Review and pass --ontology explicitly.' >&2; exit 1; }
fi
BASE=outputs/realdata/reviewer_revision_v834_cpu
PREVIOUS=outputs/realdata/reviewer_revision_v83_cpu
OLD=outputs/realdata/reviewer_revision_v8_ddpf_final/HIST_sentence_full
GOLD=data/reviewer_v8_ddpf/gold_final/HIST_sentence
R=(python -m scripts.realdata.reviewer_v83_ddpf.runner)
case "$stage" in
 pilot) args=(--sample-pairs 12 --conditions C0 C3);;
 matrix) args=(--sample-pairs 100 --conditions C0 C1 C2 C3 C4 C5);;
 core) args=(--conditions C3);;
 full) args=(--conditions C0 C1 C2 C3 C4 C5);;
 *) echo 'Use --stage pilot|matrix|core|full' >&2; exit 2;;
esac
RUN="$BASE/$stage"; mkdir -p "$RUN"
python -m unittest discover -s tests/realdata -p test_reviewer_v83_ddpf.py -v
# Do not copy manifests or predictions between studies. Copy only cache records,
# preserving key separation between compact and legacy inference protocols.
python -m scripts.realdata.reviewer_v83_ddpf.cache_util "$RUN" "$OLD" "$BASE/pilot" "$BASE/matrix" "$BASE/core" "$PREVIOUS/pilot" "$PREVIOUS/matrix" "$PREVIOUS/core" "$PREVIOUS/full"
"${R[@]}" --full --exploratory --neo4j --ontology "$ontology" --config "$config" --out "$RUN" "${args[@]}" "${pull[@]}"
python -m scripts.realdata.reviewer_v83_ddpf.cache_util --report "$RUN"
printf '\nResults: %s\nReference annotation directory (unchanged): %s\n' "$RUN" "$GOLD"
