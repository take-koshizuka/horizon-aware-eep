#!/usr/bin/env bash
# Run every method for two epochs on synthetic records and evaluate the runs.
# Checks the installation only; the numbers are meaningless.
# Usage: bash scripts/smoke_test.sh [work_dir]
set -euo pipefail
PY="${PYTHON:-python}"
WORK="${1:-$(mktemp -d)}"
DATA="${WORK}/prepared"
RUNS="${WORK}/runs"
mkdir -p "${DATA}/d3d"

"${PY}" - "${DATA}/d3d/records.pkl" <<'EOF'
import pickle, sys
from heep.baselines.features import PAPER_PHYSICAL_SIGNALS
from heep.data.synthetic import make_synthetic_records
records = make_synthetic_records(80, 12, min_len=30, max_len=300, seed=3)
names = list(PAPER_PHYSICAL_SIGNALS) + ["extra_0", "extra_1", "extra_2"]
for record in records.values():
    record["signal_names"] = names
with open(sys.argv[1], "wb") as handle:
    pickle.dump(records, handle)
EOF

FAST=(--device cpu --set train.epochs=2 --set train.warmup_epochs=1 --set train.batch_size=8)
COMMON=(--machine d3d --seed 0 --data-dir "${DATA}")

"${PY}" -m heep.training.train --config configs/tls.yaml "${COMMON[@]}" --out "${RUNS}/tls" "${FAST[@]}" --set target.cohort_horizon=0.04
"${PY}" -m heep.training.train --config configs/hard_eep.yaml "${COMMON[@]}" --out "${RUNS}/hard_eep" "${FAST[@]}" --set target.cohort_horizon=0.04
"${PY}" -m heep.training.train --config configs/survtls.yaml "${COMMON[@]}" --out "${RUNS}/survtls" "${FAST[@]}"
"${PY}" -m heep.training.train_survival --config configs/dsm.yaml "${COMMON[@]}" --out "${RUNS}/dsm" "${FAST[@]}" --set pretrain.iters=50
"${PY}" -m heep.training.train_survival --config configs/dcph.yaml "${COMMON[@]}" --out "${RUNS}/dcph" "${FAST[@]}"
"${PY}" -m heep.training.train_ccnn --config configs/ccnn.yaml "${COMMON[@]}" --out "${RUNS}/ccnn" "${FAST[@]}"
"${PY}" -m heep.baselines.rf "${COMMON[@]}" --horizon-ms 40 --out "${RUNS}/rf"

for method in tls hard_eep survtls dsm dcph ccnn rf; do
  "${PY}" -m heep.evaluation.evaluate_run --run-dir "${RUNS}/${method}" --machine d3d > /dev/null
done
"${PY}" -m heep.evaluation.compare --machine d3d --left "${RUNS}/tls" --right "${RUNS}/rf" \
  --left-name TLS --right-name RF --B 100
echo "smoke test finished: ${WORK}"
