#!/bin/bash
# Launch wrapper for array_cox_rerun.sh: re-runs everything the Cox output audit flagged.
#
# Steps (cluster):
#   1. Run notebooks/6_debugging/03_cox_output_audit.ipynb  -> <results>/cox_output_audit/issues.tsv
#   2. python -m pipelines.training.build_cox_rerun_manifest               # dry run: plan + manifest
#      python -m pipelines.training.build_cox_rerun_manifest --quarantine  # move broken outputs aside
#   3. bash slurm/launch_cox_rerun.sh                                      # DRY_RUN=1 to only print
#   4. Re-run step 3 until no task reports deferred or failed rows (finished rows are skipped).
#
# The manifest assigns each row a task_id (cost-packed by the builder), so the array size is
# the largest task_id + 1. Forwarded variables: PROJECT_ROOT, MANIFEST, COXNET_MAX_ITER,
# COXNET_BACKEND, PARTITION, CPUS_PER_TASK, MEMORY, TIME_LIMIT, MAX_CONCURRENT.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/data/gusev/USERS/jpconnor/code/clinical_text_embedding_project}"
MANIFEST="${MANIFEST:-$PROJECT_ROOT/slurm/slurm_manifests/cox_rerun_tasks.tsv}"
PARTITION="${PARTITION:-normal}"
CPUS_PER_TASK="${CPUS_PER_TASK:-6}"
MEMORY="${MEMORY:-48G}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
MAX_CONCURRENT="${MAX_CONCURRENT:-50}"
COXNET_MAX_ITER="${COXNET_MAX_ITER:-1000}"
COXNET_BACKEND="${COXNET_BACKEND:-threading}"

SBATCH_PARTITION_ARGS=()
if [[ -n "$PARTITION" ]]; then
    SBATCH_PARTITION_ARGS=(--partition="$PARTITION")
fi

if [[ ! -f "$MANIFEST" ]]; then
    echo "Error: manifest not found: $MANIFEST (build it with python -m pipelines.training.build_cox_rerun_manifest)"
    exit 1
fi
N_ROWS=$(( $(wc -l < "$MANIFEST") - 1 ))
if [[ "$N_ROWS" -le 0 ]]; then
    echo "Nothing to re-run: $MANIFEST has no rows"
    exit 0
fi
MAX_TASK=$(awk -F'\t' 'NR > 1 && $1 > m { m = $1 } END { print m + 0 }' "$MANIFEST")

echo "Manifest:      $MANIFEST"
echo "Rows:          $N_ROWS"
awk -F'\t' 'NR > 1 { n[$2]++; m[$2] += $6 } END { for (j in n) printf "  %-17s %5d rows, ~%d task-hours\n", j, n[j], m[j] / 60 }' "$MANIFEST"
echo "Array tasks:   $(( MAX_TASK + 1 ))  (--array=0-${MAX_TASK}%${MAX_CONCURRENT})"
echo "Resources:     ${CPUS_PER_TASK} CPUs, ${MEMORY}, ${TIME_LIMIT} per array task"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1: not submitting"
    exit 0
fi

mkdir -p "$PROJECT_ROOT/slurm/array_cox_rerun/output" "$PROJECT_ROOT/slurm/array_cox_rerun/error"
sbatch \
    ${SBATCH_PARTITION_ARGS[@]+"${SBATCH_PARTITION_ARGS[@]}"} \
    --array="0-${MAX_TASK}%${MAX_CONCURRENT}" \
    --cpus-per-task="$CPUS_PER_TASK" \
    --mem="$MEMORY" \
    --time="$TIME_LIMIT" \
    --output="$PROJECT_ROOT/slurm/array_cox_rerun/output/%A_%a.out" \
    --error="$PROJECT_ROOT/slurm/array_cox_rerun/error/%A_%a.err" \
    --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",MANIFEST="$MANIFEST",COXNET_MAX_ITER="$COXNET_MAX_ITER",COXNET_BACKEND="$COXNET_BACKEND" \
    "$PROJECT_ROOT/slurm/array_cox_rerun.sh"
