#!/bin/bash
#SBATCH --job-name=cox_rerun
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --array=0-0%1
#SBATCH --output=slurm/array_cox_rerun/output/%A_%a.out
#SBATCH --error=slurm/array_cox_rerun/error/%A_%a.err

# One array for every Cox re-run the output audit found (notebooks/6_debugging/03). The manifest
# comes from pipelines/training/build_cox_rerun_manifest.py: columns
#   task_id  job  scheme  event  target  est_min
# where job is full_cohort | full_cohort_risk | feature_comp. Task N runs its rows (task_id == N)
# through the same runner and arguments as the per-pipeline arrays (array_full_cohort_run.sh,
# array_full_cohort_risk_scores.sh, array_feature_comp.sh). Resources are the largest of the
# three: 48G for the nested-CV risk scores, 6 CPUs for the wide feature-comp modalities.
#
# Rows whose outputs all exist are skipped before Python starts (the runners would skip them
# too, but only after loading the cohort). A deadline guard defers rows that no longer fit, so
# re-running the launcher picks up deferred and failed rows. Treatment anchor only (the audit's
# scope).

PROJECT_ROOT=${PROJECT_ROOT:-/data/gusev/USERS/jpconnor/code/clinical_text_embedding_project}
MANIFEST=${MANIFEST:-$PROJECT_ROOT/slurm/slurm_manifests/cox_rerun_tasks.tsv}

if [[ ! -d "$PROJECT_ROOT" ]]; then
  echo "project root not found: $PROJECT_ROOT"
  exit 1
fi
if [[ ! -f "$MANIFEST" ]]; then
  echo "Manifest not found: $MANIFEST"
  exit 1
fi

cd "$PROJECT_ROOT" || { echo "Failed to cd into $PROJECT_ROOT"; exit 1; }
export PYTHONPATH="$PROJECT_ROOT"

CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX:-/data/gusev/USERS/jpconnor/conda/envs/clinical_notes_project}
PYTHON_BIN=${PYTHON_BIN:-$CONDA_ENV_PREFIX/bin/python}
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable not found: $PYTHON_BIN"
  exit 1
fi
"$PYTHON_BIN" -c "import config" 2>/dev/null || { echo "config not importable - check PYTHON_BIN / PYTHONPATH"; exit 1; }

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

COXNET_MAX_ITER=${COXNET_MAX_ITER:-1000}
COXNET_BACKEND=${COXNET_BACKEND:-threading}
ANCHOR=treatment
TASK_ID=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is not set}

export CTEP_DATA_PATH=${CTEP_DATA_PATH:-${DATA_PATH:-/data/gusev/USERS/jpconnor/data/clinical_text_embedding_project}}
RESULTS_ROOT="$CTEP_DATA_PATH/time-to-event_analysis/results"

mkdir -p slurm/array_cox_rerun/output slurm/array_cox_rerun/error

# Rows of this task, header skipped: "job<TAB>scheme<TAB>event<TAB>target<TAB>est_min".
ROWS=()
while IFS= read -r _line; do ROWS+=("$_line"); done \
  < <(awk -F'\t' -v t="$TASK_ID" 'NR > 1 && $1 == t { print $2 "\t" $3 "\t" $4 "\t" $5 "\t" $6 }' "$MANIFEST")
echo "Task ${TASK_ID}: ${#ROWS[@]} row(s) from $MANIFEST"
if [[ "${#ROWS[@]}" -eq 0 ]]; then
  exit 0
fi

results_dir() {
  case "$1" in
    icd3_post) echo "$RESULTS_ROOT/level_3_ICD_post_results" ;;
    icd4_post) echo "$RESULTS_ROOT/level_4_ICD_post_results" ;;
    phecode_post) echo "$RESULTS_ROOT/phecode_post_results" ;;
    death_met) echo "$RESULTS_ROOT/death_met_results" ;;
    *) return 1 ;;
  esac
}

all_exist() {
  local f
  for f in "$@"; do [[ -f "$f" ]] || return 1; done
}

# True when every output the row's runner writes already exists.
row_done() {
  local job=$1 dir=$2 event=$3 target=$4 m
  case "$job" in
    full_cohort)
      for m in text base; do
        all_exist "$dir/full_cohort/$event/${m}_test.csv" "$dir/full_cohort/$event/${m}_val.csv" \
                  "$dir/full_cohort/$event/${m}_ipcw_reference.csv.gz" || return 1
      done ;;
    full_cohort_risk)
      all_exist "$dir/full_cohort_risk_scores/$event/text_risk_scores.csv" \
                "$dir/full_cohort_risk_scores/$event/base_risk_scores.csv" ;;
    feature_comp)
      all_exist "$dir/feature_comps/$event/${target}_test.csv" "$dir/feature_comps/$event/${target}_val.csv" \
                "$dir/feature_comps/$event/${target}_ipcw_reference.csv.gz" \
                "$dir/held_out_risk_scores/$event/${target}_risk_scores.csv" ;;
    *) return 1 ;;
  esac
}

# --- Deadline guard (as in array_full_cohort_run.sh) ----------------------------------------
TIME_LIMIT_MIN="${TIME_LIMIT_MIN:-}"
if [[ -z "$TIME_LIMIT_MIN" ]] && command -v squeue >/dev/null 2>&1 && [[ -n "${SLURM_JOB_ID:-}" ]]; then
  _tl=$(squeue -h -j "$SLURM_JOB_ID" -O TimeLimit 2>/dev/null | tr -d ' ' || true)
  if [[ "$_tl" =~ ^[0-9]+-([0-9]+):([0-9]+):([0-9]+)$ ]]; then
    _d=${_tl%%-*}; _rest=${_tl#*-}
    TIME_LIMIT_MIN=$(( _d * 1440 + 10#${_rest%%:*} * 60 + 10#$(echo "$_rest" | cut -d: -f2) ))
  elif [[ "$_tl" =~ ^([0-9]+):([0-9]+):([0-9]+)$ ]]; then
    TIME_LIMIT_MIN=$(( 10#${_tl%%:*} * 60 + 10#$(echo "$_tl" | cut -d: -f2) ))
  fi
fi
TIME_LIMIT_MIN="${TIME_LIMIT_MIN:-1440}"
SAFETY_MIN="${SAFETY_MIN:-20}"
DEADLINE_MIN=$(( TIME_LIMIT_MIN - SAFETY_MIN ))
echo "Deadline guard: limit=${TIME_LIMIT_MIN}m safety=${SAFETY_MIN}m usable=${DEADLINE_MIN}m"

TASK_START=$SECONDS
# Per job, the slowest observed actual/estimate ratio in percent (RATIO_<job>, default 100).
ratio() { local v="RATIO_$1"; echo "${!v:-100}"; }
FAILED=()
DEFERRED=()
N_DONE=0
N_SKIPPED=0

for i in "${!ROWS[@]}"; do
  IFS=$'\t' read -r JOB SCHEME EVENT TARGET EST <<< "${ROWS[$i]}"
  LABEL="${JOB}:${SCHEME}:${EVENT}:${TARGET}"
  if ! DIR=$(results_dir "$SCHEME"); then
    echo "[error] unsupported scheme: $LABEL"
    FAILED+=("$LABEL")
    continue
  fi
  if row_done "$JOB" "$DIR" "$EVENT" "$TARGET"; then
    echo "[skip] $LABEL outputs exist"
    N_SKIPPED=$((N_SKIPPED + 1))
    continue
  fi

  ELAPSED_MIN=$(( (SECONDS - TASK_START) / 60 ))
  BUDGET=$(( EST * $(ratio "$JOB") / 100 ))
  [[ "$BUDGET" -lt 1 ]] && BUDGET=1
  if [[ $(( ELAPSED_MIN + BUDGET )) -gt "$DEADLINE_MIN" ]]; then
    for j in $(seq "$i" $(( ${#ROWS[@]} - 1 ))); do
      IFS=$'\t' read -r J S E T _ <<< "${ROWS[$j]}"
      DEFERRED+=("$J:$S:$E:$T")
    done
    echo "[deadline] ${ELAPSED_MIN}m elapsed + ~${BUDGET}m for $LABEL exceeds ${DEADLINE_MIN}m; deferring the rest"
    break
  fi

  echo "== $LABEL (est ${EST}m, budget ${BUDGET}m)"
  ROW_START=$SECONDS
  STATUS=0
  case "$JOB" in
    full_cohort)
      "$PYTHON_BIN" -m pipelines.training.run_full_cohort_event \
        --scheme "$SCHEME" --event "$EVENT" --anchor "$ANCHOR" \
        --n-jobs "${SLURM_CPUS_PER_TASK:-1}" --max-iter "$COXNET_MAX_ITER" --backend "$COXNET_BACKEND" || STATUS=$? ;;
    full_cohort_risk)
      "$PYTHON_BIN" -m pipelines.training.run_full_cohort_risk_scores \
        --scheme "$SCHEME" --event "$EVENT" --anchor "$ANCHOR" \
        --n-jobs "${SLURM_CPUS_PER_TASK:-1}" --max-iter "$COXNET_MAX_ITER" --backend "$COXNET_BACKEND" || STATUS=$? ;;
    feature_comp)
      "$PYTHON_BIN" -m pipelines.training.run_feature_comp_task \
        --scheme "$SCHEME" --event "$EVENT" --modality "$TARGET" --anchor "$ANCHOR" \
        --n-jobs "${SLURM_CPUS_PER_TASK:-1}" --max-iter "$COXNET_MAX_ITER" --backend "$COXNET_BACKEND" || STATUS=$? ;;
    *)
      echo "[error] unknown job: $LABEL"; STATUS=1 ;;
  esac
  ROW_MIN=$(( (SECONDS - ROW_START) / 60 ))
  if [[ "$STATUS" -ne 0 ]]; then
    echo "[error] $LABEL failed (exit $STATUS) after ${ROW_MIN}m"
    FAILED+=("$LABEL")
  else
    N_DONE=$((N_DONE + 1))
  fi
  PCT=$(( ROW_MIN * 100 / (EST > 0 ? EST : 1) ))
  if [[ "$PCT" -gt "$(ratio "$JOB")" ]]; then printf -v "RATIO_$JOB" '%s' "$PCT"; fi
  echo "[time] $LABEL ${ROW_MIN}m (estimated ${EST}m; ${JOB} guard ratio now $(ratio "$JOB")%)"
done

echo "Task ${TASK_ID}: ${N_DONE} finished, ${N_SKIPPED} already done, ${#FAILED[@]} failed, ${#DEFERRED[@]} deferred in $(( (SECONDS - TASK_START) / 60 ))m"
if [[ "${#DEFERRED[@]}" -gt 0 ]]; then
  echo "[deadline] deferred (re-run the launcher to pick them up): ${DEFERRED[*]}"
fi
if [[ "${#FAILED[@]}" -gt 0 ]]; then
  echo "[failed] ${FAILED[*]}"
  exit 1
fi
