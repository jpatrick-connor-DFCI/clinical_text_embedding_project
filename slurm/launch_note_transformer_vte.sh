#!/bin/bash
# Launch the note-survival transformer for venous thromboembolism (vte:vte).
#
# Thin wrapper around launch_note_transformer.sh: fixes the endpoint and passes every other
# setting through (TAG, NUM_TRIALS, STAGE, MAX_PATIENTS, N_EPOCHS, OVERWRITE, RESUME,
# TIME_LIMIT, PARTITION/QOS/GPU_GRES, CONDA_ENV_PREFIX, ...). GPU is the default.
#
# Outputs: <vte results dir>/note_transformer_vte/<TAG>/
# ICD-10 defined: curated acute PE/DVT codes (Ang Li definition, shared/vte.py); patients with VTE on or before the anchor are
# excluded (vte_surv_df). This is the Khorana-comparison endpoint.
#
# Usage:
#   bash slurm/launch_note_transformer_vte.sh                                          # full run
#   MAX_PATIENTS=200 N_EPOCHS=2 NUM_TRIALS=1 TAG=gpu_smoke TIME_LIMIT=01:00:00 \
#     bash slurm/launch_note_transformer_vte.sh                                        # smoke test
#   RESUME=1 bash slurm/launch_note_transformer_vte.sh                                 # continue after an 8h timeout

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCHEME=vte EVENT=vte JOB_NAME="${JOB_NAME:-note_transformer_vte}" \
  exec bash "$SCRIPT_DIR/launch_note_transformer.sh"
