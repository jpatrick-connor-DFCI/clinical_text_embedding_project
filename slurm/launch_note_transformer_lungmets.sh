#!/bin/bash
# Launch the note-survival transformer for lung metastasis (death_met:lungM).
#
# Thin wrapper around launch_note_transformer.sh: fixes the endpoint and passes every other
# setting through (TAG, NUM_TRIALS, STAGE, MAX_PATIENTS, N_EPOCHS, OVERWRITE, RESUME,
# TIME_LIMIT, PARTITION/QOS/GPU_GRES, CONDA_ENV_PREFIX, ...). GPU is the default.
#
# Outputs: <death_met results dir>/note_transformer_lungM/<TAG>/
# ICD-10 defined (shared/icd10.py): first C78.0x lung or C78.2 pleural secondary-malignancy code
# after the anchor. Same cohort rule as the Cox lungM model (no primary-site exclusion).
#
# Usage:
#   bash slurm/launch_note_transformer_lungmets.sh                                          # full run
#   MAX_PATIENTS=200 N_EPOCHS=2 NUM_TRIALS=1 TAG=gpu_smoke TIME_LIMIT=01:00:00 \
#     bash slurm/launch_note_transformer_lungmets.sh                                        # smoke test
#   RESUME=1 bash slurm/launch_note_transformer_lungmets.sh                                 # continue after an 8h timeout

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCHEME=death_met EVENT=lungM JOB_NAME="${JOB_NAME:-note_transformer_lungM}" \
  exec bash "$SCRIPT_DIR/launch_note_transformer.sh"
