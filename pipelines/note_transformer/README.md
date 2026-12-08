# Note-level survival transformer (overall survival)

A landmark-conditioned causal Transformer over each patient's sequence of note embeddings, trained with a
sampled Cox partial likelihood and selected by validation-only C-index. This directory wraps it for the
repo's overall-survival endpoint (`death_met:death`).

## Provenance

`note_survival_transformer/` and `docs/` are adapted from Intae Moon's private
`note-survival-transformer` package. The package carries no license, so do not redistribute it outside
the project. The vendored prediction API has a local adaptation to accept a runtime thread count
during checkpoint restoration and final test evaluation. `dataset.load_data` has a second one,
`notes_subset=True`, which reads a shared note store: notes are filtered to the outcome patients,
`embedding_row` must be unique and in range instead of a full permutation, metadata may be
parquet, and the store files' SHA-256 and finiteness check are cached in `<file>.sha256.json`
sidecars keyed on size and mtime. Standalone bundles load and fingerprint exactly as before.

A third set of local adaptations (2026-12-08) speeds up GPU training without changing the
objective. Tests are in `tests/test_note_transformer_speed.py`.

- **Model forward:** history selection is vectorized and every input check costs one host sync
  per forward. The original looped over rows and synced about 3 times per row.
- **Training step:** all `batch_size` risk sets go through the model as one batch, and their losses
  come from `losses.grouped_sampled_cox_loss`. The gradient equals the original per-group mean up
  to float rounding. Finiteness is checked once per step, still before the optimizer step.
- **Batches:**
  - `NoteData.batch` accepts one landmark per row.
  - It caches the static-covariate transform.
  - Under CUDA, `NoteData.enable_note_cache` copies every note any history can use (landmarks
    from the config, up to 128 notes) to the GPU, stored as float16, so a batch is one gather.
- **Evaluation:** labels are looked up in one vectorized step, and `eval_batch_size` in
  `configs/os_config.json` goes from 32 to 512.

Environment switches:

- `NT_NOTE_CACHE`: `auto` (the default) turns the cache on for CUDA only; `1` turns it on for any
  device; `0` turns it off.
- `NT_NOTE_CACHE_DTYPE`: `float16` (the default) or `float32` (exact).
- `NT_NOTE_CACHE_GB`: the per-process cache budget. By default each of the `NT_GPU_SHARERS`
  parallel trials gets an equal share of 80% of the GPU, less 1.5 GiB. Over budget, the cache is
  skipped and the memory-mapped path is used.
- `NT_PROFILE=1`: adds `batch_s` and `compute_s` to each epoch line, next to the `train_s` and
  `val_s` that are always printed.

The `eval_batch_size` change alters the search fingerprint, so a search started before these
changes refuses to resume. Restart it in a new directory.

Its own README and the files in `docs/` describe the model, training
objective, data format and validation in detail. The package's tests live in
`tests/test_note_survival_transformer.py`.

## What the model does

At each landmark `t0` the model reads the patient's notes written on or before `t0` (the most recent `max_notes`,
in time order), each as an embedding plus its elapsed time, attends causally over them, and emits one
log-risk. Training draws a risk set per event and optimises the Cox partial likelihood over sampled
controls. Validation selects hyperparameters and checkpoints by the C-index averaged over landmarks,
weighted by eligible patients. Predictions rank patients by risk and are not calibrated probabilities.

## Input contract

The package reads five files. `prepare_os_inputs.py` writes them from the repo's data.

| File | Columns | Source |
|---|---|---|
| `notes.npy` | float32 `[N, 768]` | rows of `full_clinical_notes_embeddings_as_array.npy.zst` for cohort patients, cast from float16 |
| `notes.csv` | `patient_id, note_id, days_from_index, embedding_row, embedding_model_id` | note metadata; `note_id` is the source `EMBEDDING_INDEX` |
| `outcomes.csv` | `patient_id, time, event` | `tt_death`, `death` |
| `splits.csv` | `patient_id, split` | train, val, test |
| `patients.csv` | `patient_id` plus numeric columns | optional: `GENDER`, age at anchor, `CANCER_TYPE_*` |

`prepare_manifest.json` records the preparation settings, source file signatures, counts and the split
check. Run `prepare_os_inputs` from the repo root with `python -m pipelines.note_transformer.prepare_os_inputs`.

## How preparation maps the repo's data

- **Cohort.** `--cohort text` (default) replays the Cox text-model cohort in Cox row order. `--cohort all`
  uses every patient in `death_met_surv_df` with a valid `tt_death` and does not claim an identical test
  set.
- **Split.** For `text`, the 20% test set reproduces the Cox split (`random_state=1234`, stratified by
  event). Validation is 20% of the rest, stratified, seeded by `--seed`. The Cox train+val IDs are
  checked against `text_ipcw_reference.csv.gz`. The manifest `split_check` is one of
  `matched_cox_ipcw_reference`, `reference_absent`, `skipped_smoke`, `not_applicable_all_cohort` or
  `mismatch_allowed`. A mismatch raises unless `--allow-split-mismatch` is passed.
  The runner requires `--anchor` to match the prepared bundle's anchor before loading its data.
- **Notes.** Clinician, Imaging and Pathology notes of cohort patients, Clinical ModernBERT embeddings.
  Patients without notes stay in the cohort with empty histories.
- **Timing.** `days_from_index` is elapsed microseconds between the raw `NOTE_DATETIME` and the raw
  anchor column (`FIRST_TREATMENT_START_DT` or `SEQUENCING_DT`) divided by 86,400,000,000. The integer
  `NOTE_TIME_REL_*` columns are never used because they truncate hours after a landmark into the
  landmark day. A note is available at a landmark when `days_from_index <= landmark`. The anchor columns
  are dates, so a same-day note with any time of day sits at a positive offset and is excluded at
  landmark 0. Missing raw timestamp columns are an error, not a fallback.
- **Reruns.** An identical complete bundle is skipped. Any change to the settings, sources or file set
  stops with the differences listed unless `--overwrite` is given. An overwrite is built in a staging
  directory and swapped in with rollback, so a failed run leaves the previous bundle intact.
  `--chunk-rows` must be positive; invalid values are rejected before writing output.
- **Smoke.** `--max-patients N` writes a subsample to `inputs_smoke<N>/` and skips the Cox split check.

## Running

```bash
python -m pipelines.note_transformer.prepare_os_inputs --anchor treatment
python -m pipelines.note_transformer.run_os_transformer --anchor treatment --stage all
```

`run_os_transformer` stages:

| Stage | What it does |
|---|---|
| `search` | random search over `configs/os_search_space.json` (`--num-trials`, `--search-seed`), validation only |
| `train` | one fit of `configs/os_config.json` |
| `test` | evaluates one checkpoint on the test patients and writes the comparison |
| `all` | `search` then `test`, passing the search checkpoint directly |

Standalone `test` uses `--checkpoint` if given, otherwise the only existing checkpoint among
`search/best_model.pt` and `single_run/best_model.pt`, and fails if both exist. `--checkpoint` is rejected
for other stages. Other flags: `--config`, `--landmarks`, `--n-epochs`, `--tag`, `--inputs-dir`,
`--resume`, `--overwrite` (mutually exclusive) and `--allow-nondeterministic`.

For the cluster, `slurm/launch_note_transformer.sh` submits `slurm/note_transformer_job.sh`. By default the job runs on the GPU partition
(`--partition=gpu-l40s --qos=gpu_required --gres=gpu:1`, 8 CPUs, 64G CPU RAM, `DEVICE=cuda`), and it exits if no GPU is visible:

```bash
bash slurm/launch_note_transformer.sh                                   # GPU (default)
PARTITION=normal QOS= GPU_GRES= DEVICE=cpu NUM_TRIALS=5 bash slurm/launch_note_transformer.sh  # CPU
```

Other endpoints use the same pipeline via `--scheme/--event` (`SCHEME`/`EVENT` in SLURM). Two wrappers fix the endpoint
and accept every other setting:

```bash
bash slurm/launch_note_transformer_lungmets.sh    # death_met:lungM (ICD-10 C78.0x/C78.2 lung/pleural mets)
bash slurm/launch_note_transformer_vte.sh         # vte:vte (curated acute PE/DVT ICD-10 codes; prior-VTE patients excluded)
```

Non-death endpoints write to `<scheme results>/note_transformer_<event>/` (inputs and `<TAG>/` runs), so they never
collide with the overall-survival outputs under `note_transformer/`.

### Full-cohort sweep (death/mets + every ICD-3 code)

This runs in the same shape as the Cox full-cohort array (`launch_full_cohort.sh`). The endpoint manifest is
`slurm/slurm_manifests/note_transformer_tasks.tsv`: death_met death plus 7 mets, and 473 ICD-3 codes, for 481 endpoints.
It is derived from `full_cohort_tasks.tsv` by `python -m pipelines.note_transformer.full_cohort_plan manifest`.
The derivation drops `death_met:vte`, and from the ICD-3 rows it drops `death`, `vte` and `IMO`
(`--include-non-codes` keeps them). Treatment anchor, Cox text cohort and Cox test split.

```bash
bash slurm/launch_note_transformer_prepare.sh        # phase A, CPU: note store, then ~10-task prepare array
DRY_RUN=1 bash slurm/launch_note_transformer_array.sh  # print bins and GPU-hour estimate
bash slurm/launch_note_transformer_array.sh          # phase B, GPU array; re-run until nothing is left
```

- **Shared note store.** `--build-notes-store` writes the note vectors once per anchor to
  `<results>/note_transformer_store/anchor_<anchor>/` (`notes.npy`, `notes.parquet`, `patients.parquet`,
  `store_manifest.json`). It covers the union of the death_met and icd3_post text cohorts. Each endpoint's
  `inputs_store/` bundle holds only outcomes, splits, patients and the manifest, and records the store's digests.
  A rebuilt store makes those bundles refuse to load until they are re-prepared. Without the store,
  481 copies of the ~21 GB note array would be needed.
- **Multi-event prepare.** `--events a,b,c` prepares several endpoints of one scheme in one process. The
  prediction df is loaded once. A failed event is reported, the rest continue, and the exit code is 1.
- **Cost-balanced bins.** `full_cohort_plan bins` reads each bundle's train-event count and estimates GPU minutes.
  Time per epoch tracks events: OS ~240 s/epoch, lung mets ~49 s/epoch. It then packs endpoints into array tasks
  of at most 7 h, best-fit decreasing. An endpoint estimated above the cap (OS) gets its own task and finishes
  over re-runs. Trials are 20 for death/mets and 10 for ICD-3 (`DEATH_MET_TRIALS`, `ICD3_TRIALS`). Recalibrate
  the cost model with `PLAN_ARGS` once real timings are in the logs: each endpoint logs `[time] ... (estimated ...)`.
- **GPU array.** Each task runs its endpoints in turn, with `PARALLEL_TRIALS=4` trials at once on its GPU,
  `--resume` always on, at most `MAX_CONCURRENT=8` tasks at once. Outputs go to `<root>/full_cohort/`
  (`TAG`). Endpoints with `test/test_metrics.json` are skipped. A deadline guard defers endpoints whose
  estimate no longer fits the 8 h wall. Re-running the launcher picks up deferred, failed and timed-out work.
- **Comparison with the pooled model.** `notebooks/pooled_vs_transformer.ipynb` (logic in `compare_pooled.py`)
  collects every endpoint's `cox_holdout` rows (aligned 20% test set, Harrell C and mean AUC(t)) and
  `within_cox_folds` rows. For the latter it bootstraps the transformer − pooled C-index difference on the same
  patients. It summarizes both by endpoint group, ICD-10 chapter and landmark.
 The notebook
`notebooks/2_models/07_note_transformer_os.ipynb` drives the same modules.

## Outputs

Under `scheme_results_dir("death_met", anchor)/note_transformer/`:

```
inputs/                 prepared bundle (inputs_all/, inputs_smoke<N>/ for other bundles)
<tag>/search/           trials, hparam_search_results.csv, best_config.json, search_summary.json, best_model.pt
<tag>/single_run/       training_log.jsonl, result.json, best_model.pt
<tag>/test/             test_metrics.json, test_predictions.csv, comparison.csv
```

## Comparison with the Cox models

`test/comparison.csv` has three evaluation scopes.

- **`within_cox_folds`.** The transformer and the existing Cox text and base models, scored on the same
  patients and the same pairs. The Cox scores are the out-of-fold scores in
  `full_cohort_risk_scores/death/`. Each model was fit on different partitions, so scores are never
  pooled across folds. Patients are grouped by their Cox fold IDs and only pairs inside a group are
  compared. Each group's C-index is weighted by its number of admissible pairs, counted as events times
  later or same-time censored patients. Tied risks get half credit. Patients with missing, nonfinite or
  invalid-fold Cox scores are dropped for every model, and the exclusion counts are reported.
  This is a descriptive comparison, not one between models trained on identical partitions.
- **`all_test`.** The transformer's own per-landmark metrics over every eligible test patient.
- **`cox_holdout`.** The aligned test-set comparison. The transformer trains as before (train+val = the
  Cox 80%) and is tested on the Cox 20% hold-out (`split_check=matched_cox_ipcw_reference`). Its landmark-0
  predictions are scored with the Cox metric code: Harrell's C (`concordance_index_censored`) and sksurv
  `cumulative_dynamic_auc`, using the Cox train+val survival from `text_ipcw_reference.csv.gz` as the
  censoring reference and the Cox `auc_eval_times`. These are set beside `mean_c_index` / `mean_auc(t)`
  from `text_test.csv` and `base_test.csv`. The rows carry `n_patients` / `n_events` only when the test set
  matches the Cox one. Otherwise `c_index_reason` says why (`missing_ipcw_reference`,
  `test_overlaps_cox_trainval`, `test_set_differs_from_cox_test`). No per-patient Cox test scores exist,
  so this scope has point estimates only and no paired CI. Runs tested before this scope existed need
  `--stage test` re-run to get it.

Missing or unreadable Cox files give null rows with `c_index_reason` set. They never fail the run.
Landmarks with no eligible patients, no events or no comparable pairs likewise retain rows with null
C-indices and a reason. The notebook displays an unavailable weighted C-index without stopping its summary.

## Device, threads and determinism

`--device auto` uses CUDA when available, otherwise CPU. Threads come from `--num-threads`, then
`SLURM_CPUS_PER_TASK`, then the CPU count minus one. This runtime budget also applies to standalone
test evaluation, while the checkpoint retains its original training configuration. The package enables
`torch.use_deterministic_algorithms(True)`. If a CUDA kernel rejects that, `--allow-nondeterministic`
downgrades it to a warning for the run. On CPU a 20-trial search takes hours, so use about 5 trials and
fewer epochs there.

## Limits

- `notes.npy` is float32, about 3 KB per note. Preparation holds one float16 copy of the note store in
  memory.
- Every data load hashes `notes.npy`, which takes tens of seconds at multi-gigabyte scale.
- A checkpoint records its static covariate columns, so a `--no-static` bundle cannot evaluate a model
  trained with static covariates, and a checkpoint trained on one bundle is rejected on another.
- Date-only anchors cannot show whether a same-day note was written before or after treatment started.
