"""Build one Cox re-run manifest from the output audit (notebooks/6_debugging/03_cox_output_audit).

The audit's ``issues.tsv`` lists every missing or broken output of the three Cox runners. This
turns it into ``slurm/slurm_manifests/cox_rerun_tasks.tsv``: one row per runner call, packed into
array tasks by estimated cost, for ``slurm/launch_cox_rerun.sh``.

    task_id  job               scheme     event  target     est_min
    0        full_cohort       icd3_post  K11    text       75
    0        full_cohort_risk  icd4_post  R13.1  base       75
    1        feature_comp      icd4_post  C34.1  prs        45

``job`` picks the runner (``run_full_cohort_event``, ``run_full_cohort_risk_scores``,
``run_feature_comp_task``). ``target`` is the model (``text``/``base``) or the modality. It is
informational for the full-cohort runners, which redo every missing model of the endpoint in one
call.

Every runner skips outputs that already exist, so a missing output only needs its row. A broken
one also has to be moved out of the way, or the runner skips it. ``--quarantine`` moves those
files, never deletes them, to ``<results>/cox_rerun_quarantine/<stamp>/`` under the same relative
path. The broken files are:

- the ``*_test.csv`` / ``*_val.csv`` / ``*_ipcw_reference.csv.gz`` of a model whose test row has
  NaN metrics, a tied or near-chance AUC, or a NaN mean AUC (all fixed by the scoring change in
  ``survival/cox_models/_common.evaluate_surv_model``);
- risk-score files with non-finite or constant scores.

Without ``--quarantine`` it only prints what it would move. Endpoints the runner skip-reported
(class ``skipped`` in the audit) are left out: re-running them would only skip again.

Usage (cluster):
    python -m pipelines.training.build_cox_rerun_manifest                 # dry run: manifest + plan
    python -m pipelines.training.build_cox_rerun_manifest --quarantine    # also move broken files
    bash slurm/launch_cox_rerun.sh
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

JOBS = ("full_cohort", "full_cohort_risk", "feature_comp")
BIG_MODALITIES = {"text", "somatic", "prs"}
BROKEN_TEST = ("nan_metrics", "constant_auc_0.5", "partially_tied_auc", "auc_near_chance", "nan_auc_only")
BROKEN_RISK = ("nonfinite_scores", "constant_scores")
HARD_MISSING = ("missing", "unreadable", "empty", "bad_test_rows", "no_column")

# Per-call cost estimates (minutes) from the existing launchers' sizing notes: a full-cohort row
# fits text + base (~75m); a risk-score row runs nested CV (~75m budget); a feature-comp call is
# ~2.5-11m grid + ~16-49m held-out risk for the wide modalities, a few minutes for the narrow ones.
EST_MIN = {"full_cohort": 75, "full_cohort_risk": 75, "feature_comp_big": 45, "feature_comp_small": 10}

MANIFEST_HEADER = ("task_id", "job", "scheme", "event", "target", "est_min")


def _problem_class(problem: str) -> str:
    return problem.split(":", 1)[0]


def _modality(file: str) -> str:
    return file.removeprefix("held_out/").split("_", 1)[0]


def read_issues(path: str) -> list[dict]:
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def plan_reruns(issues: list[dict]) -> tuple[list[tuple[str, str, str, str]], list[tuple[str, str, str, str]]]:
    """``(rows, stale)`` from the audit's issues.

    rows:  ``(job, scheme, event, target)``, one per runner call needed.
    stale: ``(pipeline, scheme, event, file)`` of existing broken outputs to quarantine first.
    """
    need = defaultdict(set)            # (job, scheme, event) -> targets
    stale = set()
    by_model = defaultdict(dict)       # (pipeline, scheme, event, model) -> {file: class}
    for r in issues:
        pipe, scheme, event, file = r["pipeline"], r["scheme"], r["event"], r["file"]
        cls = _problem_class(r["problem"])
        if pipe == "full_cohort":
            by_model[(pipe, scheme, event, file.split("_", 1)[0])][file] = cls
        elif pipe == "feature_comps":
            by_model[(pipe, scheme, event, _modality(file))][file] = cls
        elif pipe == "full_cohort_risk_scores":
            model = file.split("_", 1)[0]
            if cls == "skipped":
                continue
            if cls in HARD_MISSING or cls in BROKEN_RISK:
                need[("full_cohort_risk", scheme, event)].add(model)
            if cls in BROKEN_RISK:
                stale.add((pipe, scheme, event, file))
        else:
            raise ValueError(f"unknown pipeline in issues.tsv: {pipe!r}")

    for (pipe, scheme, event, model), files in by_model.items():
        classes = set(files.values())
        if classes <= {"skipped"}:
            continue
        job = "full_cohort" if pipe == "full_cohort" else "feature_comp"
        test_file = f"{model}_test.csv"
        if classes & set(HARD_MISSING):
            need[(job, scheme, event)].add(model)
        if files.get(test_file) in BROKEN_TEST:
            need[(job, scheme, event)].add(model)
            # The grid outputs of one model run go together: the runner redoes them only when
            # one is absent, so move all three that exist.
            for suffix in ("_test.csv", "_val.csv", "_ipcw_reference.csv.gz"):
                f = f"{model}{suffix}"
                if files.get(f) not in HARD_MISSING:
                    stale.add((pipe, scheme, event, f))
        for f, cls in files.items():
            if f.startswith("held_out/") and cls in BROKEN_RISK:
                need[(job, scheme, event)].add(model)
                stale.add((pipe, scheme, event, f))

    rows = []
    for (job, scheme, event), targets in need.items():
        if job == "feature_comp":
            rows.extend((job, scheme, event, m) for m in sorted(targets))
        else:
            rows.append((job, scheme, event, ",".join(sorted(targets))))
    return sorted(rows), sorted(stale)


def row_cost(job: str, target: str) -> int:
    if job == "feature_comp":
        return EST_MIN["feature_comp_big" if target in BIG_MODALITIES else "feature_comp_small"]
    return EST_MIN[job]


def pack(rows, cap_min: int) -> list[tuple[int, tuple]]:
    """Longest-first greedy packing into tasks of at most ``cap_min`` estimated minutes.

    Tasks hold mixed jobs; a row longer than the cap gets a task of its own.
    """
    loads: list[int] = []
    out = []
    for row in sorted(rows, key=lambda r: (-row_cost(r[0], r[3]), r)):
        cost = row_cost(row[0], row[3])
        best = None
        for i, load in enumerate(loads):
            if load + cost <= cap_min and (best is None or load > loads[best]):
                best = i          # best fit: the fullest task the row still fits in
        if best is None:
            loads.append(cost)
            best = len(loads) - 1
        else:
            loads[best] += cost
        out.append((best, row))
    return sorted(out, key=lambda x: (x[0], x[1]))


def stale_path(results: str, pipeline: str, scheme: str, event: str, file: str) -> str:
    """Path of an audited file (treatment anchor, as the audit and the default manifests use)."""
    from schemes import SCHEMES
    root = os.path.join(results, SCHEMES[scheme]["results_dir"])
    if pipeline == "full_cohort":
        return os.path.join(root, "full_cohort", event, file)
    if pipeline == "full_cohort_risk_scores":
        return os.path.join(root, "full_cohort_risk_scores", event, file)
    if file.startswith("held_out/"):
        return os.path.join(root, "held_out_risk_scores", event, file.removeprefix("held_out/"))
    return os.path.join(root, "feature_comps", event, file)


def quarantine(paths: list[str], results: str, apply: bool) -> int:
    dest_root = os.path.join(results, "cox_rerun_quarantine", time.strftime("%Y%m%d-%H%M%S"))
    moved = 0
    for src in paths:
        if not os.path.exists(src):
            continue
        dest = os.path.join(dest_root, os.path.relpath(src, results))
        if apply:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.move(src, dest)
        moved += 1
    verb = "moved" if apply else "would move"
    print(f"[quarantine] {verb} {moved}/{len(paths)} broken file(s) to {dest_root}")
    return moved


def write_manifest(packed, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\t".join(MANIFEST_HEADER) + "\n")
        for task_id, (job, scheme, event, target) in packed:
            f.write(f"{task_id}\t{job}\t{scheme}\t{event}\t{target}\t{row_cost(job, target)}\n")


def main(argv=None) -> None:
    from config import SURV_PATH

    results = os.path.join(SURV_PATH, "results")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--audit-dir", default=os.path.join(results, "cox_output_audit"))
    ap.add_argument("--results", default=results)
    ap.add_argument("--out", default=os.path.join(ROOT, "slurm", "slurm_manifests", "cox_rerun_tasks.tsv"))
    ap.add_argument("--cap-min", type=int, default=1200, help="estimated minutes per array task (24h wall)")
    ap.add_argument("--jobs", default=",".join(JOBS), help="comma list of jobs to include")
    ap.add_argument("--schemes", default="", help="comma list to restrict, e.g. icd3_post,death_met")
    ap.add_argument("--quarantine", action="store_true", help="move broken outputs aside (default: dry run)")
    a = ap.parse_args(argv)

    jobs = set(a.jobs.split(","))
    unknown = jobs - set(JOBS)
    if unknown:
        ap.error(f"unknown job(s): {sorted(unknown)}")
    keep = set(filter(None, a.schemes.split(",")))
    rows, stale = plan_reruns(read_issues(os.path.join(a.audit_dir, "issues.tsv")))
    rows = [r for r in rows if r[0] in jobs and (not keep or r[1] in keep)]
    job_of = {"full_cohort": "full_cohort", "full_cohort_risk_scores": "full_cohort_risk", "feature_comps": "feature_comp"}
    stale = [s for s in stale if job_of[s[0]] in jobs and (not keep or s[1] in keep)]

    packed = pack(rows, a.cap_min)
    write_manifest(packed, a.out)
    n_tasks = 1 + max((t for t, _ in packed), default=-1)
    print(f"[manifest] {len(rows)} row(s) in {n_tasks} task(s) -> {a.out}")
    for (job, scheme), n in sorted(Counter((r[0], r[1]) for r in rows).items()):
        print(f"  {job:17s} {scheme:13s} {n}")
    total = sum(row_cost(r[0], r[3]) for r in rows)
    print(f"[estimate] {total / 60:.0f} CPU-task hours in total")
    quarantine([stale_path(a.results, *s) for s in stale], a.results, a.quarantine)
    if stale and not a.quarantine:
        print("[note] dry run: re-run with --quarantine before launching, or the broken outputs are skipped as done")


if __name__ == "__main__":
    main()
