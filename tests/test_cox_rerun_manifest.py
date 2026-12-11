"""build_cox_rerun_manifest: audit issues -> one packed re-run manifest + the broken files to move."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.training import build_cox_rerun_manifest as b  # noqa: E402


def issue(pipeline, scheme, event, file, problem):
    return {"pipeline": pipeline, "scheme": scheme, "event": event, "file": file, "problem": problem, "skip_report": ""}


def missing_model(pipeline, scheme, event, model):
    return [issue(pipeline, scheme, event, f"{model}{s}", "missing")
            for s in ("_test.csv", "_val.csv", "_ipcw_reference.csv.gz")]


class PlanTests(unittest.TestCase):
    def test_missing_full_cohort_is_one_row_without_quarantine(self):
        issues = missing_model("full_cohort", "icd3_post", "K11", "text") + missing_model("full_cohort", "icd3_post", "K11", "base")
        rows, stale = b.plan_reruns(issues)
        self.assertEqual(rows, [("full_cohort", "icd3_post", "K11", "base,text")])
        self.assertEqual(stale, [])

    def test_broken_test_row_quarantines_only_that_models_grid_files(self):
        for problem in ("nan_metrics:eval_failed", "constant_auc_0.5", "partially_tied_auc:3/50",
                        "auc_near_chance:auc=0.504,c=0.683", "nan_auc_only"):
            with self.subTest(problem=problem):
                rows, stale = b.plan_reruns([issue("full_cohort", "icd3_post", "J43", "text_test.csv", problem)])
                self.assertEqual(rows, [("full_cohort", "icd3_post", "J43", "text")])
                self.assertEqual(stale, [("full_cohort", "icd3_post", "J43", f) for f in
                                         ("text_ipcw_reference.csv.gz", "text_test.csv", "text_val.csv")])

    def test_feature_comp_rows_are_per_modality_and_skips_are_dropped(self):
        issues = (
            missing_model("feature_comps", "icd4_post", "C34.1", "prs")
            + [issue("feature_comps", "icd4_post", "C34.1", "held_out/prs_risk_scores.csv", "missing")]
            + [issue("feature_comps", "icd4_post", "C34.1", "somatic_test.csv", "nan_metrics:eval_failed")]
            + [issue("feature_comps", "icd4_post", "C34.1", f, "skipped")
               for f in ("text_test.csv", "text_val.csv", "text_ipcw_reference.csv.gz", "held_out/text_risk_scores.csv")]
        )
        rows, stale = b.plan_reruns(issues)
        self.assertEqual(rows, [("feature_comp", "icd4_post", "C34.1", "prs"),
                                ("feature_comp", "icd4_post", "C34.1", "somatic")])
        self.assertEqual({s[3] for s in stale},
                         {"somatic_test.csv", "somatic_val.csv", "somatic_ipcw_reference.csv.gz"})

    def test_held_out_risk_missing_alone_reruns_without_quarantine(self):
        rows, stale = b.plan_reruns([issue("feature_comps", "icd3_post", "E1", "held_out/somatic_risk_scores.csv", "missing")])
        self.assertEqual(rows, [("feature_comp", "icd3_post", "E1", "somatic")])
        self.assertEqual(stale, [])

    def test_risk_scores_missing_and_nonfinite(self):
        issues = [
            issue("full_cohort_risk_scores", "icd4_post", "R13.1", "base_risk_scores.csv", "nonfinite_scores:42617/42617"),
            issue("full_cohort_risk_scores", "icd3_post", "Z17", "text_risk_scores.csv", "missing"),
            issue("full_cohort_risk_scores", "icd3_post", "Z17", "base_risk_scores.csv", "missing"),
            issue("full_cohort_risk_scores", "icd3_post", "Q99", "text_risk_scores.csv", "skipped"),
        ]
        rows, stale = b.plan_reruns(issues)
        self.assertEqual(rows, [("full_cohort_risk", "icd3_post", "Z17", "base,text"),
                                ("full_cohort_risk", "icd4_post", "R13.1", "base")])
        self.assertEqual(stale, [("full_cohort_risk_scores", "icd4_post", "R13.1", "base_risk_scores.csv")])

    def test_warning_only_rows_need_nothing(self):
        rows, stale = b.plan_reruns([issue("full_cohort", "icd3_post", "A01", "text_test.csv", "skipped")])
        self.assertEqual((rows, stale), ([], []))


class PackTests(unittest.TestCase):
    def test_tasks_respect_the_cap_and_oversize_rows_stand_alone(self):
        rows = [("feature_comp", "icd3_post", f"E{i}", "stage") for i in range(30)]          # 10m each
        rows += [("full_cohort", "icd3_post", f"F{i}", "text") for i in range(5)]           # 75m each
        packed = b.pack(rows, cap_min=100)
        loads = {}
        for task, row in packed:
            loads[task] = loads.get(task, 0) + b.row_cost(row[0], row[3])
        self.assertEqual(sorted(r for _, r in packed), sorted(rows))
        self.assertTrue(all(v <= 100 for v in loads.values()))
        self.assertEqual(len(loads), 7)        # 5 x (75m + 2 x 10m), then the other 20 x 10m in 2 full tasks
        alone = b.pack([("full_cohort", "icd3_post", "X", "text")], cap_min=30)
        self.assertEqual(alone, [(0, ("full_cohort", "icd3_post", "X", "text"))])


class EndToEndTests(unittest.TestCase):
    def test_main_writes_manifest_and_quarantines_existing_broken_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit, results = os.path.join(tmp, "audit"), os.path.join(tmp, "results")
            os.makedirs(audit)
            fc = os.path.join(results, "level_3_ICD_post_results", "full_cohort", "J43")
            os.makedirs(fc)
            for f in ("text_test.csv", "text_val.csv", "text_ipcw_reference.csv.gz", "base_test.csv"):
                Path(fc, f).write_text("x\n")
            with open(os.path.join(audit, "issues.tsv"), "w") as f:
                f.write("pipeline\tscheme\tevent\tfile\tproblem\tskip_report\n")
                f.write("full_cohort\ticd3_post\tJ43\ttext_test.csv\tconstant_auc_0.5\t\n")
                f.write("feature_comps\ticd3_post\tJ43\tprs_test.csv\tmissing\t\n")
            out = os.path.join(tmp, "m.tsv")
            args = ["--audit-dir", audit, "--results", results, "--out", out]
            b.main(args)                                   # dry run moves nothing
            self.assertTrue(Path(fc, "text_test.csv").exists())
            lines = Path(out).read_text().splitlines()
            self.assertEqual(lines[0].split("\t"), list(b.MANIFEST_HEADER))
            self.assertEqual(sorted(line.split("\t")[1] for line in lines[1:]), ["feature_comp", "full_cohort"])
            b.main(args + ["--quarantine"])
            self.assertFalse(Path(fc, "text_test.csv").exists())
            self.assertTrue(Path(fc, "base_test.csv").exists())
            moved = list(Path(results, "cox_rerun_quarantine").rglob("text_*"))
            self.assertEqual(len(moved), 3)
            self.assertTrue(all("level_3_ICD_post_results/full_cohort/J43" in str(p) for p in moved))


if __name__ == "__main__":
    unittest.main()
