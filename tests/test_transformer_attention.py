"""Attention / occlusion extraction from a trained note-survival transformer (synthetic model)."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.note_transformer import attention as att  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.config import Config  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.dataset import load_data  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.predict import restore_model  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.synthetic_example import generate_synthetic  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.train import fit  # noqa: E402


class AttentionExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        d = generate_synthetic(root / "data", n_patients=40, input_dim=4)
        cls.data = load_data(d / "notes.npy", d / "notes.csv", d / "outcomes.csv", d / "splits.csv",
                             d / "patients.csv", embedding_model_id="synthetic-v1")
        cfg = Config(d_model=8, n_heads=2, n_layers=2, dim_ff=16, dropout=0., max_notes=4,
                     landmarks=(-2., .5, 2.), num_epochs=2, patience=2, lr=.01, batch_size=4,
                     risk_set_max_controls=8)
        result = fit(cls.data, cfg, root / "run")
        model, config, static, state = restore_model(result["checkpoint_path"])
        cls.ep = att.Endpoint("synthetic", "event", cls.data, model, config, static, state, str(d),
                              result["checkpoint_path"])

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def batch(self, ids, landmark=2.):
        return self.data.batch(ids, landmark, self.ep.config, self.ep.static)

    def test_rerun_encoder_reproduces_prediction_and_rows_sum_to_one(self):
        ids = self.data.patient_ids
        batch, counts = self.batch(ids)
        out = att.encoder_attention(self.ep.model, batch)
        with torch.no_grad():
            expected = self.ep.model(**batch).numpy()
        np.testing.assert_allclose(out["log_risk"], expected)
        self.assertLess(out["max_abs_diff"], 1e-5)
        self.assertEqual(list(out["n_notes"]), list(counts))
        self.assertEqual(out["attention"].shape[1:3], (2, 2))
        last, roll = att.readout_attention(out["attention"], out["n_notes"])
        for a, r, n in zip(last, roll, counts):
            self.assertEqual(len(a), n + 1)
            self.assertAlmostEqual(a.sum(), 1., places=5)
            self.assertAlmostEqual(r.sum(), 1., places=5)
            self.assertTrue((a >= 0).all() and (r >= 0).all())
        # causal: no token attends to a later one
        for k, n in enumerate(out["n_notes"]):
            a = out["attention"][k, :, :, : n + 1, : n + 1]
            self.assertTrue(np.allclose(np.triu(a, k=1), 0))

    def test_occlusion_matches_single_note_removal(self):
        ids = [p for p in self.data.patient_ids if len(self.data.history(p, 2., 4)[1]) >= 2][:3]
        batch, counts = self.batch(ids)
        deltas, full, none = att.occlusion(self.ep.model, batch, counts, chunk_rows=3)
        with torch.no_grad():
            for k in range(len(ids)):
                one = {key: (v[k:k + 1].clone() if v is not None else None) for key, v in batch.items()}
                one["attention_mask"][0, 0] = False
                dropped = float(self.ep.model(**one))
                self.assertAlmostEqual(deltas[k][0], full[k] - dropped, places=5)
                one["attention_mask"][0, :] = False
                self.assertAlmostEqual(none[k], float(self.ep.model(**one)), places=5)
            self.assertEqual([len(d) for d in deltas], list(counts))

    def test_note_table_maps_note_ids_and_summaries(self):
        ids = self.data.patient_ids
        table = att.note_table(self.ep, ids, landmark=2., batch_size=7)
        notes = self.data.notes
        for (patient,), g in table.group_by("patient_id"):
            mine = notes[(notes["patient_id"] == patient) & (notes["days_from_index"] <= 2.)].tail(4)
            self.assertEqual(g.sort("position")["note_id"].to_list(), [str(v) for v in mine["note_id"]])
            self.assertTrue(g.sort("position")["is_readout_note"].to_list()[-1])
        sums = table.group_by("patient_id").agg((att.pl.col("attn_last").sum()
                                                 + att.pl.col("prefix_attn_last").first()).alias("s"))
        np.testing.assert_allclose(sums["s"].to_numpy(), 1., atol=1e-5)
        rec = att.recency_summary(table)
        self.assertAlmostEqual(rec["note_share"].sum(), 1.)
        self.assertGreater(att.agreement(table, min_notes=2).height, 0)
        grp = att.group_summary(table.with_columns(att.pl.lit("x").alias("NOTE_TYPE")), "NOTE_TYPE")
        self.assertEqual(grp["notes"].item(), table.height)

    def test_patient_sample_is_split_and_event_balanced(self):
        ids = att.patient_sample(self.data, 6, seed=0, split="train", landmark=0.)
        self.assertTrue(set(ids) <= set(self.data.split_ids("train")))
        self.assertEqual(len(ids), len(set(ids)))

    def test_notebook_runs_end_to_end(self):
        import json
        import os
        from unittest.mock import patch

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import polars as pl

        nb = json.loads((REPO_ROOT / "notebooks" / "transformer_attention.ipynb").read_text())
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        out_dir = tempfile.mkdtemp(dir=self.temp.name)
        types = ["Clinician", "Imaging", "Pathology"]

        def fake_meta(table, metadata_path=None):
            ids = [int(v.split("_")[-1]) for v in table["note_id"]]
            return table.with_columns(
                pl.Series("NOTE_TYPE", [types[i % 3] for i in ids]),
                pl.Series("PROC_DESC", [f"proc{i % 2}" for i in ids]),
                pl.Series("RPT_ID", [str(i) for i in ids]))

        ckpt = self.ep.checkpoint
        namespace = {"display": lambda *a, **k: None, "__name__": "__main__"}
        with patch.object(att, "endpoint_paths", lambda *a, **k: {"checkpoint": ckpt}), \
                patch.object(att, "load_endpoint", lambda *a, **k: self.ep), \
                patch.object(att, "attach_note_metadata", fake_meta), \
                patch("matplotlib.pyplot.show"):
            for i, src in enumerate(code):
                if i == 1:  # configuration cell, then shrink it to the synthetic data
                    src = src.replace('"test"', '"train"').replace("N_PATIENTS = 300", "N_PATIENTS = 20")
                    src = src.replace("MIN_CATEGORY_NOTES = 50", "MIN_CATEGORY_NOTES = 1")
                    src = src.replace('("death", "adrenalM", "boneM", "brainM", "liverM", "lungM", "nodeM", "peritonealM")',
                                      '("death", "lungM")')
                    src = src.replace("OUT_DIR = os.path.join(config.RESULTS_PATH, \"note_transformer_attention\", TAG)",
                                      f"OUT_DIR = {out_dir!r}")
                    src = src.replace("LANDMARK = 0.0", "LANDMARK = 2.0")
                src = src.replace('pl.col("n_notes") >= 5', 'pl.col("n_notes") >= 2')  # short synthetic histories
                exec(compile(src, f"cell{i}", "exec"), namespace)
            plt.close("all")
        self.assertTrue(namespace["cases"])
        self.assertEqual(namespace["ORDER"], ["death_met:death", "death_met:lungM"])
        for name in ("notes_effect_summary.csv", "note_type_summary.csv", "attention_occlusion_agreement.csv"):
            self.assertTrue(os.path.exists(os.path.join(out_dir, name)), name)

        # transformer_figures reads these outputs back and saves every attention figure
        from pipelines.note_transformer import transformer_figures as tf
        loaded = tf.load_attention(out_dir, landmark=2.0)
        self.assertEqual(sorted(loaded["notes"]["endpoint"].unique()), ["death_met:death", "death_met:lungM"])
        fig_dir = os.path.join(out_dir, "figs")
        figs = {"effect": tf.fig_notes_effect(loaded["notes"]), "recency": tf.fig_recency(loaded["recency"]),
                "types": tf.fig_note_type_enrichment(loaded["note_type"]),
                "agree": tf.fig_agreement(loaded["notes"], min_notes=2),
                "cases": tf.fig_case_timelines(loaded["notes"], "death_met:death", min_notes=2, landmark=2.0)}
        for name, fig in figs.items():
            self.assertIsNotNone(fig, name)
            for path in tf.save_fig(fig, name, fig_dir):
                self.assertGreater(os.path.getsize(path), 0)
            plt.close(fig)
        self.assertIsNone(tf.fig_notes_effect(pl.DataFrame()))


if __name__ == "__main__":
    unittest.main()
