"""Pooled Cox text model vs the longitudinal note transformer, across the full-cohort sweep.

The pooled model (``cox_text_oof``) is the Cox text model over patient-level vectors: one
time-decay-weighted mean of note embeddings per note type (``time_decay_mean``, decay 0.01, notes with
integer relative day < 0, i.e. before the anchor day; ``generate_embedding_prediction_datasets``). Its
out-of-fold risk scores are fixed at the anchor. The
transformer reads each note in time order and is re-scored at each landmark with the notes
available then.

Everything here reads files the runs already wrote:

* ``<transformer root>/<tag>/test/comparison.csv``, scope ``cox_holdout`` (the headline): the transformer
  is trained on the Cox train+val patients and tested on the Cox 20% test patients, exactly the
  partition behind the Cox ``text_test.csv`` / ``base_test.csv``, and scored with the same metric code
  (Harrell's C, mean AUC(t) at the Cox evaluation times with the Cox train+val censoring reference).
  Landmark 0 only, and no paired interval: the Cox runs saved metrics, not per-patient test scores.
* the same file, scope ``within_cox_folds``: both models on the same test patients and within-Cox-fold
  pairs, using the Cox out-of-fold scores (fitted on different partitions), at every landmark.
* ``<transformer root>/<tag>/test/test_predictions.csv`` and the Cox ``*_risk_scores.csv``: used for a
  paired bootstrap of the C-index difference on that same retained pair set.

At landmark 0 both models see essentially the same notes: the pooled vector uses notes before the
anchor day, the transformer notes with ``days_from_index <= 0`` (the same, plus any note stamped exactly
at the anchor). The difference is the representation: a pooled vector against a sequence. At later landmarks the transformer also uses notes
written since the anchor, while the pooled score stays fixed. Those rows answer whether updating
helps, not which representation is better.
"""

import os

import numpy as np
import polars as pl

from pipelines.note_transformer.prepare_os_inputs import MANIFEST_NAME, default_inputs_dir, transformer_root
from pipelines.note_transformer.run_os_transformer import (
    COX_COMPARATORS,
    _stratified_c_index,
    load_cox_comparators,
    retain_comparable,
)
from schemes import full_cohort_risk_dir

POOLED = "cox_text_oof"
BASE = "cox_base_oof"
TRANSFORMER = "transformer"
MODELS = (TRANSFORMER, POOLED, BASE)

# ICD-10 chapters by 3-character code range (inclusive).
ICD10_CHAPTERS = [
    ("A00", "B99", "I Infectious"), ("C00", "D49", "II Neoplasms"), ("D50", "D89", "III Blood/immune"),
    ("E00", "E89", "IV Endocrine/metabolic"), ("F01", "F99", "V Mental/behavioural"),
    ("G00", "G99", "VI Nervous system"), ("H00", "H59", "VII Eye"), ("H60", "H95", "VIII Ear"),
    ("I00", "I99", "IX Circulatory"), ("J00", "J99", "X Respiratory"), ("K00", "K95", "XI Digestive"),
    ("L00", "L99", "XII Skin"), ("M00", "M99", "XIII Musculoskeletal"), ("N00", "N99", "XIV Genitourinary"),
    ("O00", "O9A", "XV Pregnancy"), ("P00", "P96", "XVI Perinatal"), ("Q00", "Q99", "XVII Congenital"),
    ("R00", "R99", "XVIII Symptoms/signs"), ("S00", "T88", "XIX Injury/poisoning"),
    ("V00", "Y99", "XX External causes"), ("Z00", "Z99", "XXI Health-service contact"),
]


def icd10_chapter(code: str) -> str:
    code = code.upper()
    for lo, hi, name in ICD10_CHAPTERS:
        if lo <= code <= hi:
            return name
    return "Other"


def endpoint_group(scheme: str, event: str) -> str:
    if scheme == "death_met":
        return "death" if event == "death" else "metastasis"
    return "icd3"


def read_endpoints(manifest_path: str) -> list[tuple[str, str]]:
    with open(manifest_path) as handle:
        return [tuple(line.rstrip("\n").split("\t")[:2]) for line in handle if line.strip()]


def run_dir(anchor: str, tag: str, scheme: str, event: str) -> str:
    return os.path.join(transformer_root(anchor, scheme, event), tag)


# --------------------------------------------------------------------------- collection


def endpoint_status(endpoints, anchor: str, tag: str) -> pl.DataFrame:
    """One row per endpoint: how far the sweep got (prepared, searching, tested)."""
    rows = []
    for scheme, event in endpoints:
        root = run_dir(anchor, tag, scheme, event)
        prepared = os.path.exists(os.path.join(
            default_inputs_dir(anchor, "text", None, scheme, event, store=True), MANIFEST_NAME))
        if os.path.exists(os.path.join(root, "test", "comparison.csv")):
            status = "tested"
        elif os.path.isdir(os.path.join(root, "search")):
            status = "search_started"
        elif prepared:
            status = "prepared_only"
        else:
            status = "not_prepared"
        rows.append({"scheme": scheme, "event": event, "group": endpoint_group(scheme, event), "status": status})
    return pl.DataFrame(rows, schema={"scheme": pl.String, "event": pl.String, "group": pl.String, "status": pl.String})


def collect_comparisons(endpoints, anchor: str, tag: str) -> pl.DataFrame:
    """Long table of the ``within_cox_folds`` rows of every tested endpoint."""
    frames = []
    for scheme, event in endpoints:
        path = os.path.join(run_dir(anchor, tag, scheme, event), "test", "comparison.csv")
        if not os.path.exists(path):
            continue
        df = pl.read_csv(path, infer_schema_length=0).filter(pl.col("evaluation_scope") == "within_cox_folds")
        frames.append(df.select(
            pl.lit(scheme).alias("scheme"), pl.lit(event).alias("event"),
            pl.col("landmark").cast(pl.Float64), "model",
            pl.col("c_index").cast(pl.Float64, strict=False),
            pl.col("n_patients").cast(pl.Int64, strict=False),
            pl.col("n_events").cast(pl.Int64, strict=False),
            pl.col("n_comparable_pairs").cast(pl.Int64, strict=False),
            "c_index_reason",
        ))
    if not frames:
        return pl.DataFrame(schema={"scheme": pl.String, "event": pl.String, "landmark": pl.Float64,
                                    "model": pl.String, "c_index": pl.Float64, "n_patients": pl.Int64,
                                    "n_events": pl.Int64, "n_comparable_pairs": pl.Int64,
                                    "c_index_reason": pl.String})
    return pl.concat(frames, how="vertical_relaxed")


HOLDOUT_MODELS = {"transformer": "transformer", "cox_text_test": "pooled", "cox_base_test": "base"}


def collect_holdout(endpoints, anchor: str, tag: str) -> pl.DataFrame:
    """One row per tested endpoint: the aligned Cox hold-out C-index and AUC(t) of each model."""
    rows = []
    for scheme, event in endpoints:
        path = os.path.join(run_dir(anchor, tag, scheme, event), "test", "comparison.csv")
        if not os.path.exists(path):
            continue
        df = pl.read_csv(path, infer_schema_length=0).filter(pl.col("evaluation_scope") == "cox_holdout")
        if df.is_empty():  # comparison written before the cox_holdout scope existed
            continue
        row = {"scheme": scheme, "event": event, "group": endpoint_group(scheme, event),
               "chapter": icd10_chapter(event) if scheme != "death_met" else "death/metastasis"}
        for r in df.iter_rows(named=True):
            name = HOLDOUT_MODELS.get(r["model"])
            if name is None:
                continue
            num = lambda v: float(v) if v not in (None, "") else None  # noqa: E731
            row[f"c_{name}"] = num(r["c_index"])
            row[f"auc_{name}"] = num(r.get("mean_auc_t"))
            if name == "transformer":
                row["n_patients"] = int(r["n_patients"]) if r["n_patients"] else None
                row["n_events"] = int(r["n_events"]) if r["n_events"] else None
                row["transformer_reason"] = r["c_index_reason"]
        rows.append(row)
    if not rows:
        return pl.DataFrame()
    out = pl.DataFrame(rows, infer_schema_length=None)
    for name in HOLDOUT_MODELS.values():
        for metric in ("c", "auc"):
            if f"{metric}_{name}" not in out.columns:
                out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(f"{metric}_{name}"))
    return out.with_columns(
        (pl.col("c_transformer") - pl.col("c_pooled")).alias("delta_c_vs_pooled"),
        (pl.col("auc_transformer") - pl.col("auc_pooled")).alias("delta_auc_vs_pooled"),
        (pl.col("c_transformer") - pl.col("c_base")).alias("delta_c_vs_base"),
    ).sort("scheme", "event")


def wide_table(long: pl.DataFrame) -> pl.DataFrame:
    """Endpoint x landmark rows with one C-index column per model and the paired differences.

    Within an endpoint and landmark all models share one patient and pair set, so ``n_*`` are taken
    from the transformer row.
    """
    if long.is_empty():
        return pl.DataFrame()
    counts = long.filter(pl.col("model") == TRANSFORMER).select(
        "scheme", "event", "landmark", "n_patients", "n_events", "n_comparable_pairs")
    scores = long.filter(pl.col("model").is_in(MODELS)).pivot(
        on="model", index=["scheme", "event", "landmark"], values="c_index")
    for m in MODELS:
        if m not in scores.columns:
            scores = scores.with_columns(pl.lit(None, dtype=pl.Float64).alias(m))
    out = counts.join(scores, on=["scheme", "event", "landmark"], how="left").with_columns(
        (pl.col(TRANSFORMER) - pl.col(POOLED)).alias("delta_vs_pooled"),
        (pl.col(TRANSFORMER) - pl.col(BASE)).alias("delta_vs_base"),
        (pl.col(POOLED) - pl.col(BASE)).alias("pooled_vs_base"),
        pl.struct("scheme", "event").map_elements(
            lambda r: endpoint_group(r["scheme"], r["event"]), return_dtype=pl.String).alias("group"),
        pl.struct("scheme", "event").map_elements(
            lambda r: icd10_chapter(r["event"]) if r["scheme"] != "death_met" else "death/metastasis",
            return_dtype=pl.String).alias("chapter"),
    )
    return out.sort("scheme", "event", "landmark")


# --------------------------------------------------------------------------- paired bootstrap


def comparable_frames(scheme: str, event: str, anchor: str, tag: str, risk_dir: str | None = None):
    """Per-landmark retained frames (the exact patient set behind ``within_cox_folds``)."""
    preds_path = os.path.join(run_dir(anchor, tag, scheme, event), "test", "test_predictions.csv")
    preds = pl.read_csv(preds_path, schema_overrides={
        "patient_id": pl.String, "landmark": pl.Float64, "log_risk_event": pl.Float64,
        "time_from_landmark": pl.Float64, "event": pl.Int64})
    comparators, _ = load_cox_comparators(risk_dir or full_cohort_risk_dir(scheme, event, anchor))
    if POOLED not in comparators:
        return {}, None
    out = {}
    for landmark in sorted(preds["landmark"].unique().to_list()):
        frame = preds.filter(pl.col("landmark") == landmark).select(
            "patient_id", "log_risk_event", "time_from_landmark", "event")
        frame, _, strata_col = retain_comparable(frame, comparators)
        out[float(landmark)] = frame
    return out, strata_col


def _score_columns(frame: pl.DataFrame) -> dict[str, str]:
    cols = {TRANSFORMER: "log_risk_event"}
    for model, (prefix, _) in COX_COMPARATORS.items():
        if f"{prefix}_score" in frame.columns:
            cols[model] = f"{prefix}_score"
    return cols


def paired_bootstrap(frame: pl.DataFrame, strata_col: str | None, n_boot: int = 200, seed: int = 0,
                     alpha: float = 0.05) -> dict:
    """Paired percentile bootstrap of C-index differences on one landmark's retained patients.

    Patients are resampled with replacement within their Cox-fold stratum, so every replicate keeps
    the stratum sizes, and all models are scored on the same replicate. The two-sided p-value is
    ``2 * min(P(delta <= 0), P(delta >= 0))`` over replicates (descriptive; floor ``1 / n_boot``).
    """
    cols = _score_columns(frame)
    point = {m: _stratified_c_index(frame, c, strata_col)["c_index"] for m, c in cols.items()}
    out = {f"c_{m}": point[m] for m in cols}
    out.update({"n_patients": frame.height, "n_events": int(frame["event"].sum()) if frame.height else 0,
                "n_boot": 0})
    if frame.height < 2 or point.get(POOLED) is None or point.get(TRANSFORMER) is None:
        return out
    rng = np.random.default_rng(seed)
    if strata_col is None:
        groups = [np.arange(frame.height)]
    else:
        labels = frame[strata_col].to_numpy()
        groups = [np.flatnonzero(labels == g) for g in np.unique(labels)]
    reps = {m: [] for m in cols}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        sample = frame[idx]
        scores = {m: _stratified_c_index(sample, c, strata_col)["c_index"] for m, c in cols.items()}
        if any(v is None for v in scores.values()):
            continue
        for m, v in scores.items():
            reps[m].append(v)
    arr = {m: np.asarray(v) for m, v in reps.items()}
    n_ok = len(arr[TRANSFORMER])
    out["n_boot"] = n_ok
    if n_ok == 0:
        return out
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    for m in cols:
        out[f"c_{m}_lo"], out[f"c_{m}_hi"] = (float(x) for x in np.percentile(arr[m], [lo, hi]))
    for other, name in ((POOLED, "pooled"), (BASE, "base")):
        if other not in arr:
            continue
        delta = arr[TRANSFORMER] - arr[other]
        out[f"delta_vs_{name}"] = point[TRANSFORMER] - point[other]
        out[f"delta_vs_{name}_lo"], out[f"delta_vs_{name}_hi"] = (float(x) for x in np.percentile(delta, [lo, hi]))
        p = 2 * min((delta <= 0).mean(), (delta >= 0).mean())
        out[f"p_vs_{name}"] = float(max(min(p, 1.0), 1.0 / n_ok))
    return out


def bootstrap_endpoints(endpoints, anchor: str, tag: str, landmarks=None, n_boot: int = 200,
                        seed: int = 0, progress=None) -> pl.DataFrame:
    """Paired bootstrap for each tested endpoint and landmark; endpoints without files are skipped."""
    rows = []
    items = list(endpoints)
    for i, (scheme, event) in enumerate(items):
        if progress:
            progress(i, len(items), f"{scheme}:{event}")
        if not os.path.exists(os.path.join(run_dir(anchor, tag, scheme, event), "test", "test_predictions.csv")):
            continue
        frames, strata_col = comparable_frames(scheme, event, anchor, tag)
        for landmark, frame in frames.items():
            if landmarks is not None and landmark not in landmarks:
                continue
            res = paired_bootstrap(frame, strata_col, n_boot=n_boot, seed=seed)
            rows.append({"scheme": scheme, "event": event, "group": endpoint_group(scheme, event),
                         "landmark": landmark, **res})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


# --------------------------------------------------------------------------- cross-endpoint summary


def summarize_deltas(wide: pl.DataFrame, by: list[str], min_test_events: int = 10,
                     delta_col: str = "delta_vs_pooled", transformer_col: str = TRANSFORMER,
                     pooled_col: str = POOLED) -> pl.DataFrame:
    """Median / IQR of transformer - pooled across endpoints, with the win share and a signed-rank test.

    Endpoints share patients and correlated outcomes, so the p-value is descriptive, not a formal test
    of independent replicates. The column arguments select the within-fold table (default) or the
    hold-out table (``delta_c_vs_pooled``, ``c_transformer``, ``c_pooled``).
    """
    from scipy.stats import wilcoxon

    usable = wide.filter(pl.col(delta_col).is_not_null() & (pl.col("n_events") >= min_test_events))
    rows = []
    for key, g in usable.group_by(by, maintain_order=True):
        d = g[delta_col].to_numpy()
        p = float(wilcoxon(d).pvalue) if len(d) >= 6 and np.any(d != 0) else None
        rows.append({
            **dict(zip(by, key)), "n_endpoints": len(d),
            "median_transformer": float(np.median(g[transformer_col].to_numpy())),
            "median_pooled": float(np.median(g[pooled_col].to_numpy())),
            "median_delta": float(np.median(d)), "q25_delta": float(np.percentile(d, 25)),
            "q75_delta": float(np.percentile(d, 75)), "share_transformer_better": float((d > 0).mean()),
            "wilcoxon_p": p,
        })
    return pl.DataFrame(rows) if rows else pl.DataFrame()
