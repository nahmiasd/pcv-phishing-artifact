#!/usr/bin/env python3
"""Zero-API-cost reproduction of all paper tables, figures data, and inline analyses.

Reads ONLY from relative paths inside this artifact repository:
  - manifests/dataset_manifest.jsonl.gz (45,888 unique deduplicated emails)
  - manifests/static_stealth_manifest.jsonl.gz (Qwen3.8 + Mistral-24B text-free metadata)
  - results/llm_logs/*.jsonl.gz (text-free schema-validated LLM scores & telemetry)
  - results/summaries/baseline_scores.npz (compact text-free non-LLM baseline predictions)
  - results/summaries/{modernbert_summary,reasoning_ablation_summary,telemetry_totals}.json

Writes:
  - results/summaries/reproduced_results.json (consumed directly by scripts/reproduce_figures.py)
"""

from __future__ import annotations

import collections
import gzip
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import orjson
from scipy import stats as sp_stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcv.config import (  # noqa: E402
    LLM_LOGS_DIR,
    MANIFESTS_DIR,
    MODEL_NAMES,
    PCV_KEYS,
    SEED,
    SUMMARIES_DIR,
)
from pcv.metrics import (  # noqa: E402
    clopper_pearson_ci_pct,
    krippendorff_alpha_interval,
    oracle_tpr_at_fpr,
    select_heldout_threshold,
)
from pcv.models import fit_and_score_head, make_catboost  # noqa: E402

KEYS = list(PCV_KEYS)
MODELS = list(MODEL_NAMES)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    return [orjson.loads(line) for line in opener(path, "rb") if line.strip()]


def load_pcv_logs(paths: list[Path]) -> dict[tuple[str, str], dict[str, int]]:
    idx: dict[tuple[str, str], dict[str, int]] = {}
    for p in paths:
        for r in load_jsonl(p):
            if r.get("status") == "ok" and isinstance(r.get("parsed"), dict):
                idx[(r["email_id"], r["model_short"])] = r["parsed"]
    return idx


def load_prob_logs(paths: list[Path]) -> dict[tuple[str, str], float]:
    idx: dict[tuple[str, str], float] = {}
    for p in paths:
        for r in load_jsonl(p):
            if r.get("status") == "ok" and r.get("parsed") is not None:
                v = r["parsed"]
                if isinstance(v, dict):
                    v = v.get("phishing_probability", v.get("probability"))
                if v is not None:
                    idx[(r["email_id"], r["model_short"])] = float(v)
    return idx


def mat_pcv(rows: list[dict], idx: dict[tuple[str, str], dict[str, int]], models: list[str] = MODELS) -> np.ndarray:
    X = np.full((len(rows), len(models) * len(KEYS)), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        eid = r["email_id"]
        for mi, m in enumerate(models):
            p = idx.get((eid, m))
            if p is None:
                continue
            base = mi * len(KEYS)
            for ki, k in enumerate(KEYS):
                X[i, base + ki] = float(p[k])
    return X


def mat_prob(rows: list[dict], idx: dict[tuple[str, str], float], models: list[str] = MODELS) -> np.ndarray:
    X = np.full((len(rows), len(models)), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        eid = r["email_id"]
        for mi, m in enumerate(models):
            v = idx.get((eid, m))
            if v is not None:
                X[i, mi] = float(v)
    return X


def run_cv5(X: np.ndarray, y: np.ndarray, groups: np.ndarray, head: str = "catboost") -> dict[str, float]:
    oof = np.zeros(len(y), dtype=np.float64)
    for fi, (ti, vi) in enumerate(StratifiedGroupKFold(5).split(X, y, groups)):
        oof[vi] = fit_and_score_head(head, X[ti], y[ti], {"v": X[vi]}, seed=SEED + fi)["v"]
    auc = float(roc_auc_score(y, oof))
    r1 = float(oracle_tpr_at_fpr(oof[y == 1], oof[y == 0], 0.01)[0]) * 100.0
    return {"auroc": round(auc, 4), "r10": round(r1, 1)}


def eval_drift(scores_org: np.ndarray, hist_idx: np.ndarray, mod_idx: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for n_cal in (100, 250, 500, len(hist_idx)):
        rng = np.random.default_rng(SEED)
        if n_cal == len(hist_idx):
            thr = select_heldout_threshold(scores_org[hist_idx], 0.01)
            f = float(np.mean(scores_org[mod_idx] >= thr)) * 100.0
            out[f"n{n_cal}"] = {"mean_fpr_pct": round(f, 2), "sd_pct": 0.0, "p5": round(f, 2), "p95": round(f, 2)}
        else:
            fprs = []
            for _ in range(250):
                ci = rng.choice(hist_idx, size=n_cal, replace=False)
                thr = select_heldout_threshold(scores_org[ci], 0.01)
                fprs.append(float(np.mean(scores_org[mod_idx] >= thr)) * 100.0)
            out[f"n{n_cal}"] = {
                "mean_fpr_pct": round(float(np.mean(fprs)), 2),
                "sd_pct": round(float(np.std(fprs)), 2),
                "p5": round(float(np.percentile(fprs, 5)), 2),
                "p95": round(float(np.percentile(fprs, 95)), 2),
            }
    return out


def main() -> None:
    t0 = time.time()
    print("Loading manifests, curated text-free LLM logs, and baseline score archive...", flush=True)

    manifest = load_jsonl(MANIFESTS_DIR / "dataset_manifest.jsonl.gz")
    stealth_mf = load_jsonl(MANIFESTS_DIR / "static_stealth_manifest.jsonl.gz")

    by_split: dict[str, list[dict]] = collections.defaultdict(list)
    by_corpus: dict[str, list[dict]] = collections.defaultdict(list)
    for r in manifest:
        by_split[r["split"]].append(r)
        by_corpus[r["corpus"]].append(r)

    pcv_idx = load_pcv_logs([LLM_LOGS_DIR / "pcv_core.jsonl.gz", LLM_LOGS_DIR / "pcv_static_stealth.jsonl.gz"])
    dz_idx = load_prob_logs([LLM_LOGS_DIR / "direct_zeroshot_core.jsonl.gz", LLM_LOGS_DIR / "direct_zeroshot_static_stealth.jsonl.gz"])
    rub_idx = load_prob_logs([LLM_LOGS_DIR / "direct_rubric_1d.jsonl.gz"])
    cs_idx = load_prob_logs([LLM_LOGS_DIR / "chatspam_cot.jsonl.gz"])

    base_npz = dict(np.load(SUMMARIES_DIR / "baseline_scores.npz", allow_pickle=False))
    mb_sum = json.loads((SUMMARIES_DIR / "modernbert_summary.json").read_text(encoding="utf-8"))
    reas_sum = json.loads((SUMMARIES_DIR / "reasoning_ablation_summary.json").read_text(encoding="utf-8"))
    tel_sum = json.loads((SUMMARIES_DIR / "telemetry_totals.json").read_text(encoding="utf-8"))

    # Core splits
    bulk_tr = by_split["arm2_pos_train"] + by_split["v1_neg_train"] + by_split["apache_neg_train"]
    y_bulk = np.array([r["label"] for r in bulk_tr], dtype=int)
    vb_tr = by_split["arm2_pos_val"] + by_split["v1_neg_val"] + by_split["apache_neg_val"] + by_split["promo_dev"]
    y_vb = np.array([r["label"] for r in vb_tr], dtype=int)

    cal_rows = by_split["threshold_cal"]
    arch_te = by_split["test_ham_clean"] + by_split["test_hard_ham"]
    mb_te = by_split["test_ham_promo"]
    org_rows = by_split["real_org"]
    sp_rows = by_split["spaphish"]
    y_sp = np.array([r["label"] for r in sp_rows], dtype=int)
    pr_rows = by_split["bench_spear5k_paired"]
    y_pr = np.array([r["label"] for r in pr_rows], dtype=int)
    pr_pos = [r for r in pr_rows if r["label"] == 1]
    pr_neg = [r for r in pr_rows if r["label"] == 0]
    so_rows = by_split["synthorg10"]
    ep_rows = by_split["bench_ephishllm"]
    mx_rows = by_split["bench_spearphishmx"]
    y_mx = np.array([r["label"] for r in mx_rows], dtype=int)
    recon_rows = by_split["test_recon_kg"]
    jer_rows = by_split["test_jericho"]

    hist_idx = np.array([i for i, r in enumerate(org_rows) if r["era"] == "hist_14_19"], dtype=int)
    mod_idx = np.array([i for i, r in enumerate(org_rows) if r["era"] == "modern_23_26"], dtype=int)
    wf_idx = np.array([i for i, r in enumerate(org_rows) if r["is_strict_wf"]], dtype=int)
    en_idx = np.array([i for i, r in enumerate(org_rows) if r["is_en"]], dtype=int)
    he_idx = np.array([i for i, r in enumerate(org_rows) if not r["is_en"]], dtype=int)
    lf_thr_idx = np.array([i for i, r in enumerate(org_rows) if r["is_lf_refwd"]], dtype=int)

    # =========================================================================
    # TABLE 2: Corpus Summary (45,888 unique deduplicated emails)
    # =========================================================================
    table2 = {
        "total_unique_emails": len(manifest),
        "corpora": {
            c: {
                "count": len(rows),
                "phish": sum(r["label"] == 1 for r in rows),
                "ham": sum(r["label"] == 0 for r in rows),
            }
            for c, rows in by_corpus.items()
        },
        "real_org_breakdown": {
            "n": len(org_rows),
            "hist_14_19": int(len(hist_idx)),
            "modern_23_26": int(len(mod_idx)),
            "strict_wf": int(len(wf_idx)),
            "en": int(len(en_idx)),
            "he_bilingual": int(len(he_idx)),
            "threads": int(sum(r["is_thread"] for r in org_rows)),
            "lf_refwd": int(len(lf_thr_idx)),
        },
    }
    print(f"\n=== TABLE 2: {table2['total_unique_emails']:,} Unique Deduplicated Emails ===")
    for cname, st in table2["corpora"].items():
        print(f"  {cname:18s}: {st['count']:6,d} ({st['phish']:,d} phish / {st['ham']:,d} ham)")

    # =========================================================================
    # TABLE 3 & FIGURE 2(a): Matched OOD Generalization + 10-Year Drift
    # =========================================================================
    eval_sets = [
        ("cal", cal_rows),
        ("arch", arch_te),
        ("mb", mb_te),
        ("org", org_rows),
        ("sp", sp_rows),
        ("pr_neg", pr_neg),
        ("pr_pos", pr_pos),
        ("ind", recon_rows),
        ("jer", jer_rows),
    ]

    def summarize_t3(sc: dict[str, np.ndarray]) -> dict[str, Any]:
        thr = select_heldout_threshold(sc["cal"], 0.005)
        thr_org1 = select_heldout_threshold(sc["org"], 0.01)
        return {
            "arch_fpr": round(float(np.mean(sc["arch"] >= thr)) * 100.0, 2),
            "mb_fpr": round(float(np.mean(sc["mb"] >= thr)) * 100.0, 2),
            "org_fpr": round(float(np.mean(sc["org"] >= thr)) * 100.0, 2),
            "org_wf_fpr": round(float(np.mean(sc["org"][wf_idx] >= thr)) * 100.0, 2),
            "org_en_fpr": round(float(np.mean(sc["org"][en_idx] >= thr)) * 100.0, 2),
            "org_he_fpr": round(float(np.mean(sc["org"][he_idx] >= thr)) * 100.0, 2),
            "org_lf_refwd_fpr": round(float(np.mean(sc["org"][lf_thr_idx] >= thr)) * 100.0, 2),
            "sp_fpr": round(float(np.mean(sc["sp"][y_sp == 0] >= thr)) * 100.0, 2),
            "pr_fpr": round(float(np.mean(sc["pr_neg"] >= thr)) * 100.0, 2),
            "recon_kg_r05": round(float(np.mean(sc["ind"] >= thr)) * 100.0, 1),
            "jericho_r05": round(float(np.mean(sc["jer"] >= thr)) * 100.0, 1),
            "paired_r05": round(float(np.mean(sc["pr_pos"] >= thr)) * 100.0, 1),
            "sp_auc": round(float(roc_auc_score(y_sp, sc["sp"])), 3),
            "at_1pct_real_org": {
                "recon_kg_r1": round(float(np.mean(sc["ind"] >= thr_org1)) * 100.0, 1),
                "jericho_r1": round(float(np.mean(sc["jer"] >= thr_org1)) * 100.0, 1),
                "paired_r1": round(float(np.mean(sc["pr_pos"] >= thr_org1)) * 100.0, 1),
            },
        }

    ev_p = {k: mat_pcv(rs, pcv_idx) for k, rs in eval_sets}
    ev_d = {k: mat_prob(rs, dz_idx) for k, rs in eval_sets}

    table3: dict[str, Any] = {}
    drift: dict[str, Any] = {}

    sc_dz0 = {k: np.nanmean(v, axis=1) for k, v in ev_d.items()}
    table3["dz_0shot"] = summarize_t3(sc_dz0)
    drift["dz_0shot"] = eval_drift(sc_dz0["org"], hist_idx, mod_idx)

    sc_pcv_bk = fit_and_score_head("catboost", mat_pcv(bulk_tr, pcv_idx), y_bulk, ev_p, seed=SEED)
    table3["pcv_gbdt_bulk"] = summarize_t3(sc_pcv_bk)
    drift["pcv_gbdt_bulk"] = eval_drift(sc_pcv_bk["org"], hist_idx, mod_idx)

    sc_pcv_bd = fit_and_score_head("catboost", mat_pcv(vb_tr, pcv_idx), y_vb, ev_p, seed=SEED)
    table3["pcv_gbdt_bd"] = summarize_t3(sc_pcv_bd)
    drift["pcv_gbdt_bd"] = eval_drift(sc_pcv_bd["org"], hist_idx, mod_idx)

    sc_dz_bd = fit_and_score_head("catboost", mat_prob(vb_tr, dz_idx), y_vb, ev_d, seed=SEED)
    table3["dz_gbdt_bd"] = summarize_t3(sc_dz_bd)
    drift["dz_gbdt_bd"] = eval_drift(sc_dz_bd["org"], hist_idx, mod_idx)

    for bkey in ("te3_bulk", "te3_bd", "bge_bulk", "bge_bd", "tfidf_bulk", "tfidf_bd", "format_only_bulk"):
        sc_b = {k: base_npz[f"t3__{bkey}__{k}"].astype(np.float64) for k, _ in eval_sets}
        table3[bkey] = summarize_t3(sc_b)
        if bkey != "format_only_bulk":
            drift[bkey] = eval_drift(sc_b["org"], hist_idx, mod_idx)

    table3["modernbert_bulk"] = mb_sum["table3_bulk_only"]
    table3["modernbert_bd"] = mb_sum["table3_bulk_dev"]

    print("\n=== TABLE 3: Matched OOD Generalization (Frozen 0.5% Archival Cut) ===")
    for k in (
        "dz_0shot", "pcv_gbdt_bulk", "modernbert_bulk", "te3_bulk", "bge_bulk", "tfidf_bulk",
        "dz_gbdt_bd", "pcv_gbdt_bd", "modernbert_bd", "te3_bd", "bge_bd", "tfidf_bd", "format_only_bulk",
    ):
        v = table3[k]
        org_s = f"{v['org_fpr']:5.2f}%" if "org_fpr" in v else "   ---"
        print(
            f"  {k:18s} | Arch={v['arch_fpr']:4.2f}% MB={v['mb_fpr']:5.2f}% Org={org_s} "
            f"Spa={v['sp_fpr']:5.2f}% Pr={v['pr_fpr']:5.2f}% | Recon={v['recon_kg_r05']:5.1f}% "
            f"Jer={v['jericho_r05']:5.1f}% PrR={v['paired_r05']:4.1f}% SpaAUC={v['sp_auc']:.3f}"
        )

    print("\n=== FIGURE 2(a): Pure-Bulk 10-Year Longitudinal Drift (2014-2019 -> 2023-2026) ===")
    for k in ("pcv_gbdt_bulk", "dz_0shot", "bge_bulk", "te3_bulk", "tfidf_bulk", "pcv_gbdt_bd", "te3_bd", "bge_bd"):
        d = drift[k]
        print(f"  {k:16s} | n100={d['n100']['mean_fpr_pct']:5.2f}% n250={d['n250']['mean_fpr_pct']:5.2f}% n500={d['n500']['mean_fpr_pct']:5.2f}% n1170={d['n1170']['mean_fpr_pct']:5.2f}%")

    # =========================================================================
    # TABLE 4A: 5-Fold Grouped CV (Paired n=3,882 & SpearPhishMX n=3,004)
    # =========================================================================
    print("\n=== TABLE 4A: 5-Fold Grouped Cross-Validation ===")
    g_pr = np.array([r["group_id"] for r in pr_rows])
    g_mx = np.array([r["group_id"] for r in mx_rows])
    Xp_pr, Xp_mx = mat_pcv(pr_rows, pcv_idx), mat_pcv(mx_rows, pcv_idx)
    Xd_pr, Xd_mx = mat_prob(pr_rows, dz_idx), mat_prob(mx_rows, dz_idx)
    Xr_pr, Xr_mx = mat_prob(pr_rows, rub_idx), mat_prob(mx_rows, rub_idx)

    cs_pr_rows = [r for r in pr_rows if all((r["email_id"], m) in cs_idx for m in MODELS)]
    cs_mx_rows = [r for r in mx_rows if all((r["email_id"], m) in cs_idx for m in MODELS)]

    table4a = {
        "direct_zeroshot_gbdt": {
            "paired": run_cv5(Xd_pr, y_pr, g_pr, "catboost"),
            "mx": run_cv5(Xd_mx, y_mx, g_mx, "catboost"),
        },
        "direct_rubric_1d_gbdt": {
            "paired": run_cv5(Xr_pr, y_pr, g_pr, "catboost"),
            "mx": run_cv5(Xr_mx, y_mx, g_mx, "catboost"),
        },
        "chatspam_cot_gbdt": {
            "paired_n": len(cs_pr_rows),
            "mx_n": len(cs_mx_rows),
            "paired": run_cv5(
                mat_prob(cs_pr_rows, cs_idx),
                np.array([r["label"] for r in cs_pr_rows], dtype=int),
                np.array([r["group_id"] for r in cs_pr_rows]),
                "catboost",
            ),
            "mx": run_cv5(
                mat_prob(cs_mx_rows, cs_idx),
                np.array([r["label"] for r in cs_mx_rows], dtype=int),
                np.array([r["group_id"] for r in cs_mx_rows]),
                "catboost",
            ),
        },
        "pcv_logreg": {
            "paired": run_cv5(Xp_pr, y_pr, g_pr, "lr"),
            "mx": run_cv5(Xp_mx, y_mx, g_mx, "lr"),
        },
        "pcv_gbdt": {
            "paired": run_cv5(Xp_pr, y_pr, g_pr, "catboost"),
            "mx": run_cv5(Xp_mx, y_mx, g_mx, "catboost"),
        },
        "pcv_no_q1_gbdt": {
            "paired": run_cv5(np.delete(Xp_pr, [0, 9, 18], axis=1), y_pr, g_pr, "catboost"),
        },
        "modernbert_ft": {
            "paired": mb_sum["table4a_cv5"]["paired"],
            "mx": mb_sum["table4a_cv5"]["spearphishmx"],
        },
    }
    for k, v in table4a.items():
        p_s = f"{v['paired']['auroc']:.3f} / {v['paired']['r10']:5.1f}%"
        m_s = f"{v['mx']['auroc']:.3f} / {v['mx']['r10']:5.1f}%" if "mx" in v else "    ---"
        print(f"  {k:24s} | Paired={p_s} | MX={m_s}")

    # =========================================================================
    # TABLE 4B & FIGURE 2(b): Cross-Generator Transfer & Local Calibration
    # =========================================================================
    print("\n=== TABLE 4B: Cross-Generator Transfer (n_cal=250 Target Benign) ===")
    table4b: dict[str, Any] = {}
    xgen_pairs = [
        ("paired_to_10org", pr_rows, so_rows),
        ("10org_to_paired", so_rows, pr_rows),
        ("10org_to_ephish", so_rows, ep_rows),
        ("ephish_to_10org", ep_rows, so_rows),
    ]
    for pname, src, dst in xgen_pairs:
        ys = np.array([r["label"] for r in src], dtype=int)
        yd = np.array([r["label"] for r in dst], dtype=int)
        neg_i = np.where(yd == 0)[0]
        pos_i = np.where(yd == 1)[0]

        models_p: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for mname, head, Xs, Xd in [
            ("pcv_logreg", "lr", mat_pcv(src, pcv_idx), mat_pcv(dst, pcv_idx)),
            ("pcv_gbdt", "catboost", mat_pcv(src, pcv_idx), mat_pcv(dst, pcv_idx)),
            ("dz_logreg", "lr", mat_prob(src, dz_idx), mat_prob(dst, dz_idx)),
        ]:
            sc_p = fit_and_score_head(head, Xs, ys, {"sn": Xs[ys == 0], "d": Xd}, seed=SEED)
            models_p[mname] = (sc_p["sn"], sc_p["d"])

        for short, out_name in [("te3", "te3_logreg"), ("bge", "bge_logreg"), ("tfidf", "tfidf_logreg")]:
            models_p[out_name] = (
                base_npz[f"xgen__{pname}__{short}__sn"].astype(np.float64),
                base_npz[f"xgen__{pname}__{short}__d"].astype(np.float64),
            )
        models_p["modernbert"] = (np.array([]), base_npz[f"xgen__{pname}__modernbert__d"].astype(np.float64))

        dir_res: dict[str, Any] = {}
        for mname, (sn, sc_d) in models_p.items():
            auc = float(roc_auc_score(yd, sc_d))
            src_fpr = (
                round(float(np.mean(sc_d[neg_i] >= select_heldout_threshold(sn, 0.01))) * 100.0, 1)
                if len(sn)
                else mb_sum["table4b_transfer_src_fpr"][pname]
            )
            curves = {}
            for n_cal in (50, 100, 250, 500):
                rng = np.random.default_rng(SEED)
                tprs, fprs = [], []
                for _ in range(250):
                    perm = rng.permutation(neg_i)
                    ci, ti = perm[:n_cal], perm[n_cal:]
                    thr = select_heldout_threshold(sc_d[ci], 0.01)
                    tprs.append(float(np.mean(sc_d[pos_i] >= thr)) * 100.0)
                    fprs.append(float(np.mean(sc_d[ti] >= thr)) * 100.0)
                curves[f"n{n_cal}"] = {
                    "tpr_mean": round(float(np.mean(tprs)), 1),
                    "tpr_p5": round(float(np.percentile(tprs, 5)), 1),
                    "tpr_p95": round(float(np.percentile(tprs, 95)), 1),
                    "fpr_mean": round(float(np.mean(fprs)), 2),
                    "fpr_p5": round(float(np.percentile(fprs, 5)), 2),
                    "fpr_p95": round(float(np.percentile(fprs, 95)), 2),
                }
            dir_res[mname] = {"auroc": round(auc, 3), "src_fpr": src_fpr, "calib": curves}
        table4b[pname] = dir_res
        print(
            f"  {pname:16s} | PCV(LR)={dir_res['pcv_logreg']['auroc']:.3f} ({dir_res['pcv_logreg']['src_fpr']}% -> {dir_res['pcv_logreg']['calib']['n250']['tpr_mean']}%) "
            f"| DZ(LR)={dir_res['dz_logreg']['auroc']:.3f} ({dir_res['dz_logreg']['calib']['n250']['tpr_mean']}%) "
            f"| MB={dir_res['modernbert']['auroc']:.3f} ({dir_res['modernbert']['calib']['n250']['tpr_mean']}%)"
        )

    # =========================================================================
    # TABLE 5A: Pillar & Leave-One-Question-Out Ablations (n=10,281)
    # =========================================================================
    print("\n=== TABLE 5A: Pillar & Question Ablations (n=10,281 Balanced 5-Fold CV) ===")
    clean_bal = sp_rows + pr_rows + ep_rows + mx_rows
    X_ab_p = mat_pcv(clean_bal, pcv_idx)
    X_ab_d = mat_prob(clean_bal, dz_idx)
    y_ab = np.array([r["label"] for r in clean_bal], dtype=int)
    g_ab = np.array([r["group_id"] for r in clean_bal])

    def _cols(qidxs: list[int]) -> np.ndarray:
        return X_ab_p[:, [mi * 9 + qi for mi in range(3) for qi in qidxs]]

    ab_cfgs: list[tuple[str, np.ndarray]] = [
        ("full_9cue", _cols(list(range(9)))),
        ("only_pillar1_persuasion", _cols([0, 1, 2])),
        ("only_pillar2_surface", _cols([3, 4, 5])),
        ("only_pillar3_premise", _cols([6, 7, 8])),
        ("drop_pillar1_persuasion", _cols([3, 4, 5, 6, 7, 8])),
        ("drop_pillar2_surface", _cols([0, 1, 2, 6, 7, 8])),
        ("drop_pillar3_premise", _cols([0, 1, 2, 3, 4, 5])),
        ("direct_zeroshot_3d", X_ab_d),
    ]
    for qi, k in enumerate(KEYS):
        ab_cfgs.append((f"drop_{k}", _cols([i for i in range(9) if i != qi])))

    table5a: dict[str, Any] = {"n": len(clean_bal), "rows": {}}
    for cname, Xc in ab_cfgs:
        table5a["rows"][cname] = run_cv5(Xc, y_ab, g_ab, "catboost")
        r = table5a["rows"][cname]
        print(f"  {cname:26s} | AUROC={r['auroc']:.4f} | R@1%={r['r10']:5.1f}%")

    # =========================================================================
    # GROUP-DISJOINT LOCAL SUPERVISED SPLIT (Used for Table 5B, Table 6, Fig 3a/b)
    # =========================================================================
    grps = sorted({r["group_id"] for r in pr_rows})
    rnd_g = random.Random(SEED + 10)
    rnd_g.shuffle(grps)
    tr_grps = set(grps[: len(grps) // 2])
    te_grps = set(grps[len(grps) // 2 :])
    pr_tr_neg = [r for r in pr_rows if r["label"] == 0 and r["group_id"] in tr_grps]
    pr_tr_pos = [r for r in pr_rows if r["label"] == 1 and r["group_id"] in tr_grps]
    pr_te_neg = [r for r in pr_rows if r["label"] == 0 and r["group_id"] in te_grps]
    pr_te_pos = [r for r in pr_rows if r["label"] == 1 and r["group_id"] in te_grps]

    qwen_stealth = [r for r in stealth_mf if r["rewriter"] == "qwen3.8-flash"]
    mistral_stealth = [r for r in stealth_mf if r["rewriter"] == "mistral-small-3.2-24b"]

    adv_tr: dict[str, list[dict]] = collections.defaultdict(list)
    adv_te: dict[str, list[dict]] = collections.defaultdict(list)
    cue_shift_arrs: dict[str, list[np.ndarray]] = collections.defaultdict(list)
    for r in qwen_stealth:
        src_id = r["src_email_id"]
        is_tr = r["eval_split"] == "train"
        (adv_tr if is_tr else adv_te)[r["attack"]].append(r)
        v_atk = [pcv_idx.get((r["email_id"], m)) for m in MODELS]
        v_src = [pcv_idx.get((src_id, m)) for m in MODELS]
        if all(v_atk) and all(v_src):
            da = np.mean([[d[k] for k in KEYS] for d in v_atk], axis=0) - np.mean([[d[k] for k in KEYS] for d in v_src], axis=0)
            cue_shift_arrs[r["attack"]].append(da)
    mean_shifts = {
        atk: {KEYS[j]: round(float(np.mean(np.stack(arr)[:, j])), 2) for j in range(9)}
        for atk, arr in cue_shift_arrs.items()
        if arr
    }

    tr_adv_rows = [
        r
        for atk in ("A0_paraphrase", "A1_persuasion_mask", "A2_link_to_reply", "A3_prompt_inject", "A4_stealth_combined")
        for r in adv_tr[atk]
    ]
    y_ea_tr = np.concatenate([y_vb, np.zeros(len(pr_tr_neg), dtype=int), np.ones(len(pr_tr_pos) + len(tr_adv_rows), dtype=int)])

    # =========================================================================
    # TABLE 5B: Model Ensemble Size Ablation (M=1..3)
    # =========================================================================
    print("\n=== TABLE 5B: Extractor Ensemble Size (M=1..3) ===")
    g_sp = np.array([r["group_id"] for r in sp_rows])
    table5b: dict[str, Any] = {}
    per_m_cost = {m: tel_sum["per_model"][m]["cost_per_1k"] for m in MODELS}
    for cfg_name, mlist in [
        ("M1_hy4", ["hy4"]),
        ("M1_deepseek", ["deepseek"]),
        ("M1_glm", ["glm"]),
        ("M2_hy4_ds", ["hy4", "deepseek"]),
        ("M3_all3", ["hy4", "deepseek", "glm"]),
    ]:
        Xtr_m = np.vstack([mat_pcv(grp, pcv_idx, mlist) for grp in (vb_tr, pr_tr_neg, pr_tr_pos, tr_adv_rows)])
        ev_m = {"neg": mat_pcv(pr_te_neg, pcv_idx, mlist), "a4": mat_pcv(adv_te["A4_stealth_combined"], pcv_idx, mlist)}
        sc_m = fit_and_score_head("catboost", Xtr_m, y_ea_tr, ev_m, seed=SEED)
        thr_m = select_heldout_threshold(sc_m["neg"], 0.01)
        st_r = round(float(np.mean(sc_m["a4"] >= thr_m)) * 100.0, 1)
        entry = {
            "models": mlist,
            "cost_per_1k": round(sum(per_m_cost[m] for m in mlist), 3),
            "paired": run_cv5(mat_pcv(pr_rows, pcv_idx, mlist), y_pr, g_pr, "catboost"),
            "mx": run_cv5(mat_pcv(mx_rows, pcv_idx, mlist), y_mx, g_mx, "catboost"),
            "spaphish": run_cv5(mat_pcv(sp_rows, pcv_idx, mlist), y_sp, g_sp, "catboost"),
            "stealth_r1": st_r,
        }
        table5b[cfg_name] = entry
        print(
            f"  {cfg_name:12s} (${entry['cost_per_1k']:.3f}/1k) | Paired={entry['paired']['auroc']:.3f}/{entry['paired']['r10']}% "
            f"| MX={entry['mx']['auroc']:.3f}/{entry['mx']['r10']}% | Spa={entry['spaphish']['auroc']:.3f}/{entry['spaphish']['r10']}% "
            f"| Stealth={entry['stealth_r1']}%"
        )

    # =========================================================================
    # TABLE 6 & FIGURE 3(a): Locally Supervised Static Stealth & Workflow FP Breakdown
    # =========================================================================
    print("\n=== TABLE 6: Static Stealth Evasion (Matched ~0.91% Realized Benign FPR) ===")
    X_ea_p = np.vstack([mat_pcv(grp, pcv_idx) for grp in (vb_tr, pr_tr_neg, pr_tr_pos, tr_adv_rows)])
    X_ea_d = np.vstack([mat_prob(grp, dz_idx) for grp in (vb_tr, pr_tr_neg, pr_tr_pos, tr_adv_rows)])
    ev_st_rows = {
        "neg": pr_te_neg,
        "clean": pr_te_pos,
        "A1": adv_te["A1_persuasion_mask"],
        "A2": adv_te["A2_link_to_reply"],
        "A4_qwen": adv_te["A4_stealth_combined"],
        "A4_mistral": mistral_stealth,
    }
    ev_st_p = {k: mat_pcv(v, pcv_idx) for k, v in ev_st_rows.items()}
    ev_st_d = {k: mat_prob(v, dz_idx) for k, v in ev_st_rows.items()}

    table6: dict[str, Any] = {}
    sc_pcv_cal_neg = None
    sc_dz_cal_neg = None
    for mname, head, Xtr_m, ev_m in [
        ("pcv_gbdt", "catboost", X_ea_p, ev_st_p),
        ("pcv_logreg", "lr", X_ea_p, ev_st_p),
        ("dz_gbdt", "catboost", X_ea_d, ev_st_d),
        ("dz_logreg", "lr", X_ea_d, ev_st_d),
    ]:
        sc = fit_and_score_head(head, Xtr_m, y_ea_tr, ev_m, seed=SEED)
        thr = select_heldout_threshold(sc["neg"], 0.01)
        if mname == "pcv_gbdt":
            sc_pcv_cal_neg = (sc["neg"], thr)
        if mname == "dz_gbdt":
            sc_dz_cal_neg = (sc["neg"], thr)
        k_q, n_q = int(np.sum(sc["A4_qwen"] >= thr)), len(sc["A4_qwen"])
        k_m, n_m = int(np.sum(sc["A4_mistral"] >= thr)), len(sc["A4_mistral"])
        table6[mname] = {
            "realized_fpr": round(float(np.mean(sc["neg"] >= thr)) * 100.0, 2),
            "clean": round(float(np.mean(sc["clean"] >= thr)) * 100.0, 1),
            "A1": round(float(np.mean(sc["A1"] >= thr)) * 100.0, 1),
            "A2": round(float(np.mean(sc["A2"] >= thr)) * 100.0, 1),
            "A4_qwen": round(100.0 * k_q / n_q, 1),
            "A4_qwen_ci95": clopper_pearson_ci_pct(k_q, n_q),
            "A4_mistral": round(100.0 * k_m / n_m, 1),
            "A4_mistral_ci95": clopper_pearson_ci_pct(k_m, n_m),
        }

    for short, label in [("te3", "te3_small"), ("bge", "bge_m3")]:
        sc = {k: base_npz[f"stealth__{short}__{k}"].astype(np.float64) for k in ("neg", "clean", "A1", "A2", "A4_qwen", "A4_mistral")}
        thr = select_heldout_threshold(sc["neg"], 0.01)
        k_q, n_q = int(np.sum(sc["A4_qwen"] >= thr)), len(sc["A4_qwen"])
        k_m, n_m = int(np.sum(sc["A4_mistral"] >= thr)), len(sc["A4_mistral"])
        table6[label] = {
            "realized_fpr": round(float(np.mean(sc["neg"] >= thr)) * 100.0, 2),
            "clean": round(float(np.mean(sc["clean"] >= thr)) * 100.0, 1),
            "A1": round(float(np.mean(sc["A1"] >= thr)) * 100.0, 1),
            "A2": round(float(np.mean(sc["A2"] >= thr)) * 100.0, 1),
            "A4_qwen": round(100.0 * k_q / n_q, 1),
            "A4_qwen_ci95": clopper_pearson_ci_pct(k_q, n_q),
            "A4_mistral": round(100.0 * k_m / n_m, 1),
            "A4_mistral_ci95": clopper_pearson_ci_pct(k_m, n_m),
        }
    table6["modernbert"] = mb_sum["table6_static_stealth"]

    for mname, r in table6.items():
        ms = f"{r['A4_mistral']:5.1f}%" if "A4_mistral" in r else "   ---"
        print(
            f"  {mname:14s} (@{r['realized_fpr']:.2f}% FPR) | Clean={r['clean']:5.1f}% "
            f"Calm={r['A1']:5.1f}% NoLink={r['A2']:5.1f}% Stealth={r['A4_qwen']:5.1f}% Mistral={ms}"
        )

    # Workflow FP breakdown for Fig 3(a)
    thr_dz0_05 = select_heldout_threshold(sc_dz0["cal"], 0.005)
    dz_te_neg_0 = np.nanmean(ev_st_d["neg"], axis=1)
    wf_bk: dict[str, dict[str, list[int]]] = {k: collections.defaultdict(list) for k in ("dz_0shot", "dz_cal", "pcv_cal")}
    for i, rr in enumerate(pr_te_neg):
        scn = rr.get("scenario") or (rr["email_id"].split("__")[1] if "__" in rr["email_id"] else "other")
        wf_bk["dz_0shot"][scn].append(int(dz_te_neg_0[i] >= thr_dz0_05))
        wf_bk["dz_cal"][scn].append(int(sc_dz_cal_neg[0][i] >= sc_dz_cal_neg[1]))
        wf_bk["pcv_cal"][scn].append(int(sc_pcv_cal_neg[0][i] >= sc_pcv_cal_neg[1]))
    workflow_fp_breakdown = {
        k: {s: {"fpr": round(float(np.mean(v)) * 100.0, 1), "n": len(v)} for s, v in d.items()}
        for k, d in wf_bk.items()
    }

    # Feature importances (§6.1)
    cue_importances: dict[str, dict[str, float]] = {}
    for cname, X_imp, y_imp in [
        ("bulk", mat_pcv(bulk_tr, pcv_idx), y_bulk),
        ("paired", Xp_pr, y_pr),
        ("spaphish", mat_pcv(sp_rows, pcv_idx), y_sp),
    ]:
        valid = ~np.all(~np.isfinite(X_imp), axis=1)
        clf_i = make_catboost(seed=SEED, monotone=True, n_features=27)
        clf_i.fit(X_imp[valid], y_imp[valid])
        fi = np.asarray(clf_i.get_feature_importance(), dtype=float).reshape(3, 9).sum(axis=0)
        fi_pct = fi / max(fi.sum(), 1e-12) * 100.0
        cue_importances[cname] = {KEYS[j]: round(float(fi_pct[j]), 1) for j in range(9)}

    # =========================================================================
    # SECTION 6.3 & FIGURE 3(c): Human Alignment, Linguistic q6, PCA, Alpha
    # =========================================================================
    all_alpha_rows = sp_rows + pr_rows + so_rows + mb_te
    X_alpha = mat_pcv(all_alpha_rows, pcv_idx).reshape(len(all_alpha_rows), 3, 9)
    per_cue_alpha = {KEYS[j]: round(krippendorff_alpha_interval(X_alpha[:, :, j]), 4) for j in range(9)}
    mean_alpha = round(float(np.mean(list(per_cue_alpha.values()))), 4)

    X_sp_mean9 = np.nanmean(mat_pcv(sp_rows, pcv_idx).reshape(len(sp_rows), 3, 9), axis=1)
    human_align: dict[str, Any] = {}
    for dim_key in ("distraction", "authority"):
        h = np.array([int((r.get("human") or {}).get(dim_key, -1)) for r in sp_rows])
        valid = h >= 0
        per_q = {}
        for ki, k in enumerate(KEYS):
            vals, hv, yv = X_sp_mean9[valid, ki], h[valid], y_sp[valid]
            wp = float(roc_auc_score(hv[yv == 1], vals[yv == 1]))
            wb = float(roc_auc_score(hv[yv == 0], vals[yv == 0]))
            rx_r = sp_stats.rankdata(vals)
            ry_r = sp_stats.rankdata(hv)
            rz_r = sp_stats.rankdata(yv)
            rx = rx_r - np.polyval(np.polyfit(rz_r, rx_r, 1), rz_r)
            ry = ry_r - np.polyval(np.polyfit(rz_r, ry_r, 1), rz_r)
            prho, pp = sp_stats.pearsonr(rx, ry)
            per_q[k] = {
                "within_phish": round(wp, 3),
                "within_benign": round(wb, 3),
                "partial_rho": round(float(prho), 3),
                "partial_p": float(f"{pp:.1e}"),
            }
        human_align[dim_key] = per_q

    # Within-class PCA on n=8,281 (SpaPhish + Paired + SpearPhishMX)
    pca_rows = sp_rows + pr_rows + mx_rows
    y_pca = np.array([r["label"] for r in pca_rows], dtype=int)
    X_pca9 = np.nanmean(mat_pcv(pca_rows, pcv_idx).reshape(len(pca_rows), 3, 9), axis=1)
    M_ph = X_pca9[y_pca == 1]
    Mz = (M_ph - M_ph.mean(axis=0)) / np.maximum(M_ph.std(axis=0), 1e-8)
    evals = np.linalg.eigvalsh(np.cov(Mz, rowvar=False))[::-1]
    evr = evals / evals.sum()
    pca_phish = {
        "n_two_class": len(pca_rows),
        "n_phish": len(M_ph),
        "pc1_evr_pct": round(float(evr[0]) * 100.0, 1),
        "n_pcs_for_90pct": int(np.searchsorted(np.cumsum(evr), 0.90) + 1),
    }

    # Linguistic fairness q6 mean on Real Org Mail (EN vs HE) vs SpaPhish phish
    X_org9 = np.nanmean(mat_pcv(org_rows, pcv_idx).reshape(len(org_rows), 3, 9), axis=1)
    q6_fairness = {
        "real_org_en_q6_mean": round(float(np.mean(X_org9[en_idx, 5])), 2),
        "real_org_he_q6_mean": round(float(np.mean(X_org9[he_idx, 5])), 2),
        "spaphish_phish_q6_mean": round(float(np.mean(X_sp_mean9[y_sp == 1, 5])), 2),
    }

    # =========================================================================
    # FIGURE 1 EMPIRICAL DATA (Computed LIVE from Paired + A4 Stealth Logs)
    # =========================================================================
    bins = np.linspace(0.0, 1.0, 26)
    a4_all = [r for r in qwen_stealth if r["attack"] == "A4_stealth_combined"]
    it_resets = [r for r in pr_neg if (r.get("scenario") or "") == "it_reset"]

    def _fig1_group(rows_g: list[dict]) -> dict[str, Any]:
        dz_s = np.nanmean(mat_prob(rows_g, dz_idx), axis=1)
        dz_s = dz_s[np.isfinite(dz_s)]
        hist, _ = np.histogram(dz_s, bins=bins, density=True)
        cue_m = np.nanmean(mat_pcv(rows_g, pcv_idx).reshape(len(rows_g), 3, 9), axis=1)
        return {
            "n": len(rows_g),
            "dz_median": round(float(np.median(dz_s)), 3),
            "dz_hist_density": [round(float(x), 4) for x in hist],
            "cue_means": [round(float(x), 3) for x in np.nanmean(cue_m, axis=0)],
        }

    fig1_empirical = {
        "bins": [round(float(b), 4) for b in bins],
        "cues": KEYS,
        "groups": {
            "paired_benign": _fig1_group(pr_neg),
            "it_resets": _fig1_group(it_resets),
            "paired_lures": _fig1_group(pr_pos),
            "stealth_a4": _fig1_group(a4_all),
        },
    }

    print(
        f"\n=== SECTION 6.3 CONSTRUCT SUMMARY ===\n"
        f"  Krippendorff alpha (n={len(all_alpha_rows)}): mean={mean_alpha:.3f} (min={min(per_cue_alpha.values()):.2f}, max={max(per_cue_alpha.values()):.2f})\n"
        f"  Within-phish PCA (n={pca_phish['n_two_class']}): PC1={pca_phish['pc1_evr_pct']}%, #PCs(90%)={pca_phish['n_pcs_for_90pct']}\n"
        f"  Human align (SpaPhish): Distraction->q1 rho={human_align['distraction']['q1_urgency']['partial_rho']:+.2f}, "
        f"Authority->q2 rho={human_align['authority']['q2_authority']['partial_rho']:+.2f}\n"
        f"  Linguistic q6 means: RealOrg EN={q6_fairness['real_org_en_q6_mean']}, HE={q6_fairness['real_org_he_q6_mean']}, SpaPhish phish={q6_fairness['spaphish_phish_q6_mean']}"
    )

    out = {
        "table2_corpora": table2,
        "table3_ood": table3,
        "longitudinal_drift": drift,
        "table4a_cv5": table4a,
        "table4b_transfer": table4b,
        "table5a_ablations": table5a,
        "table5b_ensemble": table5b,
        "table6_static_stealth": table6,
        "diagnostics": {
            "workflow_fp_breakdown": workflow_fp_breakdown,
            "cue_importances": cue_importances,
        },
        "construct": {
            "mean_alpha": mean_alpha,
            "per_cue_alpha": per_cue_alpha,
            "human_align": human_align,
            "pca_within_phish": pca_phish,
            "q6_fairness": q6_fairness,
            "cue_shifts": mean_shifts,
        },
        "fig1_empirical": fig1_empirical,
        "systems_efficiency": {
            "telemetry": tel_sum,
            "reasoning_ablation": reas_sum,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = SUMMARIES_DIR / "reproduced_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved complete reproduced results -> {out_path} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
