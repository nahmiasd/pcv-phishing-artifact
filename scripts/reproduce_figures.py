#!/usr/bin/env python3
"""Regenerate all 3 publication-grade vector PDF figures from results/summaries/reproduced_results.json.

Produces in `figures/`:
  1. fig1_architecture.pdf             -- Pipeline schematic + 1-D score overlap vs. 9-cue profile
  2. fig2_drift_and_calib.pdf          -- (a) 10-Yr Real Org Drift (Pure Bulk), (b) Cross-Gen Calibrated Recall
  3. fig3_diagnostics_and_construct.pdf -- (a) Workflow FP Breakdown, (b) Cue Shift, (c) Human Alignment

All PDFs are written with blank Title/Author/Creator metadata for double-blind review.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcv.config import FIGURES_DIR, PCV_KEYS, SUMMARIES_DIR  # noqa: E402

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
BLANK_PDF_META = {"Title": "", "Author": "", "Subject": "", "Keywords": "", "Creator": ""}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.4,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 6.6,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def make_fig1_architecture(res: dict) -> None:
    fig1_emp = res["fig1_empirical"]
    fig = plt.figure(figsize=(7.15, 3.62), facecolor="white")
    gs = gridspec.GridSpec(
        2, 2, height_ratios=[0.26, 1.0], width_ratios=[0.96, 1.16], hspace=0.58, wspace=0.25
    )

    ax_p = fig.add_subplot(gs[0, :])
    ax_p.set_xlim(-0.02, 1.02)
    ax_p.set_ylim(-0.08, 1.08)
    ax_p.axis("off")

    steps = [
        (0.000, 0.155, "Email Text", "Subject + Body\n+ Inline URLs", "#f8fafc", "#475569"),
        (0.190, 0.220, "Open-Weight LLMs (M=3)", "Single reasoning-free JSON\npass (0–3 ordinal scale)", "#eff6ff", "#1d4ed8"),
        (0.445, 0.200, "27-D Concept Vector", "9 pure-risk cues × 3 LLMs\n(no concept labels needed)", "#f0f9ff", "#0369a1"),
        (0.680, 0.160, "Local Head", "LogReg (transfer)\nor GBDT (local)", "#f8fafc", "#334155"),
        (0.875, 0.125, "SOC Triage", "Risk score +\n9-cue profile", "#f0fdf4", "#15803d"),
    ]
    for x, w, title, sub, fc, ec in steps:
        patch = FancyBboxPatch(
            (x, 0.08), w, 0.84, boxstyle="round,pad=0.012,rounding_size=0.035",
            facecolor=fc, edgecolor=ec, linewidth=0.95,
        )
        ax_p.add_patch(patch)
        ax_p.text(x + w / 2, 0.68, title, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#0f172a")
        ax_p.text(x + w / 2, 0.30, sub, ha="center", va="center", fontsize=6.1, color="#334155", linespacing=1.18)

    for x0, x1 in [(0.160, 0.185), (0.415, 0.440), (0.650, 0.675), (0.845, 0.870)]:
        ax_p.annotate(
            "", xy=(x1, 0.50), xytext=(x0, 0.50),
            arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#475569", mutation_scale=8.5),
        )

    ax_a = fig.add_subplot(gs[1, 0])
    bins = np.array(fig1_emp["bins"])
    centers = 0.5 * (bins[:-1] + bins[1:])
    grp = fig1_emp["groups"]

    def _smooth(arr: list[float]) -> np.ndarray:
        a = np.array(arr, dtype=float)
        return np.convolve(np.pad(a, 1, mode="edge"), np.array([0.2, 0.6, 0.2]), mode="valid")

    y_ben = _smooth(grp["paired_benign"]["dz_hist_density"])
    y_it = _smooth(grp["it_resets"]["dz_hist_density"])
    y_a4 = _smooth(grp["stealth_a4"]["dz_hist_density"])

    ax_a.fill_between(centers, y_ben, color="#64748b", alpha=0.22)
    ax_a.plot(centers, y_ben, color="#475569", lw=1.25)
    ax_a.fill_between(centers, y_a4, color="#dc2626", alpha=0.20)
    ax_a.plot(centers, y_a4, color="#b91c1c", lw=1.45)
    ax_a.fill_between(centers, y_it * 0.42, color="#0d9488", alpha=0.16)
    ax_a.plot(centers, y_it * 0.42, color="#0d9488", lw=1.45, ls="--")

    med_a4 = grp["stealth_a4"]["dz_median"]
    med_it = grp["it_resets"]["dz_median"]
    ax_a.axvline(med_a4, color="#b91c1c", lw=0.9, ls=":")
    ax_a.axvline(med_it, color="#0d9488", lw=0.9, ls=":")
    ax_a.annotate(
        f"Calm stealth\nmed {med_a4:.2f}", xy=(med_a4, 1.95), xytext=(0.35, 3.05),
        fontsize=6.3, color="#991b1b", fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=0.75, color="#991b1b"),
    )
    ax_a.annotate(
        f"Benign IT resets\nmed {med_it:.2f}", xy=(med_it, 2.70), xytext=(0.40, 3.95),
        fontsize=6.3, color="#0f766e", fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=0.75, color="#0f766e"),
    )
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 4.70)
    ax_a.set_xlabel("Direct-ZeroShot Scalar Score p(phish)")
    ax_a.set_ylabel("Relative Density")
    ax_a.set_title("(a) 1-D Scalar Score Collides Workflows & Stealth", fontsize=8.0, fontweight="bold", pad=8)
    ax_a.grid(axis="y", linestyle="--", alpha=0.6)

    ax_b = fig.add_subplot(gs[1, 1])
    x9 = np.arange(9)
    short_k = ["q1\nUrg.", "q2\nAuth.", "q3\nCoer.", "q4\nLink", "q5\nID", "q6\nLang.", "q7\nPrem.", "q8\nHarv.", "q9\nByp."]

    ax_b.axvspan(-0.45, 2.45, color="#fef3c7", alpha=0.28, zorder=0)
    ax_b.axvspan(2.55, 5.45, color="#e0f2fe", alpha=0.30, zorder=0)
    ax_b.axvspan(5.55, 8.45, color="#fee2e2", alpha=0.26, zorder=0)
    ax_b.text(1.0, 2.66, "I. Persuasion", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#92400e")
    ax_b.text(4.0, 2.66, "II. Surface / ID", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#075985")
    ax_b.text(7.0, 2.66, "III. Premise & Bypass", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#991b1b")

    h1, = ax_b.plot(x9, grp["paired_benign"]["cue_means"], marker="o", ms=4.1, lw=1.35, color="#475569", label="Benign Workflows (Paired)")
    h2, = ax_b.plot(x9, grp["it_resets"]["cue_means"], marker="s", ms=4.1, lw=1.40, ls="--", color="#0d9488", label="Benign IT Resets")
    h3, = ax_b.plot(x9, grp["stealth_a4"]["cue_means"], marker="D", ms=4.4, lw=1.65, color="#b91c1c", label="Calm Stealth Lures")
    h4, = ax_b.plot(x9, grp["paired_lures"]["cue_means"], marker="^", ms=3.8, lw=1.15, ls=":", color="#1d4ed8", alpha=0.90, label="Targeted Spear Lures (Clean)")

    q4_a4 = grp["stealth_a4"]["cue_means"][3]
    q9_a4 = grp["stealth_a4"]["cue_means"][8]
    q9_ben = grp["paired_benign"]["cue_means"][8]
    ax_b.annotate(
        f"Links stripped\n(q4 = {q4_a4:.2f})", xy=(3.10, q4_a4 + 0.01), xytext=(4.05, 0.14),
        ha="center", va="bottom", fontsize=5.5, color="#991b1b", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
        arrowprops=dict(arrowstyle="->", lw=0.75, color="#991b1b"),
    )
    ax_b.annotate(
        f"5× bypass\n({q9_a4:.2f} vs {q9_ben:.2f})", xy=(8, q9_a4 + 0.04), xytext=(6.25, 2.08),
        fontsize=6.0, color="#991b1b", fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=0.75, color="#991b1b"),
    )
    ax_b.set_xticks(x9)
    ax_b.set_xticklabels(short_k, fontsize=6.7)
    ax_b.set_xlim(-0.45, 8.45)
    ax_b.set_ylim(-0.08, 2.75)
    ax_b.set_ylabel("Mean Cue Score (0–3)")
    ax_b.set_title("(b) Nine-Cue PCV Profile Untangles the Overlap", fontsize=8.0, fontweight="bold", pad=8)
    ax_b.grid(axis="y", linestyle="--", alpha=0.6)

    fig.legend(
        handles=[h1, h2, h3, h4], loc="upper center", bbox_to_anchor=(0.52, 0.785),
        ncol=4, fontsize=6.4, frameon=True, facecolor="white", edgecolor="#cbd5e1",
        columnspacing=1.0, handletextpad=0.45, borderpad=0.35,
    )
    fig.subplots_adjust(left=0.065, right=0.99, top=0.97, bottom=0.11)
    fig.savefig(FIGURES_DIR / "fig1_architecture.pdf", bbox_inches="tight", metadata=BLANK_PDF_META)
    plt.close(fig)


def make_fig2_drift_and_calib(res: dict) -> None:
    drift = res["longitudinal_drift"]
    xgen = res["table4b_transfer"]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.50), gridspec_kw={"width_ratios": [1.0, 1.15]})

    ncals = ["n100", "n250", "n500", "n1170"]
    nlbls = ["100", "250", "500", "1,170\n(All)"]
    xd = np.arange(len(ncals))

    d_series = [
        ("TF-IDF (Bulk)", "tfidf_bulk", "#94a3b8", "v", ":"),
        ("TE3-Small (Bulk)", "te3_bulk", "#0d9488", "s", "--"),
        ("BGE-M3 (Bulk)", "bge_bulk", "#64748b", "^", "-."),
        ("Direct-ZeroShot", "dz_0shot", "#d97706", "d", ":"),
        ("PCV (GBDT, Bulk)", "pcv_gbdt_bulk", "#1d4ed8", "o", "-"),
    ]
    for lbl, dk, col, mk, ls in d_series:
        ys = [drift[dk][n]["mean_fpr_pct"] for n in ncals]
        sds = [drift[dk][n]["sd_pct"] for n in ncals]
        axes[0].errorbar(
            xd, ys, yerr=sds, marker=mk, markersize=4.2, linewidth=1.55,
            linestyle=ls, capsize=2.2, elinewidth=0.85, label=lbl, color=col,
        )
    axes[0].axhline(1.0, color="#b91c1c", linestyle="--", linewidth=0.95, alpha=0.85, label="Target 1% FPR")
    axes[0].set_xticks(xd)
    axes[0].set_xticklabels(nlbls, fontsize=7.2)
    axes[0].set_xlabel("2014–2019 Calibration Emails (N)")
    axes[0].set_ylabel("2023–2026 Realized FPR (%)")
    axes[0].set_ylim(0.0, 18.2)
    axes[0].set_title("(a) 10-Year Drift on Real Org Mail (Pure Bulk)", fontweight="bold", pad=28)
    axes[0].grid(True, linestyle="--", alpha=0.55)
    axes[0].legend(
        fontsize=5.8, loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=3, frameon=True, facecolor="white", edgecolor="#cbd5e1",
        columnspacing=0.55, handletextpad=0.35,
    )

    dirs = [
        ("paired_to_10org", "Paired →\n10-Org"),
        ("10org_to_paired", "10-Org →\nPaired"),
        ("10org_to_ephish", "10-Org →\nePhishLLM"),
        ("ephish_to_10org", "ePhishLLM\n→ 10-Org"),
    ]
    xb = np.arange(len(dirs))
    c_series = [
        ("PCV (LogReg)", "pcv_logreg", "#1d4ed8", ""),
        ("Direct-ZS (LogReg)", "dz_logreg", "#d97706", ".."),
        ("ModernBERT (FT)", "modernbert", "#64748b", "xx"),
        ("TE3-Small (LogReg)", "te3_logreg", "#0d9488", "//"),
    ]
    wb = 0.78 / len(c_series)
    for i, (lbl, mk, col, ht) in enumerate(c_series):
        means = [xgen[dk][mk]["calib"]["n250"]["tpr_mean"] for dk, _ in dirs]
        p5 = [xgen[dk][mk]["calib"]["n250"]["tpr_p5"] for dk, _ in dirs]
        p95 = [xgen[dk][mk]["calib"]["n250"]["tpr_p95"] for dk, _ in dirs]
        yerr_lo = [max(0.0, m - lo) for m, lo in zip(means, p5)]
        yerr_hi = [max(0.0, hi - m) for m, hi in zip(means, p95)]
        pos = xb + (i - 1.5) * wb
        axes[1].bar(
            pos, means, width=wb, label=lbl, color=col,
            edgecolor="#1e293b", linewidth=0.45, hatch=ht, alpha=0.92,
        )
        axes[1].errorbar(
            pos, means, yerr=[yerr_lo, yerr_hi], fmt="none",
            ecolor="#0f172a", elinewidth=0.75, capsize=1.8, zorder=4,
        )

    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([lbl for _, lbl in dirs], fontsize=7.1)
    axes[1].set_ylim(0, 102)
    axes[1].set_ylabel("Calibrated Recall @ ~1% FPR (%)")
    axes[1].set_title("(b) Cross-Generator Transfer (250 Benign Cal.)", fontweight="bold", pad=28)
    axes[1].grid(axis="y", linestyle="--", alpha=0.55)
    axes[1].legend(
        fontsize=5.9, loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, frameon=True, facecolor="white", edgecolor="#cbd5e1",
        columnspacing=0.65, handletextpad=0.35,
    )

    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIGURES_DIR / "fig2_drift_and_calib.pdf", bbox_inches="tight", metadata=BLANK_PDF_META)
    plt.close(fig)


def make_fig3_diagnostics_and_construct(res: dict) -> None:
    wfp = res["diagnostics"]["workflow_fp_breakdown"]
    shifts = res["construct"]["cue_shifts"]
    h_align = res["construct"]["human_align"]

    fig = plt.figure(figsize=(7.15, 2.58), facecolor="white")
    gs = gridspec.GridSpec(
        2, 2, width_ratios=[1.05, 1.25], height_ratios=[1.42, 0.78], hspace=0.38, wspace=0.30
    )

    ax_a = fig.add_subplot(gs[:, 0])
    top_scns = sorted(wfp["dz_0shot"].keys(), key=lambda s: -wfp["dz_0shot"][s]["fpr"])[:8]
    y_pos = np.arange(len(top_scns))
    h = 0.25
    ax_a.barh(
        y_pos - h, [wfp["dz_0shot"][s]["fpr"] for s in top_scns], height=h,
        color="#d97706", edgecolor="#1e293b", linewidth=0.35, hatch="//", label="Direct-ZS (Uncal.)",
    )
    ax_a.barh(
        y_pos, [wfp["dz_cal"][s]["fpr"] for s in top_scns], height=h,
        color="#fde68a", edgecolor="#1e293b", linewidth=0.35, hatch="..", label="Direct-ZS (Cal.)",
    )
    ax_a.barh(
        y_pos + h, [wfp["pcv_cal"][s]["fpr"] for s in top_scns], height=h,
        color="#1d4ed8", edgecolor="#1e293b", linewidth=0.35, label="PCV GBDT (Cal.)",
    )
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(
        [s.replace("_", " ").title().replace("It ", "IT ").replace("Hr ", "HR ") for s in top_scns],
        fontsize=6.9,
    )
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 104)
    ax_a.set_xlabel("False-Positive Rate (%)")
    ax_a.set_title("(a) Benign Workflow False Positives", fontsize=8.1, fontweight="bold", pad=6)
    ax_a.legend(fontsize=6.0, loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax_a.grid(axis="x", linestyle="--", alpha=0.55)

    keys = list(PCV_KEYS)
    short_k = ["q1\nUrg.", "q2\nAuth.", "q3\nCoer.", "q4\nLink", "q5\nID", "q6\nLang.", "q7\nPrem.", "q8\nHarv.", "q9\nByp."]

    ax_b = fig.add_subplot(gs[0, 1])
    atks = ["A0_paraphrase", "A1_persuasion_mask", "A2_link_to_reply", "A4_stealth_combined"]
    short_a = ["Paraphrase", "Calm Tone", "No Links", "Stealth"]
    mat_b = np.array([[shifts[a][q] for q in keys] for a in atks])
    sns.heatmap(
        mat_b, annot=True, fmt="+.2f", cmap="RdBu_r", center=0.0, vmin=-1.5, vmax=0.95,
        xticklabels=False, yticklabels=short_a, cbar=False,
        annot_kws={"size": 5.6}, linewidths=0.45, linecolor="#f1f5f9", ax=ax_b,
    )
    ax_b.tick_params(axis="x", length=0)
    ax_b.set_yticklabels(short_a, rotation=0, fontsize=6.8)
    ax_b.set_title("(b) Mean Cue Shift Under Static Rewrites", fontsize=8.1, fontweight="bold", pad=5)

    ax_c = fig.add_subplot(gs[1, 1])
    h_dims = [("distraction", "Distraction"), ("authority", "Authority")]
    mat_c = np.array([[h_align[dk][q]["partial_rho"] for q in keys] for dk, _ in h_dims])
    sns.heatmap(
        mat_c, annot=True, fmt="+.2f", cmap="RdBu_r", center=0.0, vmin=-0.35, vmax=0.46,
        xticklabels=short_k, yticklabels=[lbl for _, lbl in h_dims], cbar=False,
        annot_kws={"size": 5.6}, linewidths=0.45, linecolor="#f1f5f9", ax=ax_c,
    )
    ax_c.set_xticklabels(short_k, rotation=0, fontsize=6.4)
    ax_c.set_yticklabels([lbl for _, lbl in h_dims], rotation=0, fontsize=6.8)
    ax_c.set_title("(c) Partial Correlation vs. 3-Expert Labels (SpaPhish)", fontsize=8.1, fontweight="bold", pad=5)

    fig.subplots_adjust(left=0.145, right=0.99, top=0.90, bottom=0.13)
    fig.savefig(FIGURES_DIR / "fig3_diagnostics_and_construct.pdf", bbox_inches="tight", metadata=BLANK_PDF_META)
    plt.close(fig)


def main() -> None:
    res_path = SUMMARIES_DIR / "reproduced_results.json"
    if not res_path.exists():
        raise SystemExit(f"Missing {res_path}. Run `python scripts/reproduce_tables.py` first.")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    make_fig1_architecture(res)
    make_fig2_drift_and_calib(res)
    make_fig3_diagnostics_and_construct(res)
    print(f"[OK] Generated 3 vector PDF figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
