"""Generate Porcelain Light & Royal Cobalt benchmark charts from verified JSON reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fakenews.api.benchmarks import DATA_AUDIT  # noqa: E402

BG = "#F6F7F9"
SURFACE = "#FFFFFF"
INK = "#0F172A"
MUTED = "#64748B"
GRID = "#E2E8F0"
COBALT = "#1D4ED8"
SLATE = "#94A3B8"
REAL_GREEN = "#047857"
FAKE_RED = "#B91C1C"


def _style_ax(ax: Any, title: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=12.5, fontweight="bold", color=INK, pad=30, loc="left")
    ax.set_ylabel(ylabel, fontsize=10, color=MUTED)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9.2)


def build_politifact_chart(
    eval_report: dict[str, Any], batch_a: dict[str, Any] | None, out_path: Path
) -> None:
    pf = eval_report["datasets"]["politifact"]
    labels = ["Clean", "adv_A", "adv_B", "adv_C", "adv_D", "A5 Dil.", "A6 Raw"]
    onnx_vals = [
        pf["onnx_views"][k]["macro_f1"] * 100
        for k in ("clean", "adv_A", "adv_B", "adv_C", "adv_D", "a5_dilution", "a6_noise")
    ]
    b0_vals = [
        pf["b0_views"][k]["macro_f1"] * 100
        for k in ("clean", "adv_A", "adv_B", "adv_C", "adv_D", "a5_dilution", "a6_noise")
    ]
    if batch_a is not None:
        labels.append("A6 Norm.")
        norm_f1 = batch_a["politifact_a6_defense"]["views"]["a6_normalized"]["macro_f1"]
        onnx_vals.append(norm_f1 * 100)
        b0_vals.append(pf["b0_views"]["a6_noise"]["macro_f1"] * 100)

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.6), facecolor=BG)
    b1 = ax.bar(x - w / 2, onnx_vals, w, label="INT8 ONNX (Gated)", color=COBALT)
    b2 = ax.bar(x + w / 2, b0_vals, w, label="B0 (TF-IDF + LogReg)", color=SLATE)
    _style_ax(ax, "PolitiFact Deduplicated Test (n=88): INT8 ONNX vs. B0 Baseline", "Macro-F1 (%)")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 108)
    ax.legend(
        frameon=False,
        fontsize=9.2,
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
    )
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h + 1.4,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=INK,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def build_data_audit_chart(out_path: Path) -> None:
    names = [f"{r['dataset']}\n(drops={r['testOverlapsDropped']})" for r in DATA_AUDIT]
    clean = [r["b0CleanF1"] * 100 for r in DATA_AUDIT]
    worst = [r["b0WorstA1F1"] * 100 for r in DATA_AUDIT]
    x = np.arange(len(names))
    w = 0.34
    fig, ax = plt.subplots(figsize=(7.6, 4.2), facecolor=BG)
    b1 = ax.bar(x - w / 2, clean, w, label="B0 Clean F1", color=COBALT)
    b2 = ax.bar(x + w / 2, worst, w, label="B0 Worst A1 (adv_B)", color=FAKE_RED)
    _style_ax(ax, "Phase 0 Audit: Style Attacks Collapse Baseline TF-IDF", "Macro-F1 (%)")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 108)
    ax.legend(
        frameon=False,
        fontsize=9.2,
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
    )
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h + 1.5,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=INK,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def build_rss_chart(out_path: Path) -> None:
    stages = [
        "Batched\n[1,6,256]",
        "Batched\n[1,3,384]",
        "Arena Off\n[1,3,384]",
        "Chunked\nClean Bench",
        "Render Live\n/v1/health",
        "Render Live\nA5 (3 chunks)",
    ]
    vals = [480.3, 465.3, 413.6, 277.1, 261.0, 323.1]
    colors = [SLATE, SLATE, SLATE, COBALT, REAL_GREEN, REAL_GREEN]
    x = np.arange(len(stages))
    fig, ax = plt.subplots(figsize=(8.8, 4.3), facecolor=BG)
    bars = ax.bar(x, vals, width=0.58, color=colors)
    ax.axhline(
        512.0, color=FAKE_RED, linestyle="--", linewidth=1.4, label="Render Free Cap (512 MB)"
    )
    _style_ax(ax, "Memory Engineering: Serving RSS Under 512 MB Free Tier", "Peak RSS (MB)")
    ax.set_xticks(x, stages)
    ax.set_ylim(0, 570)
    ax.legend(frameon=False, fontsize=9.2, loc="upper right")
    for rect, v in zip(bars, vals, strict=True):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            v + 9,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=INK,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def build_gemini_chart(gem: dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), facecolor=BG)

    # Panel 1: Clean vs A2 vs B6 (INT8 ONNX vs B5 zero-shot Gemini)
    labels = ["Clean", "A2 Attack", "B6 Defense"]
    onnx_vals = [
        gem["conformal_clean_only"]["clean"]["macro_f1"] * 100,
        gem["conformal_clean_only"]["a2"]["macro_f1"] * 100,
        gem["b6_neutralize_plus_onnx"]["macro_f1"] * 100,
    ]
    b5_vals = [
        gem["b5_zero_shot_gemini"]["clean"]["macro_f1"] * 100,
        gem["b5_zero_shot_gemini"]["a2"]["macro_f1"] * 100,
        0.0,
    ]
    x = np.arange(len(labels))
    w = 0.34
    bars1 = ax1.bar(x[:2] - w / 2, onnx_vals[:2], w, label="INT8 ONNX", color=COBALT)
    bar_b6 = ax1.bar(x[2:3], onnx_vals[2:3], w, color=REAL_GREEN, label="ONNX + B6")
    bars2 = ax1.bar(x[:2] + w / 2, b5_vals[:2], w, label="B5 Gemini", color=SLATE)
    _style_ax(ax1, "PolitiFact (n=40): A2 Attack & B5/B6", "Macro-F1 (%)")
    ax1.set_xticks(x, labels)
    ax1.set_ylim(0, 108)
    ax1.legend(
        frameon=False,
        fontsize=8.6,
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
    )
    for bars in (bars1, bar_b6, bars2):
        for rect in bars:
            h = rect.get_height()
            ax1.text(
                rect.get_x() + rect.get_width() / 2,
                h + 1.5,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color=INK,
            )

    # Panel 2: Conformal recalibration on A2 (clean-only vs clean + val_a2)
    c_old = gem["conformal_clean_only"]["a2"]
    c_new = gem["conformal_with_val_a2"]["a2_all"]
    m_labels = ["Coverage", "Empty Set", "Sel. Error"]
    old_v = [
        c_old["coverage"] * 100,
        c_old["empty_rate"] * 100,
        c_old["selective_error_rate"] * 100,
    ]
    new_v = [
        c_new["coverage"] * 100,
        c_new["empty_rate"] * 100,
        c_new["selective_error_rate"] * 100,
    ]
    x2 = np.arange(len(m_labels))
    o_bars = ax2.bar(x2 - w / 2, old_v, w, label="Clean-Only (q=0.0024)", color=FAKE_RED)
    n_bars = ax2.bar(x2 + w / 2, new_v, w, label="+val_a2 (q=0.9221)", color=COBALT)
    _style_ax(ax2, "Conformal Recalibration on A2 (α=0.10)", "Rate (%)")
    ax2.set_xticks(x2, m_labels)
    ax2.set_ylim(0, 112)
    ax2.legend(
        frameon=False,
        fontsize=8.6,
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
    )
    for bars in (o_bars, n_bars):
        for rect in bars:
            h = rect.get_height()
            ax2.text(
                rect.get_x() + rect.get_width() / 2,
                h + 1.5,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color=INK,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def build_lun_ablation_chart(
    gpu_eval: dict[str, Any], a3: dict[str, Any], a4: dict[str, Any], out_path: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.6), facecolor=BG, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    lun = gpu_eval["datasets"]["lun"]
    van = gpu_eval["lun_ablation_adv"]["b1_vanilla"]["views"]
    fmax = gpu_eval["lun_ablation_adv"]["final_max"]["views"]
    views = ["clean", "adv_A", "adv_B", "a5_dilution", "a6_noise", "a6_normalized"]
    vlabels = ["Clean", "adv_A", "adv_B", "A5 Dil.", "A6 Raw", "A6 Norm."]
    x = np.arange(len(views))
    w = 0.25

    v_vals = [van[v]["macro_f1"] * 100 for v in views]
    g_vals = [lun["unified"][v]["macro_f1"] * 100 for v in views]
    m_vals = [fmax[v]["macro_f1"] * 100 for v in views]

    b1 = ax1.bar(x - w, v_vals, w, label="b1_vanilla (CE)", color=FAKE_RED)
    b2 = ax1.bar(x, g_vals, w, label="unified (gated)", color=COBALT)
    b3 = ax1.bar(x + w, m_vals, w, label="final_max (max)", color=REAL_GREEN)
    _style_ax(ax1, "LUN Adversarial Ablation (n=1,498)", "Macro-F1 (%)")
    ax1.set_xticks(x, vlabels)
    ax1.set_ylim(0, 110)
    ax1.legend(frameon=False, fontsize=8.4, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.01))
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax1.text(
                rect.get_x() + rect.get_width() / 2,
                h + 1.3,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=INK,
            )

    # Panel 2: A3 unseen Qwen2.5-3B + A4 adaptive attack ASR
    p2_labels = [
        "A3 Clean\n(n=100)",
        "A3 All\n(n=100)",
        "A3 Gated\n(n=13)",
        "A4 ASR\n@1",
        "A4 ASR\n@3 / @5",
    ]
    p2_vals = [
        a3["clean"]["macro_f1"] * 100,
        a3["a3_all"]["macro_f1"] * 100,
        a3["a3_gate_passed"]["macro_f1"] * 100,
        a4["asr_at_1"] * 100,
        a4["asr_at_5"] * 100,
    ]
    p2_colors = [COBALT, COBALT, REAL_GREEN, FAKE_RED, FAKE_RED]
    x2 = np.arange(len(p2_labels))
    bars2 = ax2.bar(x2, p2_vals, width=0.58, color=p2_colors)
    _style_ax(ax2, "Unseen Qwen2.5-3B: A3 F1 & A4 ASR", "Percent (%)")
    ax2.set_xticks(x2, p2_labels, fontsize=8.2)
    ax2.set_ylim(0, 112)
    for rect, v in zip(bars2, p2_vals, strict=True):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            v + 1.8,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=INK,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def build_cross_domain_chart(
    eval_report: dict[str, Any],
    gpu_eval: dict[str, Any],
    batch_a: dict[str, Any] | None,
    out_path: Path,
) -> None:
    labels = ["LUN\n(in-domain)", "PolitiFact\n(in-domain, INT8)", "GossipCop\n(zero-shot)"]
    model_vals = [
        gpu_eval["datasets"]["lun"]["unified"]["clean"]["macro_f1"] * 100,
        eval_report["datasets"]["politifact"]["onnx_views"]["clean"]["macro_f1"] * 100,
        gpu_eval["datasets"]["gossipcop"]["unified"]["clean"]["macro_f1"] * 100,
    ]
    b0_vals = [
        gpu_eval["datasets"]["lun"]["b0"]["clean"]["macro_f1"] * 100,
        eval_report["datasets"]["politifact"]["b0_views"]["clean"]["macro_f1"] * 100,
        gpu_eval["datasets"]["gossipcop"]["b0"]["clean"]["macro_f1"] * 100,
    ]
    if batch_a is not None:
        labels.append("LIAR2\n(zero-shot)")
        model_vals.append(batch_a["liar2_zero_shot_ood"]["metrics"]["macro_f1"] * 100)
        b0_vals.append(0.0)

    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.6, 4.3), facecolor=BG)
    b1 = ax.bar(x - w / 2, model_vals, w, label="Unified Model", color=COBALT)
    b2 = ax.bar(x[:3] + w / 2, b0_vals[:3], w, label="In-Domain B0 (TF-IDF)", color=SLATE)
    _style_ax(ax, "In-Domain vs. Zero-Shot Cross-Domain Generalization", "Clean Macro-F1 (%)")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=9.0, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.01))
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h + 1.5,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=INK,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def main() -> None:
    out_dir = Path("docs/benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_report = json.loads(
        Path("models/unified_lun_pf/eval_out/eval_report.json").read_text(encoding="utf-8")
    )
    batch_a_path = Path("models/unified_lun_pf/eval_out/batch_a_report.json")
    batch_a = (
        json.loads(batch_a_path.read_text(encoding="utf-8")) if batch_a_path.is_file() else None
    )
    build_politifact_chart(eval_report, batch_a, out_dir / "politifact_robustness.png")
    build_data_audit_chart(out_dir / "data_audit_b0_drop.png")
    build_rss_chart(out_dir / "serving_rss_budget.png")
    gem_path = Path("models/unified_lun_pf/eval_out/gemini_suite_report.json")
    if gem_path.is_file():
        gem = json.loads(gem_path.read_text(encoding="utf-8"))
        build_gemini_chart(gem, out_dir / "gemini_a2_and_b5_b6.png")
    gpu_path = Path("models/unified_lun_pf/eval_out/gpu_eval_full.json")
    a3_path = Path("models/unified_lun_pf/eval_out/a3_qwen_report.json")
    a4_path = Path("models/unified_lun_pf/eval_out/a4_adaptive_report.json")
    if gpu_path.is_file() and a3_path.is_file() and a4_path.is_file():
        gpu_eval = json.loads(gpu_path.read_text(encoding="utf-8"))
        a3 = json.loads(a3_path.read_text(encoding="utf-8"))
        a4 = json.loads(a4_path.read_text(encoding="utf-8"))
        build_lun_ablation_chart(gpu_eval, a3, a4, out_dir / "lun_ablation_and_a3_a4.png")
        build_cross_domain_chart(
            eval_report, gpu_eval, batch_a, out_dir / "cross_domain_summary.png"
        )
    print("generated_charts=", sorted(p.name for p in out_dir.glob("*.png")))


if __name__ == "__main__":
    main()
