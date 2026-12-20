"""Generate publication-grade 3-panel hero benchmark figure from real reports/*.json data.

Usage:
    python scripts/plot_benchmarks.py
Outputs:
    assets/hero_benchmarks.png  (300 DPI raster for GitHub README)
    assets/hero_benchmarks.svg  (vector archive)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"
ASSETS = PROJECT_ROOT / "assets"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _find_row(rows: list[dict], **conds) -> dict:
    for r in rows:
        if all(r.get(k) == v for k, v in conds.items()):
            return r
    raise KeyError(f"Row not found for {conds}")


def build_hero_figure() -> None:
    q05 = _load("quant_bench_Qwen2.5-0.5B-Instruct.json")["rows"]
    q3b = _load("quant_bench_Qwen2.5-3B-Instruct.json")["rows"]
    q7b = _load("quant_bench_Qwen2.5-7B-Instruct_int4head.json")["rows"]
    s3b = _load("spec_bench_Qwen2.5-0.5B-Instruct_int4_to_Qwen2.5-3B-Instruct_int4.json")["rows"]
    st4 = _load("stage4_bench.json")["adaptive_spec_7b"]
    l7b = _load("long_ctx_Qwen2.5-7B-Instruct_int4.json")["rows"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#1E293B",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    C_GREY = "#94A3B8"
    C_DARK_GREY = "#64748B"
    C_BLUE = "#4C78A8"
    C_TEAL = "#0F9D8A"
    C_ORANGE = "#E07A38"
    C_ROSE = "#C45B5B"
    C_RED = "#DC2626"
    C_GRID = "#E2E8F0"

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))
    fig.subplots_adjust(wspace=0.25)

    # =========================================================================
    # Panel (a): Throughput Scaling (0.5B / 3B / 7B)
    # =========================================================================
    ax = axes[0]
    models = ["Qwen2.5-0.5B", "Qwen2.5-3B", "Qwen2.5-7B"]
    bf16_eager = [
        _find_row(q05, config_name="BF16 + Dynamic")["decode_tps"],
        _find_row(q3b, config_name="BF16 + Dynamic")["decode_tps"],
        None,  # 14.2 GiB OOM on 8 GB GPU
    ]
    bf16_comp = [
        _find_row(q05, config_name="BF16 + Static + Compile")["decode_tps"],
        _find_row(q3b, config_name="BF16 + Static + Compile")["decode_tps"],
        None,  # 14.2 GiB OOM on 8 GB GPU
    ]
    int4_comp = [
        _find_row(q05, config_name="INT4(TinyGEMM) + Static + Compile")["decode_tps"],
        _find_row(q3b, config_name="INT4(TinyGEMM) + Static + Compile")["decode_tps"],
        _find_row(q7b, config_name="INT4(TinyGEMM) + Static + Compile")["decode_tps"],
    ]
    spec_peak = [
        None,  # 0.5B serves as draft model
        max(r["spec_tps"] for r in s3b),
        max(r["spec_tps"] for r in st4 if r["strategy"] == "Adaptive (1,2,3,5)"),
    ]

    x = np.arange(len(models))
    w = 0.205
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    series_a = [
        (bf16_eager, C_GREY, "BF16 Eager"),
        (bf16_comp, C_BLUE, "BF16 + Compile"),
        (int4_comp, C_TEAL, "INT4 TinyGEMM + Compile"),
        (spec_peak, C_ORANGE, "INT4 + Speculative (Peak)"),
    ]

    for idx_s, (vals, color, label) in enumerate(series_a):
        xs_plot, ys_plot = [], []
        for i, v in enumerate(vals):
            if v is not None:
                xs_plot.append(x[i] + offsets[idx_s])
                ys_plot.append(v)
        ax.bar(
            xs_plot,
            ys_plot,
            width=w * 0.84,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            label=label,
            zorder=3,
        )
        for bx, by in zip(xs_plot, ys_plot):
            is_hero = (by >= 340) or (by in (spec_peak[1], spec_peak[2]))
            ax.text(
                bx,
                by + 6,
                f"{by:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2 if not is_hero else 8.1,
                fontweight="bold" if is_hero else "normal",
                color="#0F172A" if is_hero else "#475569",
            )

    # 0.5B 10.0x callout
    ax.annotate(
        "10.0× vs BF16",
        xy=(x[0] + offsets[2], 350.0),
        xytext=(x[0] + offsets[2] + 0.04, 396),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#ECFDF5", edgecolor=C_TEAL, linewidth=0.85),
    )

    # Clean non-overlapping OOM pill spanning BF16 slots of 7B
    oom_left = x[2] + offsets[0] - (w * 0.42)
    oom_width = (offsets[1] - offsets[0]) + (w * 0.74)
    oom_box = mpatches.FancyBboxPatch(
        (oom_left, 8),
        oom_width,
        46,
        boxstyle="round,pad=0.015,rounding_size=0.04",
        facecolor="#FEF2F2",
        edgecolor="#FCA5A5",
        linestyle="--",
        linewidth=0.9,
        zorder=3,
    )
    ax.add_patch(oom_box)
    ax.text(
        oom_left + oom_width / 2,
        31,
        "BF16 OOM\n(14.2 GiB)",
        ha="center",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=C_RED,
        zorder=4,
    )

    ax.annotate(
        "OOM → 148.9\n(Peak, 5.0 GiB)",
        xy=(x[2] + offsets[3], 172),
        xytext=(x[2] + 0.05, 250),
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color="#C2410C",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.15, connectionstyle="arc3,rad=-0.16"),
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFF7ED", edgecolor=C_ORANGE, linewidth=0.85),
    )

    ax.set_title("(a) Throughput Scaling", pad=10)
    ax.set_ylabel("Decode Throughput (tokens/s)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 430)
    ax.grid(axis="y", color=C_GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.6, loc="upper right")

    # =========================================================================
    # Panel (b): Long-Context Peak VRAM (Qwen2.5-7B INT4)
    # =========================================================================
    ax = axes[1]
    seq_lens = sorted({r["seq_len"] for r in l7b})
    phys_gib = 8151.0 / 1024.0   # 7.96 GiB (RTX 5060 Laptop 8 GB)
    cap_gib = phys_gib * 0.95    # 7.56 GiB (95% hard memory fraction)

    def _extract_mode(mode: str):
        ok_x, ok_y, oom_x = [], [], []
        for s in seq_lens:
            row = _find_row(l7b, seq_len=s, mode=mode)
            if row["status"] == "OK":
                ok_x.append(s)
                ok_y.append(row["peak_vram_mib"] / 1024.0)
            else:
                oom_x.append(s)
        return ok_x, ok_y, oom_x

    nx, ny, noom = _extract_mode("naive_bf16")
    bx, by, _ = _extract_mode("chunked_bf16")
    ix, iy, _ = _extract_mode("chunked_int8")

    # Danger zone & dual reference lines with zero label overlap
    ax.axhspan(cap_gib, 8.70, color="#FEF2F2", alpha=0.62, zorder=0)
    ax.axhline(phys_gib, color=C_RED, linestyle="--", linewidth=1.25, zorder=2)
    ax.axhline(cap_gib, color="#EA580C", linestyle=":", linewidth=1.15, zorder=2)
    ax.text(460, phys_gib + 0.14, "8 GB Physical VRAM (7.96 GiB)", fontsize=7.6, fontweight="bold", color=C_RED)
    ax.text(460, cap_gib + 0.08, "95% Experiment Cap (~7.56 GiB)", fontsize=7.3, color="#C2410C")

    ax.plot(
        nx, ny, color=C_DARK_GREY, marker="s", markersize=5.4, linewidth=2.0,
        label="Naive Prefill (INT4 W + BF16 KV)", zorder=4,
    )
    if noom:
        ax.plot([nx[-1], noom[0]], [ny[-1], cap_gib], color=C_RED, linestyle="--", linewidth=1.2, alpha=0.75, zorder=3)
        ax.scatter(noom, [cap_gib] * len(noom), marker="X", s=82, color=C_RED, zorder=5)
        for ox in noom:
            ax.text(ox, cap_gib + 0.22, "OOM", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_RED)

    ax.plot(
        bx, by, color=C_BLUE, marker="o", markersize=5.4, linewidth=2.0,
        label="Chunked (512) + BF16 KV", zorder=4,
    )
    ax.plot(
        ix, iy, color=C_TEAL, marker="D", markersize=5.4, linewidth=2.3,
        label="Chunked (512) + INT8 KV", zorder=5,
    )

    # Clean non-overlapping 16K callouts
    ax.annotate(
        f"{by[-1]:.2f} GiB",
        xy=(bx[-1], by[-1]),
        xytext=(bx[-1] * 0.56, by[-1] + 0.42),
        fontsize=8.0,
        fontweight="bold",
        color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95),
    )
    ax.annotate(
        f"{iy[-1]:.2f} GiB (-49.2% KV)",
        xy=(ix[-1], iy[-1]),
        xytext=(5800, 4.18),
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.05, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#ECFDF5", edgecolor=C_TEAL, linewidth=0.85),
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks(seq_lens)
    ax.set_xticklabels(["512", "2K", "4K", "8K", "16K"])
    ax.set_xlim(390, 23500)
    ax.set_ylim(3.75, 8.70)
    ax.set_title("(b) Long-Context Peak VRAM (7B INT4)", pad=10)
    ax.set_xlabel("Context Length (tokens, log2 scale)")
    ax.set_ylabel("Peak Allocated VRAM (GiB)")
    ax.grid(True, which="major", color=C_GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
        fontsize=7.4,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.74),
    )

    # =========================================================================
    # Panel (c): Speculative Speedup vs Target Compile (0.5B -> 7B Full INT4)
    # =========================================================================
    ax = axes[2]
    task_keys = ["code_python", "tech_explain", "structured_summary"]
    task_labels = ["Python Code", "Tech Explain", "Summary"]
    strategies = [
        ("Fixed K=3", C_DARK_GREY),
        ("Fixed K=5", C_BLUE),
        ("Fixed K=7", C_ROSE),
        ("Adaptive (1,2,3,5)", C_ORANGE),
    ]

    xc = np.arange(len(task_keys))
    wc = 0.205
    c_offsets = [-1.5 * wc, -0.5 * wc, 0.5 * wc, 1.5 * wc]

    ax.axhline(1.0, color="#334155", linestyle="--", linewidth=1.2, zorder=2)
    ax.text(2.65, 1.03, "1.0×", ha="right", va="bottom", fontsize=7.9, fontweight="bold", color="#334155")

    for idx_st, (strat, color) in enumerate(strategies):
        vals = [_find_row(st4, task=t, strategy=strat)["speedup_vs_compiled"] for t in task_keys]
        xs_c = xc + c_offsets[idx_st]
        ax.bar(
            xs_c,
            vals,
            width=wc * 0.82,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            label=strat,
            zorder=3,
        )
        for bx, by in zip(xs_c, vals):
            is_neg = by < 1.0
            is_best = (strat == "Adaptive (1,2,3,5)" and by >= 2.2) or (strat == "Fixed K=3" and by in (1.29, 1.98))
            ax.text(
                bx,
                by + 0.04,
                f"{by:.2f}×",
                ha="center",
                va="bottom",
                fontsize=6.9 if not (is_neg or is_best) else 7.3,
                fontweight="bold" if (is_neg or is_best) else "normal",
                color=C_RED if is_neg else "#1E293B",
            )

    # Place over-speculation callout cleanly in empty whitespace above Tech Explain bars!
    ax.annotate(
        "Over-speculation\n(K=7 drops to 0.89×)",
        xy=(xc[1] + c_offsets[2], 1.01),
        xytext=(xc[1] - 0.02, 1.84),
        ha="center",
        fontsize=7.1,
        fontweight="bold",
        color=C_RED,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.05, connectionstyle="arc3,rad=0.12"),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.85),
    )

    ax.set_title("(c) Speculative Speedup (0.5B → 7B INT4)", pad=10)
    ax.set_ylabel("Speedup vs Target Compiled (×)")
    ax.set_xticks(xc)
    ax.set_xticklabels(task_labels)
    ax.set_xlim(-0.55, 2.72)
    ax.set_ylim(0, 2.75)
    ax.grid(axis="y", color=C_GRID, linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.5, loc="upper center", ncol=2)

    ASSETS.mkdir(parents=True, exist_ok=True)
    png_path = ASSETS / "hero_benchmarks.png"
    svg_path = ASSETS / "hero_benchmarks.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {png_path} ({png_path.stat().st_size / 1024:.1f} KiB)")
    print(f"Saved {svg_path} ({svg_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    build_hero_figure()
