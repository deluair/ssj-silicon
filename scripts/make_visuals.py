#!/usr/bin/env python3
"""Generate publication-grade 2-panel dark/editorial figure `assets/ssj_benchmark.png`.

Left panel:  Columns of the Consumption Sequence-Space Jacobian J^{C,Y}_{t,s}
             for anticipated income/transfer news shocks at s = 0, 5, 10, 20 quarters
             in this ABRS-style log-utility, fixed-income, rigid-price 1-Asset HANK
             specialization (computed directly by dist/ssj_arm64).
Right panel: Equal-trial (15 post-warmup runs) full-pipeline throughput comparison across
             Raw ARM64 4x4 NEON, matched 4x4 NEON-intrinsics C (-ffast-math & strict -O3),
             1x4 C (-ffast-math & strict -O3), sequence-jacobian Numba (warm), and Python NumPy.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-ssj-silicon")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> int:
    data = json.loads((ROOT / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
    ps = data["plot_series"]
    bm = data["benchmarks"]
    econ = data["economics"]
    hw = data["hardware"]
    trials = data["methodology"]["trials_per_implementation"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#303846",
            "axes.linewidth": 0.9,
            "xtick.color": "#C8D1DC",
            "ytick.color": "#C8D1DC",
            "text.color": "#E6EDF3",
        }
    )

    bg = "#0D1117"
    panel_bg = "#131922"
    grid_col = "#222B38"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2), dpi=220, facecolor=bg)
    fig.subplots_adjust(left=0.06, right=0.975, top=0.815, bottom=0.14, wspace=0.33)

    for ax in (ax1, ax2):
        ax.set_facecolor(panel_bg)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, color=grid_col, linestyle="--", linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)

    # ---------- LEFT PANEL: Consumption Sequence-Space Jacobian J^{C,Y}_{t,s} ----------
    t = np.array(ps["horizons"])
    series = [
        ("s = 0 (unanticipated)", np.array(ps["J_CY_s0"]), "#58A6FF", "o"),
        ("s = 5 quarters ahead", np.array(ps["J_CY_s5"]), "#3FB950", "s"),
        ("s = 10 quarters ahead", np.array(ps["J_CY_s10"]), "#F0B429", "^"),
        ("s = 20 quarters ahead", np.array(ps["J_CY_s20"]), "#F778BA", "D"),
    ]
    for label, y, col, mk in series:
        ax1.plot(t, y, color=col, linewidth=2.2, label=label, zorder=3)
        s_idx = int(label.split("=")[1].split()[0])
        ax1.scatter([s_idx], [y[s_idx]], color=col, s=48, zorder=5, edgecolor=bg, linewidth=1.0, marker=mk)

    constrained_pct = econ["constrained_policy_share"] * 100.0
    ax1.annotate(
        f"Impact MPC = {econ['mpc_impact']:.3f}\n({constrained_pct:.2f}% constrained, a' = a_min)",
        xy=(0, ps["J_CY_s0"][0]),
        xytext=(5.2, 0.352),
        fontsize=8.5,
        color="#58A6FF",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#58A6FF", "lw": 1.1},
    )
    ax1.annotate(
        "Anticipatory\nbuildup (t < s)",
        xy=(16.0, ps["J_CY_s20"][16]),
        xytext=(14.5, 0.12),
        ha="center",
        fontsize=8.3,
        color="#F778BA",
        arrowprops={"arrowstyle": "->", "color": "#F778BA", "lw": 1.0},
    )

    ax1.set_title(
        "Consumption Jacobian  $J^{C,Y}_{t,s}$  (ABRS-Style Log-Utility HANK)",
        fontsize=10.8,
        fontweight="bold",
        color="#F0F6FC",
        pad=11,
        loc="left",
    )
    ax1.set_xlabel("Response Horizon $t$ (quarters)", fontsize=9.6, color="#C8D1DC", labelpad=7)
    ax1.set_ylabel(r"Consumption Response $\partial C_t / \partial Y_s$", fontsize=9.6, color="#C8D1DC", labelpad=7)
    ax1.set_xlim(-0.8, 40.5)
    ax1.set_ylim(-0.01, 0.405)
    ax1.legend(
        loc="upper right",
        frameon=True,
        facecolor="#0D1117",
        edgecolor="#303846",
        fontsize=8.2,
        labelcolor="#E6EDF3",
    )

    # ---------- RIGHT PANEL: Compute-Only Throughput (All 7 Implementations, 15 Trials) ----------
    arm_ms = bm["arm64_neon"]["compute_ms_median"]
    c4f_ms = bm["c_neon4x4_fastmath"]["compute_ms_median"]
    c4_ms = bm["c_neon4x4_o3"]["compute_ms_median"]
    c1f_ms = bm["c_1x4_fastmath"]["compute_ms_median"]
    c1_ms = bm["c_1x4_o3"]["compute_ms_median"]
    py_ms = bm["python_numpy"]["compute_ms_median"]
    sj = bm.get("sequence_jacobian_numba")
    has_sj = sj is not None and sj.get("warm_compute_ms_median") is not None

    def _cmp_note(ms: float) -> str:
        ratio = ms / arm_ms
        if ratio < 0.995:
            return f"{ratio:.2f}× of ARM64 ({1.0 / ratio:.2f}× faster)"
        if ratio <= 1.005:
            return f"{ratio:.2f}× (parity)"
        return f"{ratio:.2f}× slower than ARM64"

    rows = [
        (
            "Raw ARM64 4×4 NEON\n(16.2 KiB, 0 libc calls)",
            arm_ms,
            "#3FB950",
            "1.00× ARM64 baseline",
        ),
        (
            "Fair NEON-C (-ffast-math)\n(full-pipeline + 4×4 GEMM)",
            c4f_ms,
            "#56D364",
            _cmp_note(c4f_ms),
        ),
        (
            "Fair NEON-C (strict -O3)\n(full-pipeline + 4×4 GEMM)",
            c4_ms,
            "#58A6FF",
            _cmp_note(c4_ms),
        ),
        (
            "1×4 C (-ffast-math)\n(clang auto-vec)",
            c1f_ms,
            "#79C0FF",
            _cmp_note(c1f_ms),
        ),
    ]
    if has_sj:
        sj_ms = sj["warm_compute_ms_median"]
        rows.append(
            (
                "sequence-jacobian\n(Numba JIT, warm)",
                sj_ms,
                "#F0B429",
                f"{sj_ms / arm_ms:.2f}× slower (cold {sj['cold_ms']:.0f} ms)",
            )
        )
    rows.extend(
        [
            (
                "Python NumPy/SciPy\n(+ Accelerate BLAS)",
                py_ms,
                "#F778BA",
                _cmp_note(py_ms),
            ),
            (
                "1×4 C (strict -O3)\n(no reassociation)",
                c1_ms,
                "#D2A8FF",
                _cmp_note(c1_ms),
            ),
        ]
    )

    # Sort fastest to slowest (highest throughput at top)
    rows.sort(key=lambda r: r[1])

    labels = [r[0] for r in rows]
    times_ms = [r[1] for r in rows]
    colors = [r[2] for r in rows]
    notes = [r[3] for r in rows]
    throughputs = [1000.0 / ms for ms in times_ms]
    y_pos = np.arange(len(labels))

    bars = ax2.barh(y_pos, throughputs, height=0.62, color=colors, edgecolor="#0D1117", linewidth=1.0, zorder=3)
    ax2.invert_yaxis()
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.3, color="#E6EDF3")

    max_tp = max(throughputs)
    ax2.set_xlim(0, max_tp * 1.68)
    for bar, tp, ms, note in zip(bars, throughputs, times_ms, notes):
        ax2.text(
            tp + max_tp * 0.022,
            bar.get_y() + bar.get_height() / 2.0,
            f"{tp:.1f} solves/s  ({ms:.2f} ms)\n{note}",
            va="center",
            ha="left",
            fontsize=7.8,
            color="#E6EDF3",
            fontweight="bold" if tp == max_tp else "normal",
        )

    ax2.set_title(
        f"Full SS + 4×(200×200) Fake-News + GE ({hw['cpu']}, {trials} trials)",
        fontsize=9.9,
        fontweight="bold",
        color="#F0F6FC",
        pad=11,
        loc="left",
    )
    ax2.set_xlabel("Full HANK Pipeline Solves per Second (compute-only, higher is faster)", fontsize=9.2, color="#C8D1DC", labelpad=7)

    # Super-title & subtitle
    fig.suptitle(
        "ssj-silicon: ABRS-Style Sequence-Space Jacobians & 1-Asset HANK GE in Raw ARM64 NEON",
        fontsize=12.8,
        fontweight="bold",
        color="#FFFFFF",
        y=0.955,
    )
    fig.text(
        0.5,
        0.892,
        f"Log-utility fixed-income rigid-price specialization (B=1.4, σ=1, n_a=128, n_e=7, T=200)  |  "
        f"Parity Class {data['parity']['parity_class']} (max |err| vs Fair NEON-C = {data['parity']['worst_abs_vs_c_neon4x4_o3']:.2e}, "
        f"vs Python = {data['parity']['worst_abs_vs_python']:.2e})  |  {data['binary']['neon_vector_instruction_count']} NEON ops",
        ha="center",
        fontsize=8.3,
        color="#8B949E",
    )

    out_png = ROOT / "assets" / "ssj_benchmark.png"
    fig.savefig(out_png, dpi=220, facecolor=bg)
    plt.close(fig)
    print(f"Wrote {out_png} ({out_png.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
