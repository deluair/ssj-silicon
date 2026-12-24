#!/usr/bin/env python3
"""Generate publication-grade 2-panel dark/editorial figure `assets/ssj_benchmark.png`.

Left panel:  Columns of the 1-Asset HANK Consumption Sequence-Space Jacobian J^{C,Y}_{t,s}
             for anticipated income/transfer news shocks at s = 0, 5, 10, 20 quarters
             (reproducing ABRS 2021 Econometrica Figure 1 directly from dist/ssj_arm64).
Right panel: Fake-News Jacobian & Full-Pipeline Throughput Comparison
             (Raw ARM64 NEON vs clang -O3 -mcpu=native vs sequence-jacobian Numba vs Python NumPy).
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), dpi=220, facecolor=bg)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.82, bottom=0.15, wspace=0.26)

    for ax in (ax1, ax2):
        ax.set_facecolor(panel_bg)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, color=grid_col, linestyle="--", linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)

    # ---------- LEFT PANEL: Columns of HANK Consumption Sequence-Space Jacobian J^{C,Y}_{t,s} ----------
    t = np.array(ps["horizons"])
    series = [
        ("s = 0 (unanticipated)", np.array(ps["J_CY_s0"]), "#58A6FF", "o"),
        ("s = 5 quarters ahead", np.array(ps["J_CY_s5"]), "#3FB950", "s"),
        ("s = 10 quarters ahead", np.array(ps["J_CY_s10"]), "#F0B429", "^"),
        ("s = 20 quarters ahead", np.array(ps["J_CY_s20"]), "#F778BA", "D"),
    ]
    for label, y, col, mk in series:
        ax1.plot(t, y, color=col, linewidth=2.2, label=label, zorder=3)
        # Mark peak at t = s
        s_idx = int(label.split("=")[1].split()[0])
        ax1.scatter([s_idx], [y[s_idx]], color=col, s=48, zorder=5, edgecolor=bg, linewidth=1.0, marker=mk)

    ax1.annotate(
        f"Impact MPC = {econ['mpc_impact']:.3f}\n({econ['hand_to_mouth_share']*100:.1f}% constrained)",
        xy=(0, ps["J_CY_s0"][0]),
        xytext=(5.5, 0.355),
        fontsize=8.8,
        color="#58A6FF",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#58A6FF", "lw": 1.1},
    )
    ax1.annotate(
        "Anticipatory\nbuildup (t < s)",
        xy=(16.0, ps["J_CY_s20"][16]),
        xytext=(15.0, 0.115),
        ha="center",
        fontsize=8.3,
        color="#F778BA",
        arrowprops={"arrowstyle": "->", "color": "#F778BA", "lw": 1.0},
    )

    ax1.set_title(
        "HANK Consumption Jacobian  $J^{C,Y}_{t,s}$  (ABRS 2021)",
        fontsize=11.5,
        fontweight="bold",
        color="#F0F6FC",
        pad=11,
        loc="left",
    )
    ax1.set_xlabel("Response Horizon $t$ (quarters)", fontsize=9.8, color="#C8D1DC", labelpad=7)
    ax1.set_ylabel(r"Consumption Response $\partial C_t / \partial Y_s$", fontsize=9.8, color="#C8D1DC", labelpad=7)
    ax1.set_xlim(-0.8, 40.5)
    ax1.set_ylim(-0.01, 0.40)
    ax1.legend(
        loc="upper right",
        frameon=True,
        facecolor="#0D1117",
        edgecolor="#303846",
        fontsize=8.3,
        labelcolor="#E6EDF3",
    )

    # ---------- RIGHT PANEL: Compute-Only Throughput (Fake-News + Full Pipeline) ----------
    arm_ms = bm["arm64_neon"]["compute_ms_median"]
    c_ms = bm["c_o3_native"]["compute_ms_median"]
    py_ms = bm["python_numpy"]["compute_ms_median"]
    sj = bm.get("sequence_jacobian_numba")
    has_sj = sj is not None and sj.get("warm_compute_ms_median") is not None

    labels = ["Raw ARM64 NEON\n(16.2 KiB, 0 libc)"]
    times_ms = [arm_ms]
    colors = ["#3FB950"]
    subnotes = [f"1.00x (baseline)\nFN={bm['arm64_neon']['fn_ms_median']:.1f} ms"]

    labels.append("Matched C baseline\n(clang -O3 -mcpu=native)")
    times_ms.append(c_ms)
    colors.append("#58A6FF")
    subnotes.append(f"{c_ms/arm_ms:.2f}x slower\nFN={bm['c_o3_native']['fn_ms_median']:.1f} ms")

    if has_sj:
        sj_ms = sj["warm_compute_ms_median"]
        labels.append("sequence-jacobian\n(Numba JIT, warm)")
        times_ms.append(sj_ms)
        colors.append("#F0B429")
        subnotes.append(f"{sj_ms/arm_ms:.2f}x slower\n(cold {sj['cold_ms']:.0f} ms)")

    labels.append("Python NumPy/SciPy\n(+ Accelerate BLAS)")
    times_ms.append(py_ms)
    colors.append("#F778BA")
    subnotes.append(f"{py_ms/arm_ms:.2f}x slower\n(wall {bm['python_numpy']['wall_ms_median']:.0f} ms)")

    # Throughput = full 4-Jacobian + HANK GE solves per second (1000 / ms)
    throughputs = [1000.0 / ms for ms in times_ms]
    y_pos = np.arange(len(labels))

    bars = ax2.barh(y_pos, throughputs, height=0.56, color=colors, edgecolor="#0D1117", linewidth=1.0, zorder=3)
    ax2.invert_yaxis()
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9.0, color="#E6EDF3")

    max_tp = max(throughputs)
    ax2.set_xlim(0, max_tp * 1.38)
    for bar, tp, ms, note in zip(bars, throughputs, times_ms, subnotes):
        ax2.text(
            tp + max_tp * 0.025,
            bar.get_y() + bar.get_height() / 2.0,
            f"{tp:.1f} solves/s  ({ms:.2f} ms)\n{note.splitlines()[0]}",
            va="center",
            ha="left",
            fontsize=8.4,
            color="#E6EDF3",
            fontweight="bold" if tp == max_tp else "normal",
        )

    ax2.set_title(
        f"Full SS + 4×(200×200) Fake-News + GE Throughput ({hw['cpu']})",
        fontsize=11.0,
        fontweight="bold",
        color="#F0F6FC",
        pad=11,
        loc="left",
    )
    ax2.set_xlabel("Full HANK Pipeline Solves per Second (compute-only, higher is faster)", fontsize=9.4, color="#C8D1DC", labelpad=7)

    # Super-title & subtitle
    fig.suptitle(
        "ssj-silicon: Auclert-Bardoczy-Rognlie-Straub (2021) Sequence-Space Jacobians in Raw ARM64 NEON",
        fontsize=13.2,
        fontweight="bold",
        color="#FFFFFF",
        y=0.955,
    )
    fig.text(
        0.5,
        0.892,
        f"Published ABRS (2021, Econometrica) 1-Asset HANK calibration  |  n_a=128, n_e=7, T=200  |  "
        f"Parity Class {data['parity']['parity_class']} (max |err| vs C = {data['parity']['worst_abs_vs_c']:.2e}, "
        f"vs Python = {data['parity']['worst_abs_vs_python']:.2e})  |  {data['binary']['neon_vector_instruction_count']} NEON opcodes",
        ha="center",
        fontsize=8.6,
        color="#8B949E",
    )

    out_png = ROOT / "assets" / "ssj_benchmark.png"
    fig.savefig(out_png, dpi=220, facecolor=bg)
    plt.close(fig)
    print(f"Wrote {out_png} ({out_png.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
