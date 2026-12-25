#!/usr/bin/env python3
"""Formal equal-trial interleaved benchmark & parity harness for ssj-silicon.

Measures both compute-only (serialized `isb; mrs cntvct_el0` / `cntfrq_el0` or `perf_counter_ns`)
and end-to-end wall-clock latency across 15 post-warmup trials for ALL implementations:
  1. dist/ssj_arm64                 (Raw ARM64 4x4 NEON machine code, 16.2 KiB, 0 libc/libm calls)
  2. baselines/c/ssj_c_simd_fast    (Matched 4x4 NEON-intrinsics C, clang -O3 -mcpu=native -ffast-math)
  3. baselines/c/ssj_c_simd         (Matched 4x4 NEON-intrinsics C, clang -O3 -mcpu=native, strict FP64)
  4. baselines/c/ssj_c_fast         (1x4 column-unrolled C, clang -O3 -mcpu=native -ffast-math)
  5. baselines/c/ssj_c              (1x4 column-unrolled C, clang -O3 -mcpu=native, strict FP64)
  6. Official sequence-jacobian     (Numba LLVM JIT, 15 warm solves + cold JIT, both C & A GE IRFs)
  7. baselines/python/ssj_oracle.py (Independent Python NumPy/SciPy + Accelerate BLAS, 15 trials)

Native binaries are interleaved per trial to equalize thermal and frequency drift.
Writes authoritative receipts to data/benchmark_results.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.python.ssj_oracle import load_input, load_output, solve_ssj_python

TRIALS = 15
WARMUP = 3
TENSOR_NAMES = [
    "a_ss",
    "c_ss",
    "D_ss",
    "F_CY",
    "J_Cr",
    "J_Ar",
    "J_CY",
    "J_AY",
    "dY_mon",
    "dA_mon",
    "dY_fisc",
    "dA_fisc",
]


def _sysctl(key: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _compiler_version() -> str:
    try:
        return subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _bench_native_interleaved(
    bins: dict[str, pathlib.Path],
    inp_path: pathlib.Path,
    warmup: int = WARMUP,
    trials: int = TRIALS,
) -> tuple[dict[str, dict], dict[str, object]]:
    """Run equal-trial interleaved benchmarks across all native binaries."""
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        out_paths = {name: td_p / f"{name}.bin" for name in bins}

        # Warmup each binary
        for _ in range(warmup):
            for name, bpath in bins.items():
                subprocess.run([str(bpath), str(inp_path), str(out_paths[name])], check=True, stdout=subprocess.DEVNULL)

        wall_ms = {name: [] for name in bins}
        comp_ms = {name: [] for name in bins}
        ss_ms = {name: [] for name in bins}
        fn_ms = {name: [] for name in bins}
        ge_ms = {name: [] for name in bins}
        last_outs: dict[str, object] = {}

        # Interleaved timed trials (rotate order each round to prevent systematic ordering bias)
        names_list = list(bins.keys())
        for r in range(trials):
            order = names_list[r % len(names_list) :] + names_list[: r % len(names_list)]
            for name in order:
                cmd = [str(bins[name]), str(inp_path), str(out_paths[name])]
                t0 = time.perf_counter()
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
                t1 = time.perf_counter()
                o = load_output(out_paths[name])
                last_outs[name] = o
                freq = float(o.cntfrq_hz)
                wall_ms[name].append((t1 - t0) * 1e3)
                comp_ms[name].append(o.ticks_total * 1e3 / freq)
                ss_ms[name].append(o.ticks_ss * 1e3 / freq)
                fn_ms[name].append(o.ticks_fn * 1e3 / freq)
                ge_ms[name].append(o.ticks_ge * 1e3 / freq)

        results: dict[str, dict] = {}
        for name in bins:
            o = last_outs[name]
            cs = sorted(comp_ms[name])
            results[name] = {
                "trials": trials,
                "interleaved": True,
                "cntfrq_hz": int(o.cntfrq_hz),
                "compute_ms_median": statistics.median(comp_ms[name]),
                "compute_ms_min": cs[0],
                "compute_ms_p90": cs[int(0.9 * (trials - 1))],
                "wall_ms_median": statistics.median(wall_ms[name]),
                "ss_ms_median": statistics.median(ss_ms[name]),
                "fn_ms_median": statistics.median(fn_ms[name]),
                "ge_ms_median": statistics.median(ge_ms[name]),
            }
        return results, last_outs


def _bench_python(inp_path: pathlib.Path, warmup: int = WARMUP, trials: int = TRIALS) -> tuple[dict, object]:
    inp = load_input(inp_path)
    for _ in range(warmup):
        solve_ssj_python(inp)

    comp_ms, ss_ms, fn_ms, ge_ms = [], [], [], []
    last_out = None
    for _ in range(trials):
        o, t = solve_ssj_python(inp)
        last_out = o
        comp_ms.append(t["total_ms"])
        ss_ms.append(t["ss_ms"])
        fn_ms.append(t["fn_ms"])
        ge_ms.append(t["ge_ms"])

    # End-to-end subprocess wall clock (5 trials)
    wall_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        subprocess.run(
            [sys.executable, str(ROOT / "baselines" / "python" / "ssj_oracle.py"), str(inp_path)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        wall_ms.append((time.perf_counter() - t0) * 1e3)

    assert last_out is not None
    cs = sorted(comp_ms)
    return (
        {
            "trials": trials,
            "compute_ms_median": statistics.median(comp_ms),
            "compute_ms_min": cs[0],
            "compute_ms_p90": cs[int(0.9 * (trials - 1))],
            "wall_ms_median": statistics.median(wall_ms),
            "ss_ms_median": statistics.median(ss_ms),
            "fn_ms_median": statistics.median(fn_ms),
            "ge_ms_median": statistics.median(ge_ms),
        },
        last_out,
    )


def _bench_sequence_jacobian(inp_path: pathlib.Path, arm_out_path: pathlib.Path, trials: int = TRIALS) -> dict | None:
    cmd = [
        "uv",
        "run",
        "--offline",
        "--python",
        "3.12",
        "--with",
        "sequence-jacobian",
        "--with",
        "numpy<2",
        "--with",
        "scipy",
        "--with",
        "numba",
        "python",
        str(ROOT / "baselines" / "python" / "sj_package_oracle.py"),
        str(inp_path),
        str(arm_out_path),
        str(trials),
    ]
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        process_wall_ms = (time.perf_counter() - t0) * 1e3
    except (OSError, subprocess.SubprocessError):
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("SJ_JSON:"):
            payload = json.loads(line[len("SJ_JSON:") :])
            payload["uv_script_total_wall_ms"] = process_wall_ms
            return payload
    return None


def _parity_table(a_out, b_out) -> dict[str, dict[str, float | None]]:
    """Compute max_abs, true l_inf relative error (max|a-b|/max(|b|, 1e-15)), and scale-normalized error."""
    res: dict[str, dict[str, float | None]] = {}
    for n in TENSOR_NAMES:
        a = getattr(a_out, n)
        b = getattr(b_out, n)
        max_abs = float(np.max(np.abs(a - b)))
        max_b = float(np.max(np.abs(b)))
        # dA_mon is identically zero in equilibrium (Walras' Law); relative error is undefined
        rel_linf = None if n == "dA_mon" else max_abs / max(max_b, 1e-15)
        norm_rel = max_abs / max(1.0, max_b)
        res[n] = {
            "max_abs": max_abs,
            "rel_linf": rel_linf,
            "norm_rel": norm_rel,
            "ref_max_abs": max_b,
        }
    return res


def _ratio_note(ratio: float) -> str:
    if ratio < 1.0:
        return f"{ratio:.3f}x of ARM64 ({1.0 / ratio:.2f}x faster)"
    return f"{ratio:.2f}x slower"


def _quick_fair_c_receipt(trials: int = 5) -> int:
    """Read-only 5-trial interleaved live Fair-C (-O3 -mcpu=native) vs ARM64 receipt."""
    inp_path = ROOT / "data" / "abrs_hank_input.bin"
    arm_bin = ROOT / "dist" / "ssj_arm64"
    c_simd_bin = ROOT / "baselines" / "c" / "ssj_c_simd"
    native_res, native_outs = _bench_native_interleaved(
        {"arm64_neon": arm_bin, "c_neon4x4_o3": c_simd_bin},
        inp_path,
        warmup=2,
        trials=trials,
    )
    arm_ms = native_res["arm64_neon"]["compute_ms_median"]
    fair_c_ms = native_res["c_neon4x4_o3"]["compute_ms_median"]
    ratio = fair_c_ms / arm_ms
    parity = _parity_table(native_outs["arm64_neon"], native_outs["c_neon4x4_o3"])
    worst_abs = max(v["max_abs"] for v in parity.values())
    worst_rel = max(v["rel_linf"] for v in parity.values() if v["rel_linf"] is not None)
    cpu = _sysctl("machdep.cpu.brand_string")
    summary_tag = f"Fair-C {1.0 / ratio:.2f}x faster" if ratio < 1.0 else f"ARM64 {ratio:.2f}x faster"
    print(
        f"Live Fair-C Receipt ({cpu}, {trials} interleaved trials, -O3 -mcpu=native strict FP64): "
        f"ARM64={arm_ms:.3f} ms, Fair-C={fair_c_ms:.3f} ms, Fair-C/ARM64={ratio:.3f}x "
        f"({summary_tag}), max_abs={worst_abs:.3e}, max_rel_linf={worst_rel:.3e}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark & parity harness for ssj-silicon.")
    parser.add_argument(
        "--quick-fair-c",
        action="store_true",
        help="Run a read-only 5-trial interleaved Fair-C (-O3 -mcpu=native) vs ARM64 receipt without writing JSON.",
    )
    args = parser.parse_args()
    if args.quick_fair_c:
        return _quick_fair_c_receipt(trials=5)

    inp_path = ROOT / "data" / "abrs_hank_input.bin"
    arm_bin = ROOT / "dist" / "ssj_arm64"
    c_1x4_bin = ROOT / "baselines" / "c" / "ssj_c"
    c_1x4_fast_bin = ROOT / "baselines" / "c" / "ssj_c_fast"
    c_simd_bin = ROOT / "baselines" / "c" / "ssj_c_simd"
    c_simd_fast_bin = ROOT / "baselines" / "c" / "ssj_c_simd_fast"

    # Ensure all 4 C binaries are compiled with current compiler flags
    subprocess.run(
        ["clang", "-O3", "-mcpu=native", "-Wall", "-Wextra", "-o", str(c_1x4_bin), str(ROOT / "baselines/c/ssj_c.c"), "-lm"],
        check=True,
    )
    subprocess.run(
        ["clang", "-O3", "-mcpu=native", "-ffast-math", "-Wall", "-Wextra", "-o", str(c_1x4_fast_bin), str(ROOT / "baselines/c/ssj_c.c"), "-lm"],
        check=True,
    )
    subprocess.run(
        ["clang", "-O3", "-mcpu=native", "-Wall", "-Wextra", "-o", str(c_simd_bin), str(ROOT / "baselines/c/ssj_c_simd.c"), "-lm"],
        check=True,
    )
    subprocess.run(
        ["clang", "-O3", "-mcpu=native", "-ffast-math", "-Wall", "-Wextra", "-o", str(c_simd_fast_bin), str(ROOT / "baselines/c/ssj_c_simd.c"), "-lm"],
        check=True,
    )

    native_bins = {
        "arm64_neon": arm_bin,
        "c_neon4x4_fastmath": c_simd_fast_bin,
        "c_neon4x4_o3": c_simd_bin,
        "c_1x4_fastmath": c_1x4_fast_bin,
        "c_1x4_o3": c_1x4_bin,
    }
    native_res, native_outs = _bench_native_interleaved(native_bins, inp_path, warmup=WARMUP, trials=TRIALS)
    py_res, py_out = _bench_python(inp_path, warmup=WARMUP, trials=TRIALS)

    with tempfile.TemporaryDirectory() as td:
        arm_out_tmp = pathlib.Path(td) / "arm_out.bin"
        subprocess.run([str(arm_bin), str(inp_path), str(arm_out_tmp)], check=True, stdout=subprocess.DEVNULL)
        sj_res = _bench_sequence_jacobian(inp_path, arm_out_tmp, trials=TRIALS)

    arm_out = native_outs["arm64_neon"]
    c_simd_out = native_outs["c_neon4x4_o3"]
    c_simd_fast_out = native_outs["c_neon4x4_fastmath"]
    c_1x4_out = native_outs["c_1x4_o3"]

    parity_vs_c_simd = _parity_table(arm_out, c_simd_out)
    parity_vs_c_simd_fast = _parity_table(arm_out, c_simd_fast_out)
    parity_vs_c_1x4 = _parity_table(arm_out, c_1x4_out)
    parity_vs_py = _parity_table(arm_out, py_out)

    worst_abs_c_simd = max(v["max_abs"] for v in parity_vs_c_simd.values())
    worst_rel_linf_c_simd = max(v["rel_linf"] for v in parity_vs_c_simd.values() if v["rel_linf"] is not None)
    worst_abs_c_simd_fast = max(v["max_abs"] for v in parity_vs_c_simd_fast.values())
    worst_abs_c_1x4 = max(v["max_abs"] for v in parity_vs_c_1x4.values())
    worst_abs_py = max(v["max_abs"] for v in parity_vs_py.values())
    worst_rel_linf_py = max(v["rel_linf"] for v in parity_vs_py.values() if v["rel_linf"] is not None)
    worst_norm_rel_py = max(v["norm_rel"] for v in parity_vs_py.values())

    # Count NEON opcodes via otool
    dis = subprocess.check_output(["otool", "-tvj", str(arm_bin)], text=True)
    neon_lines = [ln for ln in dis.splitlines() if (".2d" in ln or ".16b" in ln)]
    instr_lines = [ln for ln in dis.splitlines() if ln.startswith("00000001")]

    # Economic & full-horizon Walras checks
    inp = load_input(inp_path)
    dB_fisc = 0.01 * (0.8 ** np.arange(inp.T))
    walras_mon_all = float(np.max(np.abs(arm_out.dA_mon)))
    walras_mon_argmax = int(np.argmax(np.abs(arm_out.dA_mon)))
    walras_fisc_all = float(np.max(np.abs(arm_out.dA_fisc - dB_fisc)))
    walras_fisc_argmax = int(np.argmax(np.abs(arm_out.dA_fisc - dB_fisc)))
    walras_mon_100 = float(np.max(np.abs(arm_out.dA_mon[:100])))
    walras_fisc_100 = float(np.max(np.abs(arm_out.dA_fisc[:100] - dB_fisc[:100])))

    # Constrained household share (a' == a_min) vs stationary mass at lowest current asset point (a == a_min)
    constrained_policy_share = float(np.sum(arm_out.D_ss[arm_out.a_ss <= inp.a_grid[0]]))
    zero_current_asset_mass = float(np.sum(arm_out.D_ss[:, 0]))

    # Fake-News GEMM FLOPs: 4 * (T-1) * T * N * 2 (divided by total Stage-2 time = Stage-2 effective rate)
    fn_gemm_flops = 4 * (inp.T - 1) * inp.T * (inp.n_e * inp.n_a) * 2
    arm_ms = native_res["arm64_neon"]["compute_ms_median"]
    stage2_effective_gflops_arm = fn_gemm_flops / (native_res["arm64_neon"]["fn_ms_median"] * 1e6)

    parity_class = (
        "A"
        if (
            worst_abs_c_simd < 1e-13
            and worst_abs_c_1x4 < 1e-13
            and worst_abs_py < 1e-10
            and worst_rel_linf_py < 1e-9
        )
        else "B"
    )

    summary = {
        "hardware": {
            "cpu": _sysctl("machdep.cpu.brand_string"),
            "ncpu": _sysctl("hw.ncpu"),
            "os": platform.platform(),
            "compiler": _compiler_version(),
        },
        "methodology": {
            "trials_per_implementation": TRIALS,
            "warmup_runs": WARMUP,
            "native_trials_interleaved": True,
            "timer_note": (
                "All native binaries serialize timing with `isb; mrs cntvct_el0` and divide by `cntfrq_el0`. "
                "dist/ssj_arm64 declares LC_BUILD_VERSION macOS 14.0 (XNU exposes legacy 24 MHz counter scale), "
                "while Clang-compiled binaries target the host SDK (1 GHz ARMv8.6 counter). Both convert to physical "
                "milliseconds identically via `ticks * 1e3 / cntfrq_hz`."
            ),
        },
        "binary": {
            "path": "dist/ssj_arm64",
            "bytes": arm_bin.stat().st_size,
            "instruction_count": len(instr_lines),
            "neon_vector_instruction_count": len(neon_lines),
        },
        "economics": {
            "model_label": "ABRS-style Log-Utility Fixed-Income Rigid-Price 1-Asset HANK Specialization",
            "A_ss": arm_out.A_ss,
            "B_ss": inp.B_ss,
            "asset_market_residual_abs": abs(arm_out.A_ss - inp.B_ss),
            "C_ss": arm_out.C_ss,
            "walras_ss": arm_out.C_ss - 1.0,
            "egm_iters": arm_out.egm_iters,
            "dist_iters": arm_out.dist_iters,
            "mpc_impact": arm_out.mpc_impact,
            "constrained_policy_share": constrained_policy_share,
            "zero_current_asset_mass": zero_current_asset_mass,
            "J_Cr_0_0": float(arm_out.J_Cr[0, 0]),
            "J_CY_10_10": float(arm_out.J_CY[10, 10]),
            "dY_mon_0": arm_out.dY_mon_0,
            "dY_fisc_0": arm_out.dY_fisc_0,
            "fiscal_impact_multiplier": arm_out.dY_fisc_0 / 0.01,
            "walras_ge_mon_max_all_200": walras_mon_all,
            "walras_ge_mon_argmax": walras_mon_argmax,
            "walras_ge_fisc_max_all_200": walras_fisc_all,
            "walras_ge_fisc_argmax": walras_fisc_argmax,
            "walras_ge_mon_max_0_99": walras_mon_100,
            "walras_ge_fisc_max_0_99": walras_fisc_100,
        },
        "benchmarks": {
            "arm64_neon": native_res["arm64_neon"],
            "c_neon4x4_fastmath": native_res["c_neon4x4_fastmath"],
            "c_neon4x4_o3": native_res["c_neon4x4_o3"],
            "c_1x4_fastmath": native_res["c_1x4_fastmath"],
            "c_1x4_o3": native_res["c_1x4_o3"],
            "sequence_jacobian_numba": sj_res,
            "python_numpy": py_res,
            "fn_gemm_flops": fn_gemm_flops,
            "arm64_stage2_effective_gflops": stage2_effective_gflops_arm,
            "speedup_compute_vs_c_neon4x4_fastmath": native_res["c_neon4x4_fastmath"]["compute_ms_median"] / arm_ms,
            "speedup_compute_vs_c_neon4x4_o3": native_res["c_neon4x4_o3"]["compute_ms_median"] / arm_ms,
            "speedup_compute_vs_c_1x4_fastmath": native_res["c_1x4_fastmath"]["compute_ms_median"] / arm_ms,
            "speedup_compute_vs_c_1x4_o3": native_res["c_1x4_o3"]["compute_ms_median"] / arm_ms,
            "speedup_fn_vs_c_1x4_o3": native_res["c_1x4_o3"]["fn_ms_median"] / native_res["arm64_neon"]["fn_ms_median"],
            "speedup_compute_vs_python": py_res["compute_ms_median"] / arm_ms,
            "speedup_wall_vs_python": py_res["wall_ms_median"] / native_res["arm64_neon"]["wall_ms_median"],
            "speedup_compute_vs_sj_warm": (
                sj_res["warm_compute_ms_median"] / arm_ms
                if sj_res and sj_res.get("warm_compute_ms_median")
                else None
            ),
        },
        "parity": {
            "parity_class": parity_class,
            "criteria": "max_abs < 1e-13 vs strict -O3 C (4x4 NEON & 1x4), max_abs < 1e-10 & rel_linf < 1e-9 vs Python NumPy (non-zero tensors)",
            "worst_abs_vs_c_neon4x4_o3": worst_abs_c_simd,
            "worst_rel_linf_vs_c_neon4x4_o3": worst_rel_linf_c_simd,
            "worst_abs_vs_c_neon4x4_fastmath": worst_abs_c_simd_fast,
            "worst_abs_vs_c_1x4_o3": worst_abs_c_1x4,
            "worst_abs_vs_python": worst_abs_py,
            "worst_rel_linf_vs_python": worst_rel_linf_py,
            "worst_norm_rel_vs_python": worst_norm_rel_py,
            "vs_c_neon4x4_o3": parity_vs_c_simd,
            "vs_c_neon4x4_fastmath": parity_vs_c_simd_fast,
            "vs_c_1x4_o3": parity_vs_c_1x4,
            "vs_python": parity_vs_py,
        },
        "plot_series": {
            "horizons": list(range(41)),
            "J_CY_s0": arm_out.J_CY[:41, 0].tolist(),
            "J_CY_s5": arm_out.J_CY[:41, 5].tolist(),
            "J_CY_s10": arm_out.J_CY[:41, 10].tolist(),
            "J_CY_s20": arm_out.J_CY[:41, 20].tolist(),
            "dY_mon_40": arm_out.dY_mon[:41].tolist(),
            "dY_fisc_40": arm_out.dY_fisc[:41].tolist(),
        },
    }

    out_json = ROOT / "data" / "benchmark_results.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    b = summary["benchmarks"]
    e = summary["economics"]
    print(f"Wrote {out_json} (CPU: {summary['hardware']['cpu']}, {TRIALS} interleaved trials)")
    print(f"Binary: {summary['binary']['bytes']} B, {summary['binary']['instruction_count']} instrs, {summary['binary']['neon_vector_instruction_count']} NEON")
    print(f"Constrained policy (a'==a_min): {e['constrained_policy_share']*100:.2f}% | Mass at a==a_min: {e['zero_current_asset_mass']*100:.2f}%")
    print(f"Full-horizon Walras (t<200): mon={e['walras_ge_mon_max_all_200']:.3e} (t={e['walras_ge_mon_argmax']}), fisc={e['walras_ge_fisc_max_all_200']:.3e} (t={e['walras_ge_fisc_argmax']})")
    print(f"ARM64 4x4 NEON       : {b['arm64_neon']['compute_ms_median']:.3f} ms compute | {b['arm64_neon']['wall_ms_median']:.3f} ms wall (FN={b['arm64_neon']['fn_ms_median']:.3f} ms, Stage-2 eff={b['arm64_stage2_effective_gflops']:.1f} GFLOP/s)")
    print(f"Fair NEON-C fast-math: {b['c_neon4x4_fastmath']['compute_ms_median']:.3f} ms compute ({_ratio_note(b['speedup_compute_vs_c_neon4x4_fastmath'])}, FN={b['c_neon4x4_fastmath']['fn_ms_median']:.3f} ms)")
    print(f"Fair NEON-C strict O3: {b['c_neon4x4_o3']['compute_ms_median']:.3f} ms compute ({_ratio_note(b['speedup_compute_vs_c_neon4x4_o3'])}, FN={b['c_neon4x4_o3']['fn_ms_median']:.3f} ms)")
    print(f"1x4 C fast-math      : {b['c_1x4_fastmath']['compute_ms_median']:.3f} ms compute ({_ratio_note(b['speedup_compute_vs_c_1x4_fastmath'])}, FN={b['c_1x4_fastmath']['fn_ms_median']:.3f} ms)")
    print(f"1x4 C strict O3      : {b['c_1x4_o3']['compute_ms_median']:.3f} ms compute ({_ratio_note(b['speedup_compute_vs_c_1x4_o3'])}, FN={b['c_1x4_o3']['fn_ms_median']:.3f} ms)")
    if sj_res:
        print(f"SJ (Numba, 15 warm)  : {sj_res['warm_compute_ms_median']:.3f} ms warm | {sj_res['cold_ms']:.1f} ms cold ({_ratio_note(b['speedup_compute_vs_sj_warm'])} warm)")
    print(f"Python NumPy (15)    : {b['python_numpy']['compute_ms_median']:.3f} ms compute | {b['python_numpy']['wall_ms_median']:.3f} ms wall ({_ratio_note(b['speedup_compute_vs_python'])})")
    print(
        f"Parity Class {summary['parity']['parity_class']}: "
        f"max_abs_vs_4x4C={worst_abs_c_simd:.3e}, max_abs_vs_1x4C={worst_abs_c_1x4:.3e}, "
        f"max_abs_vs_py={worst_abs_py:.3e}, worst_rel_linf_vs_py={worst_rel_linf_py:.3e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
