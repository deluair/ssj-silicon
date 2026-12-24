#!/usr/bin/env python3
"""Formal multi-trial benchmark & parity harness for ssj-silicon.

Measures both compute-only (internal cntvct_el0/cntfrq_el0 or perf_counter_ns) and
end-to-end wall-clock latency across:
  1. dist/ssj_arm64                 (Raw ARM64 + 128-bit NEON machine code, 0 libc/libm)
  2. baselines/c/ssj_c              (Matched algorithm, clang -O3 -mcpu=native, strict FP64)
  3. baselines/python/ssj_oracle.py (Independent Python NumPy/SciPy + Accelerate BLAS)
  4. Official sequence-jacobian     (Numba LLVM JIT warm & cold, if cached in uv)

Writes authoritative results to data/benchmark_results.json.
"""

from __future__ import annotations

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


def _sysctl(key: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _bench_binary(cmd_bin: pathlib.Path, inp_path: pathlib.Path, warmup: int = 3, trials: int = 15) -> dict:
    with tempfile.TemporaryDirectory() as td:
        out_path = pathlib.Path(td) / "out.bin"
        cmd = [str(cmd_bin), str(inp_path), str(out_path)]
        for _ in range(warmup):
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

        wall_ms, comp_ms, ss_ms, fn_ms, ge_ms = [], [], [], [], []
        last_out = None
        for _ in range(trials):
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            t1 = time.perf_counter()
            o = load_output(out_path)
            last_out = o
            freq = float(o.cntfrq_hz)
            wall_ms.append((t1 - t0) * 1e3)
            comp_ms.append(o.ticks_total * 1e3 / freq)
            ss_ms.append(o.ticks_ss * 1e3 / freq)
            fn_ms.append(o.ticks_fn * 1e3 / freq)
            ge_ms.append(o.ticks_ge * 1e3 / freq)

        assert last_out is not None
        return {
            "trials": trials,
            "cntfrq_hz": int(last_out.cntfrq_hz),
            "compute_ms_median": statistics.median(comp_ms),
            "compute_ms_min": min(comp_ms),
            "compute_ms_p90": sorted(comp_ms)[int(0.9 * (trials - 1))],
            "wall_ms_median": statistics.median(wall_ms),
            "ss_ms_median": statistics.median(ss_ms),
            "fn_ms_median": statistics.median(fn_ms),
            "ge_ms_median": statistics.median(ge_ms),
            "output": last_out,
        }


def _bench_python(inp_path: pathlib.Path, warmup: int = 1, trials: int = 7) -> dict:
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

    # End-to-end subprocess wall clock (3 trials)
    wall_ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        subprocess.run(
            [sys.executable, str(ROOT / "baselines" / "python" / "ssj_oracle.py"), str(inp_path)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        wall_ms.append((time.perf_counter() - t0) * 1e3)

    assert last_out is not None
    return {
        "trials": trials,
        "compute_ms_median": statistics.median(comp_ms),
        "compute_ms_min": min(comp_ms),
        "wall_ms_median": statistics.median(wall_ms),
        "ss_ms_median": statistics.median(ss_ms),
        "fn_ms_median": statistics.median(fn_ms),
        "ge_ms_median": statistics.median(ge_ms),
        "output": last_out,
    }


def _bench_sequence_jacobian(inp_path: pathlib.Path, arm_out_path: pathlib.Path) -> dict | None:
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
    ]
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        wall = (time.perf_counter() - t0) * 1e3
    except (OSError, subprocess.SubprocessError):
        return None
    cold_ms = warm_ms = worst_abs = None
    dY_mon_err = dY_fisc_err = a_ss_err = None
    for line in proc.stdout.splitlines():
        if "cold (with Numba JIT):" in line:
            cold_ms = float(line.split(":")[1].strip().split()[0])
        elif "warm median (Numba):" in line:
            warm_ms = float(line.split(":")[1].strip().split()[0])
        elif "WORST_ABS =" in line:
            worst_abs = float(line.split("=")[1].strip())
        elif "a_ss" in line and "max_abs=" in line:
            a_ss_err = float(line.split("max_abs=")[1].split(",")[0])
        elif "dY_mon" in line and "max_abs=" in line:
            dY_mon_err = float(line.split("max_abs=")[1].split(",")[0])
        elif "dY_fisc" in line and "max_abs=" in line:
            dY_fisc_err = float(line.split("max_abs=")[1].split(",")[0])
    return {
        "cold_ms": cold_ms,
        "warm_compute_ms_median": warm_ms,
        "end_to_end_script_wall_ms": wall,
        "a_ss_max_abs": a_ss_err,
        "dY_mon_max_abs": dY_mon_err,
        "dY_fisc_max_abs": dY_fisc_err,
        "jacobian_worst_abs_vs_sj": worst_abs,
    }


def _parity_table(a_out, b_out) -> dict[str, dict[str, float]]:
    names = ["a_ss", "c_ss", "D_ss", "F_CY", "J_Cr", "J_Ar", "J_CY", "J_AY", "dY_mon", "dA_mon", "dY_fisc", "dA_fisc"]
    res = {}
    for n in names:
        a = getattr(a_out, n)
        b = getattr(b_out, n)
        max_abs = float(np.max(np.abs(a - b)))
        denom = max(1.0, float(np.max(np.abs(b))))
        res[n] = {"max_abs": max_abs, "max_rel": max_abs / denom}
    return res


def main() -> int:
    inp_path = ROOT / "data" / "abrs_hank_input.bin"
    arm_bin = ROOT / "dist" / "ssj_arm64"
    c_bin = ROOT / "baselines" / "c" / "ssj_c"

    arm_res = _bench_binary(arm_bin, inp_path, warmup=3, trials=15)
    c_res = _bench_binary(c_bin, inp_path, warmup=3, trials=15)
    py_res = _bench_python(inp_path, warmup=1, trials=7)

    # Optional C -ffast-math reference (for honest Scope/Limitations comparison)
    c_fast_ms = None
    with tempfile.TemporaryDirectory() as td:
        cf_bin = pathlib.Path(td) / "ssj_c_fast"
        subprocess.run(
            ["clang", "-O3", "-mcpu=native", "-ffast-math", "-o", str(cf_bin), str(ROOT / "baselines/c/ssj_c.c"), "-lm"],
            check=True,
        )
        cf_res = _bench_binary(cf_bin, inp_path, warmup=2, trials=9)
        c_fast_ms = {
            "compute_ms_median": cf_res["compute_ms_median"],
            "fn_ms_median": cf_res["fn_ms_median"],
            "wall_ms_median": cf_res["wall_ms_median"],
        }

        arm_out_tmp = pathlib.Path(td) / "arm_out.bin"
        subprocess.run([str(arm_bin), str(inp_path), str(arm_out_tmp)], check=True, stdout=subprocess.DEVNULL)
        sj_res = _bench_sequence_jacobian(inp_path, arm_out_tmp)

    arm_out = arm_res.pop("output")
    c_out = c_res.pop("output")
    py_out = py_res.pop("output")

    parity_vs_c = _parity_table(arm_out, c_out)
    parity_vs_py = _parity_table(arm_out, py_out)

    worst_abs_c = max(v["max_abs"] for v in parity_vs_c.values())
    worst_rel_c = max(v["max_rel"] for v in parity_vs_c.values())
    worst_abs_py = max(v["max_abs"] for v in parity_vs_py.values())
    worst_rel_py = max(v["max_rel"] for v in parity_vs_py.values())

    # Count NEON opcodes via otool
    dis = subprocess.check_output(["otool", "-tvj", str(arm_bin)], text=True)
    neon_lines = [ln for ln in dis.splitlines() if (".2d" in ln or ".16b" in ln)]
    instr_lines = [ln for ln in dis.splitlines() if ln.startswith("00000001")]

    # Walras check in GE
    inp = load_input(inp_path)
    dB_fisc = 0.01 * (0.8 ** np.arange(inp.T))
    walras_mon_100 = float(np.max(np.abs(arm_out.dA_mon[:100])))
    walras_fisc_100 = float(np.max(np.abs(arm_out.dA_fisc[:100] - dB_fisc[:100])))

    # Fake-News GEMM FLOPs: 4 * (T-1) * T * N * 2
    fn_gemm_flops = 4 * (inp.T - 1) * inp.T * (inp.n_e * inp.n_a) * 2
    fn_gflops_arm = fn_gemm_flops / (arm_res["fn_ms_median"] * 1e6)

    summary = {
        "hardware": {
            "cpu": _sysctl("machdep.cpu.brand_string"),
            "ncpu": _sysctl("hw.ncpu"),
            "os": platform.platform(),
        },
        "binary": {
            "path": "dist/ssj_arm64",
            "bytes": arm_bin.stat().st_size,
            "instruction_count": len(instr_lines),
            "neon_vector_instruction_count": len(neon_lines),
        },
        "economics": {
            "A_ss": arm_out.A_ss,
            "C_ss": arm_out.C_ss,
            "walras_ss": arm_out.C_ss - 1.0,
            "egm_iters": arm_out.egm_iters,
            "dist_iters": arm_out.dist_iters,
            "mpc_impact": arm_out.mpc_impact,
            "hand_to_mouth_share": float(np.sum(arm_out.D_ss[:, 0])),
            "J_Cr_0_0": float(arm_out.J_Cr[0, 0]),
            "J_CY_10_10": float(arm_out.J_CY[10, 10]),
            "dY_mon_0": arm_out.dY_mon_0,
            "dY_fisc_0": arm_out.dY_fisc_0,
            "fiscal_impact_multiplier": arm_out.dY_fisc_0 / 0.01,
            "walras_ge_mon_max_0_99": walras_mon_100,
            "walras_ge_fisc_max_0_99": walras_fisc_100,
        },
        "benchmarks": {
            "arm64_neon": arm_res,
            "c_o3_native": c_res,
            "c_o3_fastmath": c_fast_ms,
            "python_numpy": py_res,
            "sequence_jacobian_numba": sj_res,
            "fn_gemm_flops": fn_gemm_flops,
            "arm64_fn_effective_gflops": fn_gflops_arm,
            "speedup_compute_vs_c_o3": c_res["compute_ms_median"] / arm_res["compute_ms_median"],
            "speedup_fn_vs_c_o3": c_res["fn_ms_median"] / arm_res["fn_ms_median"],
            "speedup_compute_vs_c_fastmath": c_fast_ms["compute_ms_median"] / arm_res["compute_ms_median"],
            "speedup_compute_vs_python": py_res["compute_ms_median"] / arm_res["compute_ms_median"],
            "speedup_wall_vs_python": py_res["wall_ms_median"] / arm_res["wall_ms_median"],
            "speedup_compute_vs_sj_warm": (
                sj_res["warm_compute_ms_median"] / arm_res["compute_ms_median"]
                if sj_res and sj_res.get("warm_compute_ms_median")
                else None
            ),
        },
        "parity": {
            "parity_class": "A" if (worst_abs_py < 1e-10 and worst_abs_c < 1e-10) else "B",
            "worst_abs_vs_c": worst_abs_c,
            "worst_rel_vs_c": worst_rel_c,
            "worst_abs_vs_python": worst_abs_py,
            "worst_rel_vs_python": worst_rel_py,
            "vs_c": parity_vs_c,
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
    print(f"Wrote {out_json}")
    print(f"Binary: {summary['binary']['bytes']} B, {summary['binary']['instruction_count']} instrs, {summary['binary']['neon_vector_instruction_count']} NEON")
    print(f"ARM64 NEON : {b['arm64_neon']['compute_ms_median']:.3f} ms compute | {b['arm64_neon']['wall_ms_median']:.3f} ms wall (fn={b['arm64_neon']['fn_ms_median']:.3f} ms, {b['arm64_fn_effective_gflops']:.1f} GFLOP/s)")
    print(f"C -O3      : {b['c_o3_native']['compute_ms_median']:.3f} ms compute | {b['c_o3_native']['wall_ms_median']:.3f} ms wall ({b['speedup_compute_vs_c_o3']:.2f}x slower)")
    print(f"C fastmath : {b['c_o3_fastmath']['compute_ms_median']:.3f} ms compute ({b['speedup_compute_vs_c_fastmath']:.2f}x slower)")
    if sj_res:
        print(f"SJ (Numba) : {sj_res['warm_compute_ms_median']:.3f} ms warm | {sj_res['cold_ms']:.1f} ms cold ({b['speedup_compute_vs_sj_warm']:.2f}x slower warm)")
    print(f"Python NP  : {b['python_numpy']['compute_ms_median']:.3f} ms compute | {b['python_numpy']['wall_ms_median']:.3f} ms wall ({b['speedup_compute_vs_python']:.2f}x slower compute, {b['speedup_wall_vs_python']:.2f}x wall)")
    print(f"Parity Class {summary['parity']['parity_class']}: max_abs_vs_c={worst_abs_c:.3e}, max_abs_vs_py={worst_abs_py:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
