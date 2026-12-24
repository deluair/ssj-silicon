#!/usr/bin/env python3
"""Live official `sequence-jacobian` (Auclert et al. 2021) package cross-verification oracle.

Implements the same ABRS-style log-utility, fixed-income, rigid-price 1-Asset HANK
specialization using `@sj.het` (NOT the published endogenous-labor `hank.py` model),
computes ALL four Jacobians AND BOTH consumption and asset GE responses (`dY_mon`,
`dA_mon`, `dY_fisc`, `dA_fisc`), and benchmarks 15 post-warmup Numba-JIT solves.

Run via:
  uv run --python 3.12 --with sequence-jacobian --with "numpy<2" --with scipy --with numba \\
      python baselines/python/sj_package_oracle.py data/abrs_hank_input.bin /tmp/ssj_arm64_out.bin
"""

from __future__ import annotations

import json
import pathlib
import statistics
import sys
import time

import numpy as np
import sequence_jacobian as sj

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from baselines.python.ssj_oracle import load_input, load_output


def hh_init(a_grid, e_grid, Z, r, eis):
    Va = (1.0 + r) * np.maximum(0.05 * a_grid[np.newaxis, :] + Z * e_grid[:, np.newaxis], 1e-4) ** (-1.0 / eis)
    return Va


@sj.het(exogenous="Pi", policy="a", backward="Va", backward_init=hh_init)
def hh(Va_p, a_grid, e_grid, Z, r, beta, eis):
    uc_nextgrid = beta * Va_p
    c_nextgrid = uc_nextgrid ** (-eis)
    coh = (1.0 + r) * a_grid[np.newaxis, :] + Z * e_grid[:, np.newaxis]
    a = sj.interpolate.interpolate_y(c_nextgrid + a_grid, coh, a_grid)
    sj.misc.setmin(a, a_grid[0])
    c = coh - a
    Va = (1.0 + r) * c ** (-1.0 / eis)
    return Va, a, c


def _run_full_pipeline(hh_block, calib, inp):
    ss = hh_block.steady_state(calib, backward_tol=inp.tol_egm, forward_tol=inp.tol_dist)
    J_sj = hh_block.jacobian(ss, inputs=["r", "Z"], outputs=["C", "A"], T=inp.T, h=inp.h_fd)
    H_U = np.eye(inp.T) - J_sj["C"]["Z"]
    dY_mon = np.linalg.solve(H_U, (J_sj["C"]["r"] - inp.B_ss * J_sj["C"]["Z"]) @ inp.dr_mon)
    dA_mon = J_sj["A"]["r"] @ inp.dr_mon + J_sj["A"]["Z"] @ (dY_mon - inp.B_ss * inp.dr_mon)
    dY_fisc = np.linalg.solve(H_U, J_sj["C"]["Z"] @ inp.neg_dT_fisc)
    dA_fisc = J_sj["A"]["Z"] @ (dY_fisc + inp.neg_dT_fisc)
    return ss, J_sj, dY_mon, dA_mon, dY_fisc, dA_fisc


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: sj_package_oracle.py <input.bin> <arm64_output.bin> [trials=15]", file=sys.stderr)
        return 1

    inp = load_input(pathlib.Path(sys.argv[1]))
    arm_out = load_output(pathlib.Path(sys.argv[2]))
    trials = int(sys.argv[3]) if len(sys.argv) >= 4 else 15

    calib = {
        "a_grid": inp.a_grid,
        "e_grid": inp.e_grid,
        "Pi": inp.Pi,
        "r": inp.r_ss,
        "beta": inp.beta,
        "eis": 1.0,
        "Z": inp.Z_ss,
    }

    # Cold run (includes Numba JIT compilation)
    t_cold0 = time.perf_counter()
    ss, J_sj, dY_mon_sj, dA_mon_sj, dY_fisc_sj, dA_fisc_sj = _run_full_pipeline(hh, calib, inp)
    t_cold1 = time.perf_counter()
    cold_ms = (t_cold1 - t_cold0) * 1e3

    # 2 extra warmup passes so Numba JIT + caches are fully warm
    for _ in range(2):
        _run_full_pipeline(hh, calib, inp)

    # Equal trial count (default 15 post-warmup single-solve runs, computing both C & A GE IRFs)
    warm_ms: list[float] = []
    for _ in range(trials):
        tw0 = time.perf_counter()
        _run_full_pipeline(hh, calib, inp)
        tw1 = time.perf_counter()
        warm_ms.append((tw1 - tw0) * 1e3)
    warm_sorted = sorted(warm_ms)

    checks = [
        ("a_ss", arm_out.a_ss, ss.internals["hh"]["a"]),
        ("c_ss", arm_out.c_ss, ss.internals["hh"]["c"]),
        ("D_ss", arm_out.D_ss, ss.internals["hh"]["D"]),
        ("J_Cr", arm_out.J_Cr, J_sj["C"]["r"]),
        ("J_Ar", arm_out.J_Ar, J_sj["A"]["r"]),
        ("J_CY", arm_out.J_CY, J_sj["C"]["Z"]),
        ("J_AY", arm_out.J_AY, J_sj["A"]["Z"]),
        ("dY_mon", arm_out.dY_mon, dY_mon_sj),
        ("dA_mon", arm_out.dA_mon, dA_mon_sj),
        ("dY_fisc", arm_out.dY_fisc, dY_fisc_sj),
        ("dA_fisc", arm_out.dA_fisc, dA_fisc_sj),
    ]
    parity: dict[str, dict[str, float]] = {}
    worst_abs = 0.0
    for name, a, b in checks:
        err = float(np.max(np.abs(a - b)))
        rel_linf = err / max(float(np.max(np.abs(b))), 1e-15)
        worst_abs = max(worst_abs, err)
        parity[name] = {"max_abs": err, "rel_linf": rel_linf}

    result = {
        "trials": trials,
        "cold_ms": cold_ms,
        "warm_compute_ms_median": statistics.median(warm_ms),
        "warm_compute_ms_min": warm_sorted[0],
        "warm_compute_ms_p90": warm_sorted[int(0.9 * (trials - 1))],
        "A_ss": float(ss["A"]),
        "C_ss": float(ss["C"]),
        "jacobian_worst_abs_vs_sj": max(parity[k]["max_abs"] for k in ("J_Cr", "J_Ar", "J_CY", "J_AY")),
        "parity": parity,
    }
    print(f"sequence-jacobian cold (with Numba JIT): {cold_ms:.3f} ms")
    print(f"sequence-jacobian warm median ({trials} trials, Numba): {result['warm_compute_ms_median']:.3f} ms")
    for name, vals in parity.items():
        print(f"  ARM64 vs sequence-jacobian {name:8s}: max_abs={vals['max_abs']:.3e}, rel_linf={vals['rel_linf']:.3e}")
    print("SJ_JSON:" + json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
