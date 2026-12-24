#!/usr/bin/env python3
"""Live official `sequence-jacobian` (Auclert et al. 2021) package cross-verification oracle.

Run via:
  uv run --python 3.12 --with sequence-jacobian --with "numpy<2" --with scipy --with numba \\
      python baselines/python/sj_package_oracle.py data/abrs_hank_input.bin /tmp/ssj_arm64_out.bin
"""

from __future__ import annotations

import pathlib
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


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: sj_package_oracle.py <input.bin> <arm64_output.bin>", file=sys.stderr)
        return 1

    inp = load_input(pathlib.Path(sys.argv[1]))
    arm_out = load_output(pathlib.Path(sys.argv[2]))

    hh_z = hh
    calib = {
        "a_grid": inp.a_grid,
        "e_grid": inp.e_grid,
        "Pi": inp.Pi,
        "r": inp.r_ss,
        "beta": inp.beta,
        "eis": 1.0,
        "Z": inp.Z_ss,
    }

    # Cold run (includes Numba JIT)
    t_cold0 = time.perf_counter()
    ss = hh_z.steady_state(calib, backward_tol=1e-13, forward_tol=1e-13)
    J_sj = hh_z.jacobian(ss, inputs=["r", "Z"], outputs=["C", "A"], T=inp.T, h=inp.h_fd)
    H_U = np.eye(inp.T) - J_sj["C"]["Z"]
    dY_mon_sj = np.linalg.solve(H_U, (J_sj["C"]["r"] - inp.B_ss * J_sj["C"]["Z"]) @ inp.dr_mon)
    dY_fisc_sj = np.linalg.solve(H_U, J_sj["C"]["Z"] @ inp.neg_dT_fisc)
    t_cold1 = time.perf_counter()

    # Warmed-up median of 5 runs (Numba JITed)
    warm_ms = []
    for _ in range(5):
        tw0 = time.perf_counter()
        ss2 = hh_z.steady_state(calib, backward_tol=1e-13, forward_tol=1e-13)
        J2 = hh_z.jacobian(ss2, inputs=["r", "Z"], outputs=["C", "A"], T=inp.T, h=inp.h_fd)
        H2 = np.eye(inp.T) - J2["C"]["Z"]
        _ = np.linalg.solve(H2, (J2["C"]["r"] - inp.B_ss * J2["C"]["Z"]) @ inp.dr_mon)
        _ = np.linalg.solve(H2, J2["C"]["Z"] @ inp.neg_dT_fisc)
        tw1 = time.perf_counter()
        warm_ms.append((tw1 - tw0) * 1e3)
    warm_ms.sort()

    print(f"sequence-jacobian cold (with Numba JIT): {(t_cold1 - t_cold0) * 1e3:.3f} ms")
    print(f"sequence-jacobian warm median (Numba):   {warm_ms[2]:.3f} ms")
    print(f"sj A_ss={ss['A']:.16f}, C_ss={ss['C']:.16f}")
    checks = [
        ("a_ss", arm_out.a_ss, ss.internals["hh"]["a"]),
        ("c_ss", arm_out.c_ss, ss.internals["hh"]["c"]),
        ("D_ss", arm_out.D_ss, ss.internals["hh"]["D"]),
        ("J_Cr", arm_out.J_Cr, J_sj["C"]["r"]),
        ("J_Ar", arm_out.J_Ar, J_sj["A"]["r"]),
        ("J_CY", arm_out.J_CY, J_sj["C"]["Z"]),
        ("J_AY", arm_out.J_AY, J_sj["A"]["Z"]),
        ("dY_mon", arm_out.dY_mon, dY_mon_sj),
        ("dY_fisc", arm_out.dY_fisc, dY_fisc_sj),
    ]
    worst_abs = 0.0
    for name, a, b in checks:
        err = float(np.max(np.abs(a - b)))
        rel = err / max(1.0, float(np.max(np.abs(b))))
        worst_abs = max(worst_abs, err)
        print(f"  ARM64 vs sequence-jacobian {name:8s}: max_abs={err:.3e}, max_rel={rel:.3e}")
    print(f"WORST_ABS = {worst_abs:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
