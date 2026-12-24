#!/usr/bin/env python3
"""Independent Python NumPy/SciPy reference oracle for the ABRS-style 1-Asset HANK specialization.

Reads the exact same binary input (`data/abrs_hank_input.bin`) as the ARM64 NEON kernel
and the C baselines, executes:
  1. Steady-state Carroll (2006) EGM + Young (2010) lottery stationary distribution
  2. Auclert-Bardoczy-Rognlie-Straub (2021, Econometrica) Fake-News Algorithm for
     J^{C,r}, J^{A,r}, J^{C,Y}, J^{A,Y}
  3. General Equilibrium linearized log-utility fixed-income rigid-price 1-Asset HANK
     Intertemporal Keynesian Cross IRF solves (monetary & fiscal transfer)
"""

from __future__ import annotations

import pathlib
import struct
import sys
import time
from dataclasses import dataclass

import numpy as np

INPUT_MAGIC = 0x53534A315F41524D
OUTPUT_MAGIC = 0x53534A4F55543031


@dataclass
class SSJInput:
    n_a: int
    n_e: int
    T: int
    max_egm_iter: int
    max_dist_iter: int
    beta: float
    r_ss: float
    Z_ss: float
    B_ss: float
    tol_egm: float
    tol_dist: float
    h_fd: float
    a_grid: np.ndarray
    e_grid: np.ndarray
    pi_ss: np.ndarray
    Pi: np.ndarray
    PiT: np.ndarray
    dr_mon: np.ndarray
    neg_dT_fisc: np.ndarray


@dataclass
class SSJOutput:
    n_a: int
    n_e: int
    T: int
    egm_iters: int
    dist_iters: int
    ticks_total: int
    cntfrq_hz: int
    ticks_ss: int
    ticks_fn: int
    ticks_ge: int
    A_ss: float
    C_ss: float
    mpc_impact: float
    dY_mon_0: float
    dY_fisc_0: float
    a_ss: np.ndarray
    c_ss: np.ndarray
    D_ss: np.ndarray
    F_CY: np.ndarray
    J_Cr: np.ndarray
    J_Ar: np.ndarray
    J_CY: np.ndarray
    J_AY: np.ndarray
    dY_mon: np.ndarray
    dA_mon: np.ndarray
    dY_fisc: np.ndarray
    dA_fisc: np.ndarray


def load_input(path: pathlib.Path) -> SSJInput:
    raw = path.read_bytes()
    hdr = struct.unpack_from("<6Q8d2Q", raw, 0)
    magic, n_a, n_e, T, max_egm_iter, max_dist_iter = hdr[:6]
    if magic != INPUT_MAGIC:
        raise ValueError(f"Bad input magic: {hex(magic)}")
    beta, r_ss, Z_ss, B_ss, tol_egm, tol_dist, h_fd, _ = hdr[6:14]
    off = 128

    def take(count: int, shape: tuple[int, ...] | None = None) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<f8", count=count, offset=off).copy()
        off += count * 8
        return arr.reshape(shape) if shape is not None else arr

    a_grid = take(n_a)
    e_grid = take(n_e)
    pi_ss = take(n_e)
    Pi = take(n_e * n_e, (n_e, n_e))
    PiT = take(n_e * n_e, (n_e, n_e))
    dr_mon = take(T)
    neg_dT_fisc = take(T)
    return SSJInput(
        n_a=n_a,
        n_e=n_e,
        T=T,
        max_egm_iter=max_egm_iter,
        max_dist_iter=max_dist_iter,
        beta=beta,
        r_ss=r_ss,
        Z_ss=Z_ss,
        B_ss=B_ss,
        tol_egm=tol_egm,
        tol_dist=tol_dist,
        h_fd=h_fd,
        a_grid=a_grid,
        e_grid=e_grid,
        pi_ss=pi_ss,
        Pi=Pi,
        PiT=PiT,
        dr_mon=dr_mon,
        neg_dT_fisc=neg_dT_fisc,
    )


def load_output(path: pathlib.Path) -> SSJOutput:
    raw = path.read_bytes()
    hdr = struct.unpack_from("<11Q5d", raw, 0)
    magic = hdr[0]
    if magic != OUTPUT_MAGIC:
        raise ValueError(f"Bad output magic: {hex(magic)}")
    n_a, n_e, T = hdr[1], hdr[2], hdr[3]
    egm_iters, dist_iters = hdr[4], hdr[5]
    ticks_total, cntfrq_hz, ticks_ss, ticks_fn, ticks_ge = hdr[6:11]
    A_ss, C_ss, mpc_impact, dY_mon_0, dY_fisc_0 = hdr[11:16]
    off = 128

    def take(count: int, shape: tuple[int, ...] | None = None) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<f8", count=count, offset=off).copy()
        off += count * 8
        return arr.reshape(shape) if shape is not None else arr

    N = n_e * n_a
    a_ss = take(N, (n_e, n_a))
    c_ss = take(N, (n_e, n_a))
    D_ss = take(N, (n_e, n_a))
    F_CY = take(T * T, (T, T))
    J_Cr = take(T * T, (T, T))
    J_Ar = take(T * T, (T, T))
    J_CY = take(T * T, (T, T))
    J_AY = take(T * T, (T, T))
    dY_mon = take(T)
    dA_mon = take(T)
    dY_fisc = take(T)
    dA_fisc = take(T)
    return SSJOutput(
        n_a=n_a,
        n_e=n_e,
        T=T,
        egm_iters=egm_iters,
        dist_iters=dist_iters,
        ticks_total=ticks_total,
        cntfrq_hz=cntfrq_hz,
        ticks_ss=ticks_ss,
        ticks_fn=ticks_fn,
        ticks_ge=ticks_ge,
        A_ss=A_ss,
        C_ss=C_ss,
        mpc_impact=mpc_impact,
        dY_mon_0=dY_mon_0,
        dY_fisc_0=dY_fisc_0,
        a_ss=a_ss,
        c_ss=c_ss,
        D_ss=D_ss,
        F_CY=F_CY,
        J_Cr=J_Cr,
        J_Ar=J_Ar,
        J_CY=J_CY,
        J_AY=J_AY,
        dY_mon=dY_mon,
        dA_mon=dA_mon,
        dY_fisc=dY_fisc,
        dA_fisc=dA_fisc,
    )


def egm_step(
    Va_next: np.ndarray,
    a_grid: np.ndarray,
    e_grid: np.ndarray,
    Pi: np.ndarray,
    beta: float,
    r: float,
    Z: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    W = beta * (Pi @ Va_next)
    c_endog = 1.0 / W
    m_endog = c_endog + a_grid[None, :]
    m_exog = (1.0 + r) * a_grid[None, :] + Z * e_grid[:, None]
    a_pol = np.empty_like(Va_next)
    for j in range(len(e_grid)):
        a_pol[j] = np.interp(m_exog[j], m_endog[j], a_grid)
    c_pol = m_exog - a_pol
    Va = (1.0 + r) / c_pol
    return Va, a_pol, c_pol


def get_lottery(a_pol: np.ndarray, a_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.clip(np.searchsorted(a_grid, a_pol, side="right") - 1, 0, len(a_grid) - 2)
    a_lo = a_grid[idx]
    a_hi = a_grid[idx + 1]
    w = np.clip((a_hi - a_pol) / (a_hi - a_lo), 0.0, 1.0)
    return idx, w


def forward_step(D: np.ndarray, idx: np.ndarray, w: np.ndarray, PiT: np.ndarray) -> np.ndarray:
    D_mid = np.zeros_like(D)
    rows = np.arange(D.shape[0])[:, None]
    np.add.at(D_mid, (rows, idx), w * D)
    np.add.at(D_mid, (rows, idx + 1), (1.0 - w) * D)
    return PiT @ D_mid


def expect_step(X: np.ndarray, idx: np.ndarray, w: np.ndarray, Pi: np.ndarray) -> np.ndarray:
    X_mid = Pi @ X
    rows = np.arange(X.shape[0])[:, None]
    return w * X_mid[rows, idx] + (1.0 - w) * X_mid[rows, idx + 1]


def solve_ssj_python(inp: SSJInput) -> tuple[SSJOutput, dict[str, float]]:
    """Run full ABRS (2021) Steady State + Fake-News Jacobians + HANK GE in NumPy."""
    t0 = time.perf_counter_ns()
    n_e, n_a, T = inp.n_e, inp.n_a, inp.T
    N = n_e * n_a

    # Stage 1: Steady-state EGM + Young lottery stationary distribution
    c0 = 0.05 * inp.a_grid[None, :] + inp.Z_ss * inp.e_grid[:, None]
    Va = (1.0 + inp.r_ss) / np.maximum(c0, 1e-4)
    egm_iters = 0
    egm_converged = False
    for it in range(1, inp.max_egm_iter + 1):
        Va_new, a_ss, c_ss = egm_step(Va, inp.a_grid, inp.e_grid, inp.Pi, inp.beta, inp.r_ss, inp.Z_ss)
        err = float(np.max(np.abs(Va_new - Va)))
        Va = Va_new
        egm_iters = it
        if np.isfinite(err) and err < inp.tol_egm:
            egm_converged = True
            break
    if not egm_converged:
        raise RuntimeError(f"EGM failed to converge within {inp.max_egm_iter} iterations")
    Va_ss = Va

    idx_ss, w_ss = get_lottery(a_ss, inp.a_grid)
    D = np.zeros((n_e, n_a), dtype=np.float64)
    D[:, 0] = inp.pi_ss
    dist_iters = 0
    dist_converged = False
    for dit in range(1, inp.max_dist_iter + 1):
        D_new = forward_step(D, idx_ss, w_ss, inp.PiT)
        derr = float(np.max(np.abs(D_new - D)))
        D = D_new
        dist_iters = dit
        if np.isfinite(derr) and derr < inp.tol_dist:
            dist_converged = True
            break
    if not dist_converged:
        raise RuntimeError(f"Stationary distribution failed to converge within {inp.max_dist_iter} iterations")
    D_ss = D
    A_ss = float(np.sum(D_ss * a_ss))
    C_ss = float(np.sum(D_ss * c_ss))
    t1 = time.perf_counter_ns()

    # Stage 2: ABRS (2021) Fake-News Algorithm
    h = inp.h_fd
    E_C = np.empty((T - 1, N), dtype=np.float64)
    E_A = np.empty((T - 1, N), dtype=np.float64)
    ec = c_ss.copy()
    ea = a_ss.copy()
    for t in range(T - 1):
        E_C[t] = ec.ravel()
        E_A[t] = ea.ravel()
        if t < T - 2:
            ec = expect_step(ec, idx_ss, w_ss, inp.Pi)
            ea = expect_step(ea, idx_ss, w_ss, inp.Pi)

    def backward_impulses(shock_r: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dC_dir = np.empty(T, dtype=np.float64)
        dA_dir = np.empty(T, dtype=np.float64)
        dD = np.empty((T, N), dtype=np.float64)
        Va_cur = Va_ss.copy()
        for s in range(T):
            r_s = inp.r_ss + (h if (s == 0 and shock_r) else 0.0)
            Z_s = inp.Z_ss + (h if (s == 0 and not shock_r) else 0.0)
            Va_cur, a_p, c_p = egm_step(Va_cur, inp.a_grid, inp.e_grid, inp.Pi, inp.beta, r_s, Z_s)
            dC_dir[s] = float(np.sum(D_ss * (c_p - c_ss))) / h
            dA_dir[s] = float(np.sum(D_ss * (a_p - a_ss))) / h
            idx_p, w_p = get_lottery(a_p, inp.a_grid)
            D_p = forward_step(D_ss, idx_p, w_p, inp.PiT)
            dD[s] = ((D_p - D_ss) / h).ravel()
        return dC_dir, dA_dir, dD

    dCr, dAr, dDr = backward_impulses(shock_r=True)
    dCY, dAY, dDY = backward_impulses(shock_r=False)

    def fake_news_to_J(dO_dir: np.ndarray, E_O: np.ndarray, dD: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        F = np.empty((T, T), dtype=np.float64)
        F[0, :] = dO_dir
        F[1:, :] = E_O @ dD.T
        J = F.copy()
        for t in range(1, T):
            J[t, 1:] += J[t - 1, :-1]
        return F, J

    _, J_Cr = fake_news_to_J(dCr, E_C, dDr)
    _, J_Ar = fake_news_to_J(dAr, E_A, dDr)
    F_CY, J_CY = fake_news_to_J(dCY, E_C, dDY)
    _, J_AY = fake_news_to_J(dAY, E_A, dDY)
    t2 = time.perf_counter_ns()

    # Stage 3: General Equilibrium Linearized 1-Asset HANK IRF Solve
    H_U = np.eye(T, dtype=np.float64) - J_CY
    rhs_mon = (J_Cr - inp.B_ss * J_CY) @ inp.dr_mon
    rhs_fisc = J_CY @ inp.neg_dT_fisc
    dY_mon = np.linalg.solve(H_U, rhs_mon)
    dY_fisc = np.linalg.solve(H_U, rhs_fisc)
    dA_mon = J_Ar @ inp.dr_mon + J_AY @ (dY_mon - inp.B_ss * inp.dr_mon)
    dA_fisc = J_AY @ (dY_fisc + inp.neg_dT_fisc)
    t3 = time.perf_counter_ns()

    out = SSJOutput(
        n_a=n_a,
        n_e=n_e,
        T=T,
        egm_iters=egm_iters,
        dist_iters=dist_iters,
        ticks_total=t3 - t0,
        cntfrq_hz=1_000_000_000,
        ticks_ss=t1 - t0,
        ticks_fn=t2 - t1,
        ticks_ge=t3 - t2,
        A_ss=A_ss,
        C_ss=C_ss,
        mpc_impact=float(J_CY[0, 0]),
        dY_mon_0=float(dY_mon[0]),
        dY_fisc_0=float(dY_fisc[0]),
        a_ss=a_ss,
        c_ss=c_ss,
        D_ss=D_ss,
        F_CY=F_CY,
        J_Cr=J_Cr,
        J_Ar=J_Ar,
        J_CY=J_CY,
        J_AY=J_AY,
        dY_mon=dY_mon,
        dA_mon=dA_mon,
        dY_fisc=dY_fisc,
        dA_fisc=dA_fisc,
    )
    timings = {
        "total_ms": (t3 - t0) / 1e6,
        "ss_ms": (t1 - t0) / 1e6,
        "fn_ms": (t2 - t1) / 1e6,
        "ge_ms": (t3 - t2) / 1e6,
    }
    return out, timings


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: ssj_oracle.py <input.bin>", file=sys.stderr)
        return 1
    inp = load_input(pathlib.Path(sys.argv[1]))
    out, timings = solve_ssj_python(inp)
    print(f"A_ss       = {out.A_ss:.17g}")
    print(f"C_ss       = {out.C_ss:.17g}")
    print(f"MPC_0      = {out.mpc_impact:.17g}")
    print(f"J_Cr_0_0   = {out.J_Cr[0, 0]:.17g}")
    print(f"J_CY_10_10 = {out.J_CY[10, 10]:.17g}")
    print(f"dY_mon_0   = {out.dY_mon_0:.17g}")
    print(f"dY_fisc_0  = {out.dY_fisc_0:.17g}")
    print(
        f"python_ms  = {timings['total_ms']:.3f} "
        f"(ss={timings['ss_ms']:.3f}, fn={timings['fn_ms']:.3f}, ge={timings['ge_ms']:.3f})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
