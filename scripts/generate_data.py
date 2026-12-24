#!/usr/bin/env python3
"""Generate the published ABRS (2021, Econometrica) 1-Asset HANK calibration input binary and manifest.

Calibration source (explicitly published theoretical calibration, NOT raw survey microdata):
  Auclert, Adrien, Bence Bardoczy, Matthew Rognlie, and Ludwig Straub (2021).
  "Using the Sequence-Space Jacobian to Solve and Estimate Heterogeneous-Agent Models."
  Econometrica, 89(5), 2375-2408. DOI: 10.3982/ECTA17434.

Parameters:
  - Asset grid: n_a = 128 double-exponential points on [0, 500] (ABRS grids.agrid)
  - Idiosyncratic income: n_e = 7 Rouwenhorst (1995) states, rho_e = 0.966, sigma_e = 0.5
  - Preferences: CRRA log utility (sigma = 1.0), quarterly discount factor beta calibrated
    via Brent root-finding so steady-state asset demand A_ss = B_ss = 1.4 quarterly GDP
  - Steady-state real rate: r_ss = 0.005 (2.0% annualized), Y_ss = 1.0, Z_ss = 1 - r_ss * B_ss = 0.993
  - Truncation horizon: T = 200 quarters (50 years), finite-difference step h = 1e-4
  - GE shocks:
      (1) Monetary policy real-rate shock: dr_t = -0.0025 * 0.7^t (-25 bps quarterly / -100 bps ann.)
      (2) Deficit-financed fiscal transfer: dB_t = 0.01 * 0.8^t (+1% quarterly GDP transfer),
          -dT_t = dB_t - (1 + r_ss) * dB_{t-1}
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import sys

import numpy as np
from scipy.optimize import brentq

INPUT_MAGIC = 0x53534A315F41524D  # "ARM_1JSS" little-endian
ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def rouwenhorst(n: int, rho: float, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rouwenhorst (1995) discretization of AR(1) log-income process with stationary std `sigma`."""
    p = (1.0 + rho) / 2.0
    Pi = np.array([[p, 1.0 - p], [1.0 - p, p]], dtype=np.float64)
    for m in range(3, n + 1):
        P_new = np.zeros((m, m), dtype=np.float64)
        P_new[:-1, :-1] += p * Pi
        P_new[:-1, 1:] += (1.0 - p) * Pi
        P_new[1:, :-1] += (1.0 - p) * Pi
        P_new[1:, 1:] += p * Pi
        P_new[1:-1, :] *= 0.5
        Pi = P_new
    # Exact stationary distribution
    evals, evecs = np.linalg.eig(Pi.T)
    idx = int(np.argmin(np.abs(evals - 1.0)))
    pi_ss = np.real(evecs[:, idx]).astype(np.float64)
    pi_ss /= np.sum(pi_ss)
    # Normalize transition rows strictly to 1.0 in FP64
    Pi /= np.sum(Pi, axis=1, keepdims=True)
    psi = sigma * np.sqrt(n - 1.0)
    log_e = np.linspace(-psi, psi, n, dtype=np.float64)
    e_grid = np.exp(log_e)
    e_grid /= float(np.dot(pi_ss, e_grid))
    return e_grid, pi_ss, Pi


def make_double_exp_agrid(amin: float, amax: float, n: int) -> np.ndarray:
    """ABRS double-exponential asset grid concentrating points near the borrowing constraint."""
    u = np.linspace(0.0, np.log(1.0 + np.log(1.0 + amax - amin)), n, dtype=np.float64)
    grid = amin + np.exp(np.exp(u) - 1.0) - 1.0
    grid[0] = amin
    grid[-1] = amax
    return grid


def _egm_step(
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


def _solve_asset_demand(
    beta: float,
    r: float,
    Z: float,
    a_grid: np.ndarray,
    e_grid: np.ndarray,
    pi_ss: np.ndarray,
    Pi: np.ndarray,
    PiT: np.ndarray,
    tol_egm: float = 1e-13,
    tol_dist: float = 1e-13,
) -> tuple[float, float, int, int]:
    n_e, n_a = len(e_grid), len(a_grid)
    c0 = 0.05 * a_grid[None, :] + Z * e_grid[:, None]
    Va = (1.0 + r) / np.maximum(c0, 1e-4)
    egm_it = 0
    for it in range(1, 5001):
        Va_new, a_pol, c_pol = _egm_step(Va, a_grid, e_grid, Pi, beta, r, Z)
        err = float(np.max(np.abs(Va_new - Va)))
        Va = Va_new
        egm_it = it
        if err < tol_egm:
            break
    idx = np.clip(np.searchsorted(a_grid, a_pol, side="right") - 1, 0, n_a - 2)
    w = np.clip((a_grid[idx + 1] - a_pol) / (a_grid[idx + 1] - a_grid[idx]), 0.0, 1.0)
    D = np.zeros((n_e, n_a), dtype=np.float64)
    D[:, 0] = pi_ss
    rows = np.arange(n_e)[:, None]
    dist_it = 0
    for dit in range(1, 20001):
        D_mid = np.zeros_like(D)
        np.add.at(D_mid, (rows, idx), w * D)
        np.add.at(D_mid, (rows, idx + 1), (1.0 - w) * D)
        D_new = PiT @ D_mid
        derr = float(np.max(np.abs(D_new - D)))
        D = D_new
        dist_it = dit
        if derr < tol_dist:
            break
    return float(np.sum(D * a_pol)), float(np.sum(D * c_pol)), egm_it, dist_it


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Published ABRS (2021, Econometrica) 1-Asset HANK parameters
    n_a = 128
    n_e = 7
    T = 200
    a_min = 0.0
    a_max = 500.0
    rho_e = 0.966
    sigma_e = 0.5
    sigma_crra = 1.0
    r_ss = 0.005
    Y_ss = 1.0
    B_ss = 1.4
    Z_ss = Y_ss - r_ss * B_ss  # 0.993
    max_egm_iter = 5000
    max_dist_iter = 20000
    tol_egm = 1e-13
    tol_dist = 1e-13
    h_fd = 1e-4

    # GE shock parameters
    mon_shock_impact = -0.0025  # -25 bps quarterly (-100 bps annualized)
    mon_shock_rho = 0.7
    fisc_debt_impact = 0.01  # +1% quarterly GDP deficit-financed transfer
    fisc_debt_rho = 0.8

    e_grid, pi_ss, Pi = rouwenhorst(n_e, rho_e, sigma_e)
    PiT = np.ascontiguousarray(Pi.T, dtype=np.float64)
    a_grid = make_double_exp_agrid(a_min, a_max, n_a)

    # Calibrate beta so steady-state liquid asset demand equals B_ss = 1.4
    beta_star = float(
        brentq(
            lambda b: _solve_asset_demand(b, r_ss, Z_ss, a_grid, e_grid, pi_ss, Pi, PiT)[0] - B_ss,
            0.95,
            0.992,
            xtol=1e-15,
            rtol=1e-15,
        )
    )
    A_ss, C_ss, egm_it, dist_it = _solve_asset_demand(
        beta_star, r_ss, Z_ss, a_grid, e_grid, pi_ss, Pi, PiT
    )

    # Shock paths (length T)
    t_idx = np.arange(T, dtype=np.float64)
    dr_mon = (mon_shock_impact * (mon_shock_rho**t_idx)).astype(np.float64)
    dB_fisc = (fisc_debt_impact * (fisc_debt_rho**t_idx)).astype(np.float64)
    dB_lag = np.concatenate(([0.0], dB_fisc[:-1]))
    neg_dT_fisc = (dB_fisc - (1.0 + r_ss) * dB_lag).astype(np.float64)

    # Pack binary input file (128-byte header + contiguous FP64 arrays)
    header = struct.pack(
        "<6Q8d2Q",
        INPUT_MAGIC,
        n_a,
        n_e,
        T,
        max_egm_iter,
        max_dist_iter,
        beta_star,
        r_ss,
        Z_ss,
        B_ss,
        tol_egm,
        tol_dist,
        h_fd,
        0.0,
        0,
        0,
    )
    assert len(header) == 128

    payload = b"".join(
        arr.astype("<f8").tobytes()
        for arr in (a_grid, e_grid, pi_ss, Pi, PiT, dr_mon, neg_dT_fisc)
    )
    raw = header + payload
    bin_path = DATA_DIR / "abrs_hank_input.bin"
    bin_path.write_bytes(raw)
    sha256 = hashlib.sha256(raw).hexdigest()

    manifest = {
        "schema_version": "1.0",
        "data_provenance": "PUBLISHED_THEORETICAL_CALIBRATION_NOT_RAW_MICRODATA",
        "disclaimer": (
            "This dataset contains deterministic grids, Markov transitions, and shock sequences "
            "for the published Auclert, Bardoczy, Rognlie & Straub (2021, Econometrica) 1-Asset "
            "HANK incomplete-markets household calibration. It is NOT raw empirical household "
            "survey microdata."
        ),
        "primary_citation": {
            "authors": "Auclert, Adrien; Bardoczy, Bence; Rognlie, Matthew; Straub, Ludwig",
            "year": 2021,
            "title": "Using the Sequence-Space Jacobian to Solve and Estimate Heterogeneous-Agent Models",
            "journal": "Econometrica",
            "volume": 89,
            "issue": 5,
            "pages": "2375-2408",
            "doi": "10.3982/ECTA17434",
            "url": "https://doi.org/10.3982/ECTA17434",
            "reference_implementation_url": "https://github.com/shade-econ/sequence-jacobian",
        },
        "secondary_citations": [
            {
                "authors": "Carroll, Christopher D.",
                "year": 2006,
                "title": "The Method of Endogenous Gridpoints for Solving Dynamic Stochastic Optimization Problems",
                "journal": "Economics Letters",
                "volume": 91,
                "issue": 3,
                "pages": "312-320",
                "doi": "10.1016/j.econlet.2005.09.013",
            },
            {
                "authors": "Young, Eric R.",
                "year": 2010,
                "title": "Solving the Incomplete Markets Model with Aggregate Uncertainty Using the Krusell-Smith Algorithm and Non-Stochastic Simulations",
                "journal": "Journal of Economic Dynamics and Control",
                "volume": 34,
                "issue": 1,
                "pages": "36-41",
                "doi": "10.1016/j.jedc.2008.11.010",
            },
            {
                "authors": "Rouwenhorst, K. Geert",
                "year": 1995,
                "title": "Asset Pricing Implications of Equilibrium Business Cycle Models",
                "book": "Frontiers of Business Cycle Research (ed. T. F. Cooley), Princeton University Press",
            },
        ],
        "calibration_parameters": {
            "n_a": n_a,
            "n_e": n_e,
            "T": T,
            "a_min": a_min,
            "a_max": a_max,
            "asset_grid_type": "double_exponential_abrs",
            "rho_e": rho_e,
            "sigma_e": sigma_e,
            "sigma_crra": sigma_crra,
            "r_ss": r_ss,
            "Y_ss": Y_ss,
            "B_ss": B_ss,
            "Z_ss": Z_ss,
            "beta_calibrated": beta_star,
            "tol_egm": tol_egm,
            "tol_dist": tol_dist,
            "h_fd": h_fd,
            "mon_shock_impact_quarterly": mon_shock_impact,
            "mon_shock_persistence": mon_shock_rho,
            "fisc_debt_impact_gdp": fisc_debt_impact,
            "fisc_debt_persistence": fisc_debt_rho,
        },
        "steady_state_verification": {
            "A_ss": A_ss,
            "C_ss": C_ss,
            "walras_residual_C_minus_Y": C_ss - Y_ss,
            "asset_market_residual_A_minus_B": A_ss - B_ss,
            "egm_iterations": egm_it,
            "dist_iterations": dist_it,
        },
        "files": [
            {
                "path": "data/abrs_hank_input.bin",
                "bytes": len(raw),
                "sha256": sha256,
                "format": "little-endian 128B header + contiguous IEEE-754 float64 arrays",
            }
        ],
    }

    manifest_path = DATA_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {bin_path} ({len(raw)} bytes, sha256={sha256[:16]}...)")
    print(f"Calibrated beta = {beta_star:.16f}, A_ss = {A_ss:.15f}, C_ss = {C_ss:.15f}")
    print(f"Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
