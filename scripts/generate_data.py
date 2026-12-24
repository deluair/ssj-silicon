#!/usr/bin/env python3
"""Generate or verify the ABRS-style log-utility fixed-income 1-Asset HANK input binary & manifest.

Model & calibration provenance (explicitly a theoretical specialization, NOT raw survey microdata,
and NOT the published ABRS 2021 Econometrica Table B.II endogenous-labor HANK calibration):
  Inspired by Auclert, Adrien, Bence Bardoczy, Matthew Rognlie, and Ludwig Straub (2021).
  "Using the Sequence-Space Jacobian to Solve and Estimate Heterogeneous-Agent Models."
  Econometrica, 89(5), 2375-2408. DOI: 10.3982/ECTA17434.

Exact specialization parameters (with differences vs ABRS Table B.II / hank.py recorded in manifest):
  - Asset grid: n_a = 128 double-exponential points on [0, 500] (ABRS grids.asset_grid formula)
  - Idiosyncratic income: n_e = 7 Rouwenhorst (1995) states, rho_e = 0.966, sigma_e = 0.5
    with exact analytical binomial stationary distribution pi_k = C(n_e - 1, k) / 2^(n_e - 1)
  - Preferences: CRRA log utility (sigma = 1.0, fixed income, no labor-supply block);
    quarterly discount factor beta calibrated via Brent root-finding so A_ss = B_ss = 1.4
  - Steady-state real rate: r_ss = 0.005 (2.0% annualized), Y_ss = 1.0, Z_ss = 1 - r_ss * B_ss = 0.993
  - Truncation horizon: T = 200 quarters (50 years), finite-difference step h = 1e-4
  - Rigid-price Intertemporal Keynesian Cross GE shocks:
      (1) Monetary policy real-rate shock: dr_t = -0.0025 * 0.7^t (-25 bps quarterly / -100 bps ann.)
      (2) Deficit-financed fiscal transfer: dB_t = 0.01 * 0.8^t (+1% quarterly GDP transfer),
          -dT_t = dB_t - (1 + r_ss) * dB_{t-1}

Usage:
  python3 scripts/generate_data.py --verify            # Read-only check against pinned manifest.json (CI Gate 1)
  python3 scripts/generate_data.py --regenerate        # Intentionally regenerate input.bin and update manifest.json
  python3 scripts/generate_data.py --pin-binary        # Record current dist/ssj_arm64 hash into manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import struct
import sys

import numpy as np
from scipy.optimize import brentq

INPUT_MAGIC = 0x53534A315F41524D  # "ARM_1JSS" little-endian
ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BIN_PATH = DATA_DIR / "abrs_hank_input.bin"
MANIFEST_PATH = DATA_DIR / "manifest.json"
DIST_BIN_PATH = ROOT / "dist" / "ssj_arm64"


def rouwenhorst(n: int, rho: float, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rouwenhorst (1995) discretization of AR(1) log-income process with stationary std `sigma`.

    Uses the exact analytical binomial stationary distribution for the symmetric chain
    (`pi_k = C(n-1, k) / 2^(n-1)`), eliminating LAPACK `dgeev` ULP drift across platforms.
    """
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
    # Normalize transition rows strictly to 1.0 in FP64
    Pi /= np.sum(Pi, axis=1, keepdims=True)
    # Exact closed-form stationary distribution of symmetric Rouwenhorst chain
    denom = float(1 << (n - 1))
    pi_ss = np.array([math.comb(n - 1, k) / denom for k in range(n)], dtype=np.float64)
    psi = sigma * math.sqrt(n - 1.0)
    log_e = np.linspace(-psi, psi, n, dtype=np.float64)
    e_grid = np.exp(log_e)
    e_grid /= float(np.dot(pi_ss, e_grid))
    return e_grid, pi_ss, Pi


def make_double_exp_asset_grid(amin: float, amax: float, n: int) -> np.ndarray:
    """Double-exponential asset grid (`sequence-jacobian` `grids.asset_grid` formula)."""
    u = np.linspace(0.0, math.log(1.0 + math.log(1.0 + amax - amin)), n, dtype=np.float64)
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


def compute_dataset_bytes() -> tuple[bytes, dict]:
    """Compute the deterministic calibration binary payload and metadata dict in memory."""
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

    mon_shock_impact = -0.0025  # -25 bps quarterly (-100 bps annualized)
    mon_shock_rho = 0.7
    fisc_debt_impact = 0.01  # +1% quarterly GDP deficit-financed transfer
    fisc_debt_rho = 0.8

    e_grid, pi_ss, Pi = rouwenhorst(n_e, rho_e, sigma_e)
    PiT = np.ascontiguousarray(Pi.T, dtype=np.float64)
    a_grid = make_double_exp_asset_grid(a_min, a_max, n_a)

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

    t_idx = np.arange(T, dtype=np.float64)
    dr_mon = (mon_shock_impact * (mon_shock_rho**t_idx)).astype(np.float64)
    dB_fisc = (fisc_debt_impact * (fisc_debt_rho**t_idx)).astype(np.float64)
    dB_lag = np.concatenate(([0.0], dB_fisc[:-1]))
    neg_dT_fisc = (dB_fisc - (1.0 + r_ss) * dB_lag).astype(np.float64)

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
    meta = {
        "n_a": n_a,
        "n_e": n_e,
        "T": T,
        "a_min": a_min,
        "a_max": a_max,
        "rho_e": rho_e,
        "sigma_e": sigma_e,
        "sigma_crra": sigma_crra,
        "r_ss": r_ss,
        "Y_ss": Y_ss,
        "B_ss": B_ss,
        "Z_ss": Z_ss,
        "beta_star": beta_star,
        "tol_egm": tol_egm,
        "tol_dist": tol_dist,
        "h_fd": h_fd,
        "mon_shock_impact": mon_shock_impact,
        "mon_shock_rho": mon_shock_rho,
        "fisc_debt_impact": fisc_debt_impact,
        "fisc_debt_rho": fisc_debt_rho,
        "A_ss": A_ss,
        "C_ss": C_ss,
        "egm_it": egm_it,
        "dist_it": dist_it,
    }
    return raw, meta


def verify_pinned(check_recompute: bool = True) -> int:
    """Strictly read-only verification against pinned hashes in data/manifest.json."""
    if not MANIFEST_PATH.is_file():
        print(f"FAIL: missing manifest {MANIFEST_PATH}", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    for entry in manifest.get("files", []):
        fpath = ROOT / entry["path"]
        if not fpath.is_file():
            print(f"FAIL: missing pinned file {fpath}", file=sys.stderr)
            return 1
        raw = fpath.read_bytes()
        got_sha = hashlib.sha256(raw).hexdigest()
        if len(raw) != entry["bytes"] or got_sha != entry["sha256"]:
            print(
                f"FAIL: pinned hash mismatch for {entry['path']}: "
                f"got {len(raw)}B / {got_sha}, expected {entry['bytes']}B / {entry['sha256']}",
                file=sys.stderr,
            )
            return 1
        print(f"OK pinned input: {entry['path']} ({len(raw)} B, sha256={got_sha[:16]}...)")

    if check_recompute:
        recomputed, _ = compute_dataset_bytes()
        committed = BIN_PATH.read_bytes()
        if recomputed == committed:
            print("OK deterministic recomputation: bit-for-bit identical to committed input")
        else:
            # Verify numerical equivalence even if platform libm/brentq differs in the last ULP
            if len(recomputed) != len(committed):
                print("FAIL: recomputed input byte length differs", file=sys.stderr)
                return 1
            a_rec = np.frombuffer(recomputed, dtype="<f8", offset=128)
            a_com = np.frombuffer(committed, dtype="<f8", offset=128)
            max_diff = float(np.max(np.abs(a_rec - a_com)))
            if max_diff > 1e-13:
                print(f"FAIL: recomputed arrays differ by {max_diff:.3e}", file=sys.stderr)
                return 1
            print(f"OK recomputation matches committed input within {max_diff:.3e}")
    return 0


def verify_binary_hash() -> int:
    """Verify dist/ssj_arm64 matches the pinned deterministic binary SHA-256 in manifest.json."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    bin_entry = manifest.get("binary_artifact")
    if not bin_entry:
        print("FAIL: manifest.json missing binary_artifact entry", file=sys.stderr)
        return 1
    fpath = ROOT / bin_entry["path"]
    if not fpath.is_file():
        print(f"FAIL: missing binary {fpath}", file=sys.stderr)
        return 1
    raw = fpath.read_bytes()
    got_sha = hashlib.sha256(raw).hexdigest()
    if len(raw) != bin_entry["bytes"] or got_sha != bin_entry["sha256"]:
        print(
            f"FAIL: binary hash mismatch for {bin_entry['path']}: "
            f"got {len(raw)}B / {got_sha}, expected {bin_entry['bytes']}B / {bin_entry['sha256']}",
            file=sys.stderr,
        )
        return 1
    print(f"OK pinned binary: {bin_entry['path']} ({len(raw)} B, sha256={got_sha[:16]}...)")
    return 0


def pin_binary_hash() -> int:
    """Update only `binary_artifact` in manifest.json from current dist/ssj_arm64."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    raw = DIST_BIN_PATH.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    manifest["binary_artifact"] = {
        "path": "dist/ssj_arm64",
        "bytes": len(raw),
        "sha256": sha256,
        "format": "ad-hoc signed standalone macOS ARM64 Mach-O executable (0 libc/libm calls)",
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Pinned {DIST_BIN_PATH} ({len(raw)} B, sha256={sha256[:16]}...) in {MANIFEST_PATH}")
    return 0


def regenerate() -> int:
    """Regenerate data/abrs_hank_input.bin and write data/manifest.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw, m = compute_dataset_bytes()
    BIN_PATH.write_bytes(raw)
    sha256 = hashlib.sha256(raw).hexdigest()

    binary_artifact = None
    if DIST_BIN_PATH.is_file():
        braw = DIST_BIN_PATH.read_bytes()
        binary_artifact = {
            "path": "dist/ssj_arm64",
            "bytes": len(braw),
            "sha256": hashlib.sha256(braw).hexdigest(),
            "format": "ad-hoc signed standalone macOS ARM64 Mach-O executable (0 libc/libm calls)",
        }

    manifest = {
        "schema_version": "2.0",
        "data_provenance": "ABRS_STYLE_THEORETICAL_SPECIALIZATION_NOT_RAW_MICRODATA",
        "model_classification": "ABRS-style Log-Utility Fixed-Income Rigid-Price 1-Asset HANK Specialization",
        "disclaimer": (
            "This dataset contains deterministic grids, Markov transitions, and shock sequences "
            "for an authors'-own ABRS-style log-utility, fixed-income, rigid-price 1-Asset HANK "
            "specialization (Intertemporal Keynesian Cross closure). It is NOT raw empirical "
            "household survey microdata, and it is NOT the published ABRS (2021, Econometrica "
            "Table B.II / hank.py) endogenous-labor NKPC calibration; exact differences are "
            "documented in abrs_table_b2_comparison below."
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
        "abrs_table_b2_comparison": {
            "bond_supply_B": {
                "abrs_published_table_b2": 5.6,
                "this_repo": 1.4,
                "note": "ABRS sets B = 5.6 quarterly GDP (1.4 annual GDP); this specialization uses B = 1.4 quarterly GDP (0.35 annual GDP).",
            },
            "inverse_eis_sigma": {
                "abrs_published_table_b2": 2.0,
                "this_repo": 1.0,
                "note": "Log utility u'(c) = c^-1 enables exact IEEE-754 fdiv.2d without transcendental pow().",
            },
            "labor_supply": {
                "abrs_published_table_b2": "endogenous (inverse Frisch = 2.0)",
                "this_repo": "fixed income (no labor block)",
            },
            "asset_grid_points_n_a": {
                "abrs_published_table_b2": 500,
                "this_repo": 128,
            },
            "a_max_and_T": {
                "abrs_published_table_b2": "a_max = 150, T = 300 (hank.ipynb)",
                "this_repo": "a_max = 500, T = 200",
            },
            "asset_grid_helper": {
                "sequence_jacobian_function": "grids.asset_grid (double-exponential; grids.agrid is pivoted log)",
            },
            "ge_closure": {
                "abrs_published_table_b2": "NKPC + Taylor monetary policy rule",
                "this_repo": "rigid-price real-rate Intertemporal Keynesian Cross (I - J^{C,Y}) dY = rhs",
            },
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
            "n_a": m["n_a"],
            "n_e": m["n_e"],
            "T": m["T"],
            "a_min": m["a_min"],
            "a_max": m["a_max"],
            "asset_grid_type": "double_exponential_grids_asset_grid",
            "rho_e": m["rho_e"],
            "sigma_e": m["sigma_e"],
            "sigma_crra": m["sigma_crra"],
            "r_ss": m["r_ss"],
            "Y_ss": m["Y_ss"],
            "B_ss": m["B_ss"],
            "Z_ss": m["Z_ss"],
            "beta_calibrated": m["beta_star"],
            "tol_egm": m["tol_egm"],
            "tol_dist": m["tol_dist"],
            "h_fd": m["h_fd"],
            "mon_shock_impact_quarterly": m["mon_shock_impact"],
            "mon_shock_persistence": m["mon_shock_rho"],
            "fisc_debt_impact_gdp": m["fisc_debt_impact"],
            "fisc_debt_persistence": m["fisc_debt_rho"],
        },
        "steady_state_verification": {
            "A_ss": m["A_ss"],
            "C_ss": m["C_ss"],
            "walras_residual_C_minus_Y": m["C_ss"] - m["Y_ss"],
            "asset_market_residual_A_minus_B": m["A_ss"] - m["B_ss"],
            "egm_iterations": m["egm_it"],
            "dist_iterations": m["dist_it"],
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
    if binary_artifact is not None:
        manifest["binary_artifact"] = binary_artifact

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {BIN_PATH} ({len(raw)} bytes, sha256={sha256[:16]}...)")
    print(f"Calibrated beta = {m['beta_star']:.16f}, A_ss = {m['A_ss']:.15f}, C_ss = {m['C_ss']:.15f}")
    print(f"Wrote {MANIFEST_PATH}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or regenerate ssj-silicon calibration input & manifest.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify",
        action="store_true",
        help="Read-only check of pinned data/abrs_hank_input.bin against data/manifest.json (default).",
    )
    group.add_argument(
        "--verify-binary",
        action="store_true",
        help="Read-only check of dist/ssj_arm64 against pinned binary_artifact in data/manifest.json.",
    )
    group.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate data/abrs_hank_input.bin and rewrite data/manifest.json.",
    )
    group.add_argument(
        "--pin-binary",
        action="store_true",
        help="Record current dist/ssj_arm64 byte size and SHA-256 into data/manifest.json.",
    )
    args = parser.parse_args()

    if args.regenerate:
        return regenerate()
    if args.pin_binary:
        return pin_binary_hash()
    if args.verify_binary:
        return verify_binary_hash()
    return verify_pinned(check_recompute=True)


if __name__ == "__main__":
    sys.exit(main())
