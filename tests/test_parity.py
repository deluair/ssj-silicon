"""End-to-end numerical parity and economic identity tests for ssj-silicon."""

from __future__ import annotations

import pathlib
import re
import subprocess
import tempfile

import numpy as np

from baselines.python.ssj_oracle import (
    egm_step,
    forward_step,
    get_lottery,
    load_input,
    load_output,
    solve_ssj_python,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
INPUT_BIN = ROOT / "data" / "abrs_hank_input.bin"
ARM_BIN = ROOT / "dist" / "ssj_arm64"
C_BIN = ROOT / "baselines" / "c" / "ssj_c"


def test_full_parity_class_a_arm64_vs_c_and_python() -> None:
    assert ARM_BIN.is_file(), "dist/ssj_arm64 must be built before running parity tests"
    assert C_BIN.is_file(), "baselines/c/ssj_c must be compiled before running parity tests"

    inp = load_input(INPUT_BIN)
    py_out, _ = solve_ssj_python(inp)

    with tempfile.TemporaryDirectory() as td:
        arm_out_path = pathlib.Path(td) / "arm.bin"
        c_out_path = pathlib.Path(td) / "c.bin"

        arm_proc = subprocess.run(
            [str(ARM_BIN), str(INPUT_BIN), str(arm_out_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [str(C_BIN), str(INPUT_BIN), str(c_out_path)],
            check=True,
            capture_output=True,
            text=True,
        )

        arm_out = load_output(arm_out_path)
        c_out = load_output(c_out_path)

    # Verify 17-digit scientific output and monotonic timing in stdout
    assert re.search(r"A_ss\s*=\s*\d\.\d{16}e[+-]\d{2,3}", arm_proc.stdout) is not None
    assert "ticks" in arm_proc.stdout and "freq=" in arm_proc.stdout
    assert arm_out.ticks_total > 0 and arm_out.cntfrq_hz > 0

    # Verify identical iteration counts across all three implementations
    assert arm_out.egm_iters == c_out.egm_iters and arm_out.egm_iters == py_out.egm_iters
    assert arm_out.dist_iters == c_out.dist_iters and arm_out.dist_iters == py_out.dist_iters

    # Strict Parity Class A (< 1e-10 vs Python, < 1e-13 vs C) on ALL 12 tensors using AND
    tensors = [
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
    for name in tensors:
        a = getattr(arm_out, name)
        c = getattr(c_out, name)
        p = getattr(py_out, name)
        err_c = float(np.max(np.abs(a - c)))
        err_p = float(np.max(np.abs(a - p)))
        rel_p = err_p / max(1.0, float(np.max(np.abs(p))))
        assert err_c < 1e-13 and err_p < 1e-10 and rel_p < 1e-10, (
            f"Parity violation on {name}: err_c={err_c:.3e}, err_py={err_p:.3e}, rel_py={rel_p:.3e}"
        )

    # Economic & Walras' Law checks (steady state + general equilibrium)
    assert abs(arm_out.A_ss - inp.B_ss) < 1e-11 and abs(arm_out.C_ss - 1.0) < 1e-11
    assert float(np.sum(arm_out.D_ss)) > 0.999999999999 and float(np.sum(arm_out.D_ss)) < 1.000000000001
    assert abs(float(np.max(np.abs(arm_out.dA_mon[:100])))) < 1e-7
    dB_fisc = 0.01 * (0.8 ** np.arange(inp.T))
    assert float(np.max(np.abs(arm_out.dA_fisc[:100] - dB_fisc[:100]))) < 1e-7
    # Non-Ricardian HANK fiscal amplification and expansionary monetary policy sign checks
    assert arm_out.dY_mon[0] > 0.005 and arm_out.dY_fisc[0] > 0.003


def test_fake_news_jacobian_matches_bruteforce_sequence_perturbation() -> None:
    """Verify ABRS Fake-News column J^{C,Y}_{:, 10} matches full nonlinear sequence perturbation."""
    inp = load_input(INPUT_BIN)
    with tempfile.TemporaryDirectory() as td:
        arm_out_path = pathlib.Path(td) / "arm.bin"
        subprocess.run(
            [str(ARM_BIN), str(INPUT_BIN), str(arm_out_path)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        arm_out = load_output(arm_out_path)

    # Reconstruct Va_ss from c_ss
    Va_ss = (1.0 + inp.r_ss) / arm_out.c_ss
    s_test = 10
    h_small = 1e-6  # small perturbation to suppress O(h) nonlinear cross terms
    T = inp.T
    a_seq = [None] * T
    c_seq = [None] * T
    Va = Va_ss.copy()
    for t in range(T - 1, -1, -1):
        Z_t = inp.Z_ss + (h_small if t == s_test else 0.0)
        Va, a_p, c_p = egm_step(Va, inp.a_grid, inp.e_grid, inp.Pi, inp.beta, inp.r_ss, Z_t)
        a_seq[t] = a_p
        c_seq[t] = c_p

    D = arm_out.D_ss.copy()
    dC_bf = np.empty(T, dtype=np.float64)
    for t in range(T):
        dC_bf[t] = (float(np.sum(D * c_seq[t])) - arm_out.C_ss) / h_small
        idx_t, w_t = get_lottery(a_seq[t], inp.a_grid)
        D = forward_step(D, idx_t, w_t, inp.PiT)

    # Tolerance reflects O(h_fd) = O(1e-4) linearization between h=1e-4 and h=1e-6
    max_diff = float(np.max(np.abs(dC_bf - arm_out.J_CY[:, s_test])))
    assert max_diff < 5e-5 and float(dC_bf[s_test]) > 0.30, (
        f"Fake-News vs brute-force mismatch at s={s_test}: max_diff={max_diff:.3e}"
    )
