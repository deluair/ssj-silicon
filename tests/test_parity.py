"""End-to-end numerical parity, economic identity, and runtime safety tests for ssj-silicon."""

from __future__ import annotations

import pathlib
import re
import struct
import subprocess
import tempfile

import numpy as np

from baselines.python.ssj_oracle import (
    INPUT_MAGIC,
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
C_SIMD_BIN = ROOT / "baselines" / "c" / "ssj_c_simd"
C_1X4_BIN = ROOT / "baselines" / "c" / "ssj_c"


def test_full_parity_class_a_arm64_vs_c_and_python() -> None:
    assert ARM_BIN.is_file(), "dist/ssj_arm64 must be built before running parity tests"
    assert C_SIMD_BIN.is_file(), "baselines/c/ssj_c_simd must be compiled before running parity tests"
    assert C_1X4_BIN.is_file(), "baselines/c/ssj_c must be compiled before running parity tests"

    inp = load_input(INPUT_BIN)
    py_out, _ = solve_ssj_python(inp)

    with tempfile.TemporaryDirectory() as td:
        arm_out_path = pathlib.Path(td) / "arm.bin"
        csimd_out_path = pathlib.Path(td) / "csimd.bin"
        c1x4_out_path = pathlib.Path(td) / "c1x4.bin"

        arm_proc = subprocess.run(
            [str(ARM_BIN), str(INPUT_BIN), str(arm_out_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        subprocess.run(
            [str(C_SIMD_BIN), str(INPUT_BIN), str(csimd_out_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        subprocess.run(
            [str(C_1X4_BIN), str(INPUT_BIN), str(c1x4_out_path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )

        arm_out = load_output(arm_out_path)
        csimd_out = load_output(csimd_out_path)
        c1x4_out = load_output(c1x4_out_path)

    # Verify 17-digit scientific output and monotonic timing in stdout
    assert re.search(r"A_ss\s*=\s*\d\.\d{16}e[+-]\d{2,3}", arm_proc.stdout) is not None
    assert "ticks" in arm_proc.stdout and "freq=" in arm_proc.stdout
    assert arm_out.ticks_total > 0 and arm_out.cntfrq_hz > 0

    # Verify identical iteration counts across all four implementations
    assert (
        arm_out.egm_iters == csimd_out.egm_iters
        and arm_out.egm_iters == c1x4_out.egm_iters
        and arm_out.egm_iters == py_out.egm_iters
    )
    assert (
        arm_out.dist_iters == csimd_out.dist_iters
        and arm_out.dist_iters == c1x4_out.dist_iters
        and arm_out.dist_iters == py_out.dist_iters
    )

    # Strict Parity Class A across ALL 12 tensors using AND:
    #   < 1e-13 max_abs vs both strict -O3 C implementations (4x4 NEON & 1x4)
    #   < 1e-10 max_abs and < 1e-9 l_inf relative error vs independent Python NumPy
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
        cs = getattr(csimd_out, name)
        c1 = getattr(c1x4_out, name)
        p = getattr(py_out, name)
        err_csimd = float(np.max(np.abs(a - cs)))
        err_c1x4 = float(np.max(np.abs(a - c1)))
        err_p = float(np.max(np.abs(a - p)))
        assert err_csimd < 1e-13 and err_c1x4 < 1e-13 and err_p < 1e-10, (
            f"Absolute parity violation on {name}: err_csimd={err_csimd:.3e}, "
            f"err_c1x4={err_c1x4:.3e}, err_py={err_p:.3e}"
        )
        # dA_mon is identically zero in equilibrium (Walras' Law); relative error applies to non-zero tensors
        if name != "dA_mon":
            rel_linf_p = err_p / max(float(np.max(np.abs(p))), 1e-15)
            assert rel_linf_p < 1e-9, (
                f"Relative l_inf parity violation on {name}: err_py={err_p:.3e}, rel_linf_py={rel_linf_p:.3e}"
            )

    # Economic & Walras' Law checks (steady state + FULL-HORIZON t < 200 general equilibrium)
    assert abs(arm_out.A_ss - inp.B_ss) < 1e-11 and abs(arm_out.C_ss - 1.0) < 1e-11
    assert 0.999999999999 < float(np.sum(arm_out.D_ss)) < 1.000000000001

    # Verify borrowing-constrained policy share (44.93%) is strictly distinct from a_t == a_min mass (45.74%)
    constrained_policy_share = float(np.sum(arm_out.D_ss[arm_out.a_ss <= inp.a_grid[0]]))
    zero_current_asset_mass = float(np.sum(arm_out.D_ss[:, 0]))
    assert 0.449 < constrained_policy_share < 0.450, f"Unexpected constrained policy share: {constrained_policy_share}"
    assert 0.457 < zero_current_asset_mass < 0.458, f"Unexpected zero-current-asset mass: {zero_current_asset_mass}"
    assert constrained_policy_share < zero_current_asset_mass

    # Full-horizon t < T (all 200 quarters) GE Walras residuals
    dB_fisc = 0.01 * (0.8 ** np.arange(inp.T))
    assert float(np.max(np.abs(arm_out.dA_mon))) < 1e-8
    assert float(np.max(np.abs(arm_out.dA_fisc - dB_fisc))) < 1e-8
    # Non-Ricardian HANK fiscal amplification and expansionary monetary policy sign checks
    assert arm_out.dY_mon[0] > 0.005 and arm_out.dY_fisc[0] > 0.003


def test_fake_news_jacobians_match_bruteforce_sequence_perturbation() -> None:
    """Verify ABRS Fake-News columns for BOTH Y and r shocks match nonlinear sequence perturbations."""
    inp = load_input(INPUT_BIN)
    with tempfile.TemporaryDirectory() as td:
        arm_out_path = pathlib.Path(td) / "arm.bin"
        subprocess.run(
            [str(ARM_BIN), str(INPUT_BIN), str(arm_out_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            timeout=10,
        )
        arm_out = load_output(arm_out_path)

    Va_ss = (1.0 + inp.r_ss) / arm_out.c_ss
    s_test = 10
    h_small = 1e-6
    T = inp.T

    for shock_r, j_c_ref, j_a_ref in [
        (False, arm_out.J_CY[:, s_test], arm_out.J_AY[:, s_test]),
        (True, arm_out.J_Cr[:, s_test], arm_out.J_Ar[:, s_test]),
    ]:
        a_seq = [None] * T
        c_seq = [None] * T
        Va = Va_ss.copy()
        for t in range(T - 1, -1, -1):
            r_t = inp.r_ss + (h_small if (t == s_test and shock_r) else 0.0)
            Z_t = inp.Z_ss + (h_small if (t == s_test and not shock_r) else 0.0)
            Va, a_p, c_p = egm_step(Va, inp.a_grid, inp.e_grid, inp.Pi, inp.beta, r_t, Z_t)
            a_seq[t] = a_p
            c_seq[t] = c_p

        D = arm_out.D_ss.copy()
        dC_bf = np.empty(T, dtype=np.float64)
        dA_bf = np.empty(T, dtype=np.float64)
        for t in range(T):
            dC_bf[t] = (float(np.sum(D * c_seq[t])) - arm_out.C_ss) / h_small
            dA_bf[t] = (float(np.sum(D * a_seq[t])) - arm_out.A_ss) / h_small
            idx_t, w_t = get_lottery(a_seq[t], inp.a_grid)
            D = forward_step(D, idx_t, w_t, inp.PiT)

        diff_c = float(np.max(np.abs(dC_bf - j_c_ref)))
        diff_a = float(np.max(np.abs(dA_bf - j_a_ref)))
        tol = 5e-5 if not shock_r else 1e-3
        assert diff_c < tol and diff_a < tol, (
            f"Fake-News vs brute-force mismatch (shock_r={shock_r}, s={s_test}): "
            f"diff_c={diff_c:.3e}, diff_a={diff_a:.3e}"
        )


def _patch_input_header(raw: bytes, **overrides: int | float) -> bytes:
    fields = list(struct.unpack_from("<6Q8d2Q", raw, 0))
    idx_map = {
        "magic": 0,
        "n_a": 1,
        "n_e": 2,
        "T": 3,
        "max_egm_iter": 4,
        "max_dist_iter": 5,
        "beta": 6,
        "r_ss": 7,
        "Z_ss": 8,
        "B_ss": 9,
        "tol_egm": 10,
        "tol_dist": 11,
        "h_fd": 12,
    }
    for k, v in overrides.items():
        fields[idx_map[k]] = v
    return struct.pack("<6Q8d2Q", *fields) + raw[128:]


def test_runtime_safety_guards_malformed_inputs() -> None:
    """Verify ARM64 and both C binaries reject malformed, truncated, odd, and non-convergent inputs cleanly."""
    valid_raw = INPUT_BIN.read_bytes()
    binaries = [ARM_BIN, C_SIMD_BIN, C_1X4_BIN]

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        out_p = td_p / "out.bin"

        # 1. Missing CLI args -> exit code 1
        for b in binaries:
            proc = subprocess.run([str(b)], capture_output=True, timeout=5)
            assert proc.returncode == 1, f"{b.name} missing args returned {proc.returncode}"

        # 2. Missing file -> exit code 2
        for b in binaries:
            proc = subprocess.run([str(b), str(td_p / "nope.bin"), str(out_p)], capture_output=True, timeout=5)
            assert proc.returncode == 2, f"{b.name} missing file returned {proc.returncode}"

        # Malformed input files that must exit with code 2 (no hang, no SIGSEGV)
        bad_cases: list[tuple[str, bytes, int]] = [
            ("short_64b", valid_raw[:64], 2),
            ("bad_magic", _patch_input_header(valid_raw, magic=0xDEADBEEF), 2),
            ("truncated_payload", valid_raw[:1000], 2),
            ("odd_na", _patch_input_header(valid_raw, n_a=127), 2),
            ("odd_T", _patch_input_header(valid_raw, T=199), 2),
            ("small_T_10", _patch_input_header(valid_raw, T=10), 2),
            ("small_na_2", _patch_input_header(valid_raw, n_a=2), 2),
            ("overflow_dims", _patch_input_header(valid_raw, n_a=1 << 30, n_e=1 << 30), 2),
            ("nan_tol_egm", _patch_input_header(valid_raw, tol_egm=float("nan")), 2),
            ("zero_h_fd", _patch_input_header(valid_raw, h_fd=0.0), 2),
            ("egm_no_converge", _patch_input_header(valid_raw, max_egm_iter=1), 7),
            ("dist_no_converge", _patch_input_header(valid_raw, max_dist_iter=1), 8),
        ]

        for name, payload, expected_rc in bad_cases:
            bad_path = td_p / f"{name}.bin"
            bad_path.write_bytes(payload)
            for b in binaries:
                proc = subprocess.run([str(b), str(bad_path), str(out_p)], capture_output=True, timeout=5)
                assert proc.returncode == expected_rc, (
                    f"{b.name} on {name}: expected exit {expected_rc}, got {proc.returncode}"
                )

        # Unwritable output path -> exit code 4
        unwritable = td_p / "nonexistent_dir" / "out.bin"
        for b in binaries:
            proc = subprocess.run([str(b), str(INPUT_BIN), str(unwritable)], capture_output=True, timeout=5)
            assert proc.returncode == 4, f"{b.name} unwritable output returned {proc.returncode}"
        _ = INPUT_MAGIC
