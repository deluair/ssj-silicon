#!/usr/bin/env python3
"""Raw ARM64 + 128-bit NEON machine-code emitter for `dist/ssj_arm64`.

Zero compiler, zero assembler, zero linker, zero libc/libm calls (`nm -u` empty):
emits a standalone ad-hoc signed macOS ARM64 Mach-O executable directly from Python stdlib.

Implements an ABRS-style (Auclert, Bardoczy, Rognlie & Straub 2021, Econometrica)
log-utility, fixed-income, rigid-price 1-Asset HANK Sequence-Space Jacobian specialization:
  1. Steady-state Carroll (2006) EGM + Young (2010) lottery stationary distribution D_ss
  2. ABRS (2021) Fake-News Algorithm (backward impulses, expectation vectors,
     4x4 register-blocked 128-bit NEON FP64 GEMM for F_{t,s}, recursive accumulation J_{t,s})
  3. General Equilibrium linearized 1-Asset HANK Intertemporal Keynesian Cross solve
     via partial-pivoting NEON LU factorization for monetary & fiscal transfer shocks
  4. 17-digit scientific stdout summary (guarded against NaN/Inf) + cntvct_el0/cntfrq_el0 timing
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

INPUT_MAGIC = 0x53534A315F41524D
OUTPUT_MAGIC = 0x53534A4F55543031

# Context struct layout (pointed to by x19 throughout execution)
CTX_IN_PTR = 0
CTX_OUT_PATH = 8
CTX_N_A = 16
CTX_N_E = 24
CTX_T = 32
CTX_N = 40
CTX_A_GRID = 48
CTX_E_GRID = 56
CTX_PI_SS = 64
CTX_PI = 72
CTX_PIT = 80
CTX_DR_MON = 88
CTX_NEG_DT = 96
CTX_OUT_BUF = 104
CTX_OUT_SIZE = 112
CTX_A_SS = 120
CTX_C_SS = 128
CTX_D_SS = 136
CTX_F_CY = 144
CTX_J_CR = 152
CTX_J_AR = 160
CTX_J_CY = 168
CTX_J_AY = 176
CTX_DY_MON = 184
CTX_DA_MON = 192
CTX_DY_FISC = 200
CTX_DA_FISC = 208
CTX_VA_SS = 216
CTX_VA_TMP = 224
CTX_A_TMP = 232
CTX_C_TMP = 240
CTX_SCRATCH = 248
CTX_D_TMP = 256
CTX_IDX_SS = 264
CTX_W_SS = 272
CTX_IDX_TMP = 280
CTX_W_TMP = 288
CTX_E_C = 296
CTX_E_A = 304
CTX_DD_R = 312
CTX_DD_Y = 320
CTX_DC_R = 328
CTX_DA_R = 336
CTX_DC_Y = 344
CTX_DA_Y = 352
CTX_F_TMP = 360
CTX_H_U = 368
CTX_PIV = 376
CTX_RHS_MON = 384
CTX_RHS_FISC = 392
CTX_VEC_TMP = 400
CTX_BETA = 408
CTX_R_SS = 416
CTX_Z_SS = 424
CTX_B_SS = 432
CTX_TOL_EGM = 440
CTX_TOL_DIST = 448
CTX_H_FD = 456
CTX_MAX_EGM = 464
CTX_MAX_DIST = 472
CTX_CNTFRQ = 480
CTX_T0 = 488
CTX_T1 = 496
CTX_T2 = 504
CTX_BYTES = 512


def emit_print_f64_17_subroutine(asm: Arm64Asm, fn_label: str = "_print_f64_17") -> None:
    """Print D0 to stdout with 17 decimal digits in scientific form `[-]d.dddddddddddddddde[+-]dd`.

    Pure ARM64 (zero libc). Guards NaN/+Inf/-Inf via IEEE-754 exponent inspection so the
    scaling loops can never hang. Iterative base-10 scaling is accurate to ~1-2 ULP in the
    17th displayed digit (not a full Ryu/Dragonbox correctly-rounded formatter).
    Preserves x19-x28, FP, LR; clobbers x0-x16, d0-d5.
    """
    c_zero = asm.add_f64_const(f"{fn_label}_zero", 0.0)
    c_one = asm.add_f64_const(f"{fn_label}_one", 1.0)
    c_ten = asm.add_f64_const(f"{fn_label}_ten", 10.0)
    c_1e16 = asm.add_f64_const(f"{fn_label}_1e16", 1e16)
    c_1e8 = asm.add_f64_const(f"{fn_label}_1e8", 1e8)
    c_1em8 = asm.add_f64_const(f"{fn_label}_1em8", 1e-8)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)  # buffer at [SP .. SP+63]

    # Cursor x14 starts at SP (valid ADD X14, SP, #0 stack-buffer address)
    asm.add_imm(14, SP, 0)

    # Guard IEEE-754 NaN / +Inf / -Inf (exponent bits [62:52] == 0x7FF)
    asm.fmov_x_d(7, 0)
    asm.ubfx(8, 7, 52, 11)
    asm.cmp_imm(8, 0x7FF)
    finite_lbl = f"{fn_label}_finite"
    asm.b_cond("ne", finite_lbl)
    asm.lsl_imm(6, 7, 12)
    inf_lbl = f"{fn_label}_is_inf"
    asm.cbz(6, inf_lbl)
    asm.movz(6, ord("N"))
    asm.strb_post(6, 14, 1)
    asm.movz(6, ord("a"))
    asm.strb_post(6, 14, 1)
    asm.movz(6, ord("N"))
    asm.strb_post(6, 14, 1)
    asm.b(f"{fn_label}_flush")
    asm.label(inf_lbl)
    pos_inf_lbl = f"{fn_label}_pos_inf"
    asm.tbz(7, 63, pos_inf_lbl)
    asm.movz(6, ord("-"))
    asm.strb_post(6, 14, 1)
    asm.b(f"{fn_label}_inf_txt")
    asm.label(pos_inf_lbl)
    asm.movz(6, ord("+"))
    asm.strb_post(6, 14, 1)
    asm.label(f"{fn_label}_inf_txt")
    asm.movz(6, ord("I"))
    asm.strb_post(6, 14, 1)
    asm.movz(6, ord("n"))
    asm.strb_post(6, 14, 1)
    asm.movz(6, ord("f"))
    asm.strb_post(6, 14, 1)
    asm.b(f"{fn_label}_flush")
    asm.label(finite_lbl)

    # Check zero
    asm.fcmp_d_zero(0)
    nz_lbl = f"{fn_label}_nz"
    asm.b_cond("ne", nz_lbl)
    # Write "0.0000000000000000e+00"
    asm.movz(7, ord("0"))
    asm.strb_post(7, 14, 1)
    asm.movz(7, ord("."))
    asm.strb_post(7, 14, 1)
    asm.movz(8, 16)
    asm.movz(7, ord("0"))
    z_loop = f"{fn_label}_zloop"
    asm.label(z_loop)
    asm.strb_post(7, 14, 1)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", z_loop)
    asm.movz(7, ord("e"))
    asm.strb_post(7, 14, 1)
    asm.movz(7, ord("+"))
    asm.strb_post(7, 14, 1)
    asm.movz(7, ord("0"))
    asm.strb_post(7, 14, 1)
    asm.strb_post(7, 14, 1)
    asm.b(f"{fn_label}_flush")

    asm.label(nz_lbl)
    # Sign
    pos_lbl = f"{fn_label}_pos"
    asm.b_cond("gt", pos_lbl)
    asm.movz(7, ord("-"))
    asm.strb_post(7, 14, 1)
    asm.fneg_d(0, 0)
    asm.label(pos_lbl)

    # Normalize d0 into [1.0, 10.0), tracking signed exponent in x9
    asm.movz(9, 0)
    asm.ldr_d_lit(1, c_1e8)
    asm.ldr_d_lit(2, c_1em8)
    asm.ldr_d_lit(3, c_ten)
    asm.ldr_d_lit(4, c_one)

    # Fast scale down by 1e8 while d0 >= 1e8
    dn8_loop = f"{fn_label}_dn8"
    dn8_done = f"{fn_label}_dn8_done"
    asm.label(dn8_loop)
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", dn8_done)
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(9, 9, 8)
    asm.b(dn8_loop)
    asm.label(dn8_done)

    # Fast scale up by 1e8 while d0 < 1e-8
    up8_loop = f"{fn_label}_up8"
    up8_done = f"{fn_label}_up8_done"
    asm.label(up8_loop)
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", up8_done)
    asm.fmul_d(0, 0, 1)
    asm.sub_imm(9, 9, 8)
    asm.b(up8_loop)
    asm.label(up8_done)

    # Fine scale down by 10 while d0 >= 10.0
    dn1_loop = f"{fn_label}_dn1"
    dn1_done = f"{fn_label}_dn1_done"
    asm.label(dn1_loop)
    asm.fcmp_d(0, 3)
    asm.b_cond("lt", dn1_done)
    asm.fdiv_d(0, 0, 3)
    asm.add_imm(9, 9, 1)
    asm.b(dn1_loop)
    asm.label(dn1_done)

    # Fine scale up by 10 while d0 < 1.0
    up1_loop = f"{fn_label}_up1"
    up1_done = f"{fn_label}_up1_done"
    asm.label(up1_loop)
    asm.fcmp_d(0, 4)
    asm.b_cond("ge", up1_done)
    asm.fmul_d(0, 0, 3)
    asm.sub_imm(9, 9, 1)
    asm.b(up1_loop)
    asm.label(up1_done)

    # Scale by 1e16 and round to nearest integer (17 significant digits in x10)
    asm.ldr_d_lit(5, c_1e16)
    asm.fmul_d(0, 0, 5)
    asm.fcvtns_x_d(10, 0)

    # Handle carry: if x10 >= 10^17, divide by 10 and inc exponent
    asm.mov_imm64(11, 100_000_000_000_000_000)
    asm.cmp(10, 11)
    no_carry = f"{fn_label}_nocarry"
    asm.b_cond("lt", no_carry)
    asm.movz(12, 10)
    asm.udiv(10, 10, 12)
    asm.add_imm(9, 9, 1)
    asm.label(no_carry)

    # Extract 17 decimal digits into SP+40..SP+56 (backwards)
    asm.add_imm(13, SP, 57)
    asm.movz(15, 10)
    asm.movz(8, 17)
    dig_loop = f"{fn_label}_dig"
    asm.label(dig_loop)
    asm.udiv(6, 10, 15)
    asm.msub(7, 6, 15, 10)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(13, 13, 1)
    asm.strb(7, 13, 0)
    asm.mov(10, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", dig_loop)

    # Emit first digit, '.', remaining 16 digits
    asm.ldrb(7, 13, 0)
    asm.strb_post(7, 14, 1)
    asm.movz(7, ord("."))
    asm.strb_post(7, 14, 1)
    asm.movz(8, 1)
    copy_dig = f"{fn_label}_copydig"
    asm.label(copy_dig)
    asm.ldrb_reg(7, 13, 8)
    asm.strb_post(7, 14, 1)
    asm.add_imm(8, 8, 1)
    asm.cmp_imm(8, 17)
    asm.b_cond("lt", copy_dig)

    # Emit 'e' and sign of exponent
    asm.movz(7, ord("e"))
    asm.strb_post(7, 14, 1)
    asm.cmp_imm(9, 0)
    exp_pos = f"{fn_label}_epos"
    asm.b_cond("ge", exp_pos)
    asm.movz(7, ord("-"))
    asm.strb_post(7, 14, 1)
    asm.neg(9, 9)
    asm.b(f"{fn_label}_edig")
    asm.label(exp_pos)
    asm.movz(7, ord("+"))
    asm.strb_post(7, 14, 1)

    asm.label(f"{fn_label}_edig")
    # Print 2-digit (or 3-digit if >= 100) exponent
    asm.movz(15, 100)
    asm.cmp(9, 15)
    exp_two = f"{fn_label}_e2"
    asm.b_cond("lt", exp_two)
    asm.udiv(6, 9, 15)
    asm.msub(9, 6, 15, 9)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 14, 1)
    asm.label(exp_two)
    asm.movz(15, 10)
    asm.udiv(6, 9, 15)
    asm.msub(7, 6, 15, 9)
    asm.add_imm(6, 6, 48)
    asm.add_imm(7, 7, 48)
    asm.strb_post(6, 14, 1)
    asm.strb_post(7, 14, 1)

    # Flush buffer [SP .. x14)
    asm.label(f"{fn_label}_flush")
    asm.add_imm(1, SP, 0)
    asm.sub(2, 14, 1)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
    _ = c_zero


def emit_matmul_small_left(asm: Arm64Asm) -> None:
    """_matmul_small_left(x0=out, x1=M, x2=X, d0=scale).

    Computes out[n_e, n_a] = scale * (M[n_e, n_e] @ X[n_e, n_a]) with 4-wide NEON (2x Q-regs).
    Assumes n_a >= 2 and n_a % 2 == 0. Uses n_e, n_a from x19.
    Preserves x19-x28, FP, LR.
    """
    asm.label("_matmul_small_left")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr(4, 19, CTX_N_E)  # x4 = n_e
    asm.ldr(5, 19, CTX_N_A)  # x5 = n_a
    asm.lsl_imm(6, 5, 3)     # x6 = n_a * 8 (row stride of X and out in bytes)

    asm.movz(7, 0)  # j = 0
    j_loop = "_msl_j"
    j_done = "_msl_j_done"
    asm.label(j_loop)
    asm.cmp(7, 4)
    asm.b_cond("ge", j_done)

    # x8 = out_j = out + j * row_bytes
    asm.madd(8, 7, 6, 0)
    # x9 = M_j = M + j * n_e * 8
    asm.mul(9, 7, 4)
    asm.add(9, 1, 9, shift_lsl=3)

    # k = 0 initialization: out_j[i] = (scale * M[j, 0]) * X[0, i]
    asm.ldr_d(1, 9, 0)
    asm.fmul_d(1, 1, 0)
    asm.dup_2d_elem0(1, 1)  # v1.2d = scale * M[j, 0]

    asm.mov(10, 8)  # dst ptr
    asm.mov(11, 2)  # X[0] ptr
    asm.mov(12, 5)  # rem = n_a
    k0_4 = "_msl_k0_4"
    k0_2 = "_msl_k0_2"
    k0_done = "_msl_k0_done"
    asm.label(k0_4)
    asm.cmp_imm(12, 4)
    asm.b_cond("lt", k0_2)
    asm.ldp_q_post(2, 3, 11, 32)
    asm.fmul_2d(2, 2, 1)
    asm.fmul_2d(3, 3, 1)
    asm.stp_q_post(2, 3, 10, 32)
    asm.sub_imm(12, 12, 4)
    asm.b(k0_4)
    asm.label(k0_2)
    asm.cbz(12, k0_done)
    asm.ldr_q_post(2, 11, 16)
    asm.fmul_2d(2, 2, 1)
    asm.str_q_post(2, 10, 16)
    asm.label(k0_done)

    # k = 1 .. n_e - 1 accumulation: out_j[i] += (scale * M[j, k]) * X[k, i]
    asm.movz(13, 1)
    k_loop = "_msl_k"
    k_done = "_msl_k_done"
    asm.label(k_loop)
    asm.cmp(13, 4)
    asm.b_cond("ge", k_done)

    asm.ldr_d_reg_lsl3(1, 9, 13)
    asm.fmul_d(1, 1, 0)
    asm.dup_2d_elem0(1, 1)  # v1.2d = scale * M[j, k]

    asm.mov(10, 8)         # out_j
    asm.madd(11, 13, 6, 2) # X + k * row_bytes
    asm.mov(12, 5)         # rem = n_a

    kk_4 = "_msl_kk_4"
    kk_2 = "_msl_kk_2"
    kk_done = "_msl_kk_done"
    asm.label(kk_4)
    asm.cmp_imm(12, 4)
    asm.b_cond("lt", kk_2)
    asm.ldp_q(2, 3, 10, 0)
    asm.ldp_q_post(4, 5, 11, 32)
    asm.fmla_2d(2, 4, 1)
    asm.fmla_2d(3, 5, 1)
    asm.stp_q_post(2, 3, 10, 32)
    asm.sub_imm(12, 12, 4)
    asm.b(kk_4)
    asm.label(kk_2)
    asm.cbz(12, kk_done)
    asm.ldr_q(2, 10, 0)
    asm.ldr_q_post(4, 11, 16)
    asm.fmla_2d(2, 4, 1)
    asm.str_q_post(2, 10, 16)
    asm.label(kk_done)

    asm.add_imm(13, 13, 1)
    asm.b(k_loop)
    asm.label(k_done)

    asm.add_imm(7, 7, 1)
    asm.b(j_loop)
    asm.label(j_done)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_egm_step(asm: Arm64Asm, c_one_2d: str, c_one: str) -> None:
    """_egm_step(x0=Va_out, x1=a_pol, x2=c_pol, x3=Va_next, d0=r, d1=Z).

    Carroll (2006) EGM backward step with NEON W=beta*Pi@Va_next, NEON m_endog=1/W+a_grid,
    and two-pointer O(n_a) monotone linear interpolation.
    Preserves x19-x28, d8-d15, FP, LR.
    """
    asm.label("_egm_step")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.sub_imm(SP, SP, 16)
    asm.stp_d(8, 9, SP, 0)

    # Save args
    asm.mov(20, 0)  # Va_out
    asm.mov(21, 1)  # a_pol
    asm.mov(22, 2)  # c_pol
    asm.fmov_d(8, 0)  # d8 = r
    asm.fmov_d(9, 1)  # d9 = Z

    # scratch = beta * (Pi @ Va_next)
    asm.ldr(0, 19, CTX_SCRATCH)
    asm.ldr(1, 19, CTX_PI)
    asm.mov(2, 3)  # Va_next
    asm.ldr_d(0, 19, CTX_BETA)
    asm.bl("_matmul_small_left")

    # Compute one_plus_r in d8
    asm.ldr_d_lit(0, c_one)
    asm.fadd_d(8, 8, 0)  # d8 = 1.0 + r

    asm.ldr(23, 19, CTX_N_E)     # x23 = n_e
    asm.ldr(24, 19, CTX_N_A)     # x24 = n_a
    asm.ldr(25, 19, CTX_A_GRID)  # x25 = a_grid
    asm.ldr_q_lit(7, c_one_2d)   # v7.2d = (1.0, 1.0)

    asm.movz(10, 0)  # j = 0
    j_loop = "_egm_j"
    j_done = "_egm_j_done"
    asm.label(j_loop)
    asm.cmp(10, 23)
    asm.b_cond("ge", j_done)

    # Row byte offset x11 = j * n_a * 8
    asm.mul(11, 10, 24)
    asm.lsl_imm(11, 11, 3)

    # m_endog ptr = scratch + x11 -> x0
    asm.ldr(0, 19, CTX_SCRATCH)
    asm.add(0, 0, 11)

    # NEON vectorized: m_endog[i] = 1.0 / W[i] + a_grid[i]
    asm.mov(1, 0)   # cur m_endog ptr
    asm.mov(2, 25)  # cur a_grid ptr
    asm.mov(3, 24)  # rem = n_a
    m_loop = "_egm_mendog"
    m_done = "_egm_mendog_done"
    asm.label(m_loop)
    asm.cbz(3, m_done)
    asm.ldr_q(0, 1, 0)
    asm.ldr_q_post(1, 2, 16)
    asm.fdiv_2d(0, 7, 0)
    asm.fadd_2d(0, 0, 1)
    asm.str_q_post(0, 1, 16)
    asm.sub_imm(3, 3, 2)
    asm.b(m_loop)
    asm.label(m_done)

    # Row pointers for a_pol, c_pol, Va_out
    asm.add(1, 21, 11)  # ap_j
    asm.add(2, 22, 11)  # cp_j
    asm.add(3, 20, 11)  # vo_j

    # Ze = Z * e_grid[j] -> d6
    asm.ldr(4, 19, CTX_E_GRID)
    asm.ldr_d_reg_lsl3(6, 4, 10)
    asm.fmul_d(6, 6, 9)

    # Load m_min = m_endog[0] (d4), m_max = m_endog[n_a - 1] (d5)
    asm.sub_imm(12, 24, 1)  # n_a - 1
    asm.sub_imm(13, 24, 2)  # n_a - 2
    asm.ldr_d(4, 0, 0)
    asm.ldr_d_reg_lsl3(5, 0, 12)

    # Two-pointer monotone interpolation: idx in x5, i in x6
    asm.movz(5, 0)
    asm.movz(6, 0)
    i_loop = "_egm_i"
    i_done = "_egm_i_done"
    asm.label(i_loop)
    asm.cmp(6, 24)
    asm.b_cond("ge", i_done)

    # m = (1 + r) * a_grid[i] + Ze -> d0
    asm.ldr_d_reg_lsl3(0, 25, 6)
    asm.fmadd_d(0, 8, 0, 6)

    # if m <= m_min: a_val = a_grid[0]
    asm.fcmp_d(0, 4)
    not_low = "_egm_not_low"
    store_a = "_egm_store_a"
    asm.b_cond("gt", not_low)
    asm.ldr_d(1, 25, 0)
    asm.b(store_a)

    # else if m >= m_max: a_val = a_grid[n_a - 1]
    asm.label(not_low)
    asm.fcmp_d(0, 5)
    not_high = "_egm_not_high"
    asm.b_cond("lt", not_high)
    asm.ldr_d_reg_lsl3(1, 25, 12)
    asm.b(store_a)

    # else: advance idx while idx < n_a - 2 and m_endog[idx + 1] < m
    asm.label(not_high)
    adv_loop = "_egm_adv"
    adv_done = "_egm_adv_done"
    asm.label(adv_loop)
    asm.cmp(5, 13)
    asm.b_cond("ge", adv_done)
    asm.add_imm(14, 5, 1)
    asm.ldr_d_reg_lsl3(2, 0, 14)
    asm.fcmp_d(2, 0)
    asm.b_cond("ge", adv_done)
    asm.mov(5, 14)
    asm.b(adv_loop)
    asm.label(adv_done)

    # Linear interpolation:
    # t = (m - m_endog[idx]) / (m_endog[idx+1] - m_endog[idx])
    # a_val = a_grid[idx] + t * (a_grid[idx+1] - a_grid[idx])
    asm.add_imm(14, 5, 1)
    asm.ldr_d_reg_lsl3(1, 0, 5)   # m0
    asm.ldr_d_reg_lsl3(2, 0, 14)  # m1
    asm.fsub_d(3, 0, 1)           # m - m0
    asm.fsub_d(2, 2, 1)           # m1 - m0
    asm.fdiv_d(3, 3, 2)           # t
    asm.ldr_d_reg_lsl3(1, 25, 5)  # a0
    asm.ldr_d_reg_lsl3(2, 25, 14) # a1
    asm.fsub_d(2, 2, 1)           # a1 - a0
    asm.fmadd_d(1, 3, 2, 1)       # d1 = a_val

    asm.label(store_a)
    asm.str_d_reg_lsl3(1, 1, 6)   # a_pol[j, i] = a_val
    asm.fsub_d(2, 0, 1)           # c_val = m - a_val
    asm.str_d_reg_lsl3(2, 2, 6)   # c_pol[j, i] = c_val
    asm.fdiv_d(3, 8, 2)           # Va = (1 + r) / c_val
    asm.str_d_reg_lsl3(3, 3, 6)   # Va_out[j, i] = Va

    asm.add_imm(6, 6, 1)
    asm.b(i_loop)
    asm.label(i_done)

    asm.add_imm(10, 10, 1)
    asm.b(j_loop)
    asm.label(j_done)

    asm.ldp_d(8, 9, SP, 0)
    asm.add_imm(SP, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_get_lottery(asm: Arm64Asm, c_zero: str, c_one: str) -> None:
    """_get_lottery(x0=idx_out, x1=w_out, x2=a_pol).

    Computes Young (2010) lottery bracket indices & weights in O(n_e * n_a).
    Preserves x19-x28, FP, LR.
    """
    asm.label("_get_lottery")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr(3, 19, CTX_N_E)     # n_e
    asm.ldr(4, 19, CTX_N_A)     # n_a
    asm.ldr(5, 19, CTX_A_GRID)  # a_grid
    asm.sub_imm(6, 4, 1)        # n_a - 1
    asm.sub_imm(7, 4, 2)        # n_a - 2

    asm.ldr_d(4, 5, 0)          # a_min = a_grid[0]
    asm.ldr_d_reg_lsl3(5, 5, 6) # a_max = a_grid[n_a - 1]
    asm.ldr_d_lit(6, c_zero)    # 0.0
    asm.ldr_d_lit(7, c_one)     # 1.0

    asm.movz(8, 0)  # j = 0
    j_loop = "_lot_j"
    j_done = "_lot_j_done"
    asm.label(j_loop)
    asm.cmp(8, 3)
    asm.b_cond("ge", j_done)

    # Row byte offset x9 = j * n_a * 8
    asm.mul(9, 8, 4)
    asm.lsl_imm(9, 9, 3)
    asm.add(10, 0, 9)  # io_j
    asm.add(11, 1, 9)  # wo_j
    asm.add(12, 2, 9)  # ap_j

    asm.movz(13, 0)  # k = 0
    asm.movz(14, 0)  # i = 0
    i_loop = "_lot_i"
    i_done = "_lot_i_done"
    asm.label(i_loop)
    asm.cmp(14, 4)
    asm.b_cond("ge", i_done)

    asm.ldr_d_reg_lsl3(0, 12, 14)  # a = ap_j[i]
    asm.fcmp_d(0, 4)               # a <= a_min?
    not_lo = "_lot_not_lo"
    store_iw = "_lot_store"
    asm.b_cond("gt", not_lo)
    asm.movz(15, 0)
    asm.fmov_d(1, 7)  # w = 1.0
    asm.b(store_iw)

    asm.label(not_lo)
    asm.fcmp_d(0, 5)  # a >= a_max?
    not_hi = "_lot_not_hi"
    asm.b_cond("lt", not_hi)
    asm.mov(15, 7)    # k = n_a - 2
    asm.fmov_d(1, 6)  # w = 0.0
    asm.b(store_iw)

    asm.label(not_hi)
    # Advance k while k < n_a - 2 and a_grid[k + 1] <= a
    fwd_loop = "_lot_fwd"
    fwd_done = "_lot_fwd_done"
    asm.label(fwd_loop)
    asm.cmp(13, 7)
    asm.b_cond("ge", fwd_done)
    asm.add_imm(15, 13, 1)
    asm.ldr_d_reg_lsl3(2, 5, 15)
    asm.fcmp_d(2, 0)
    asm.b_cond("gt", fwd_done)
    asm.mov(13, 15)
    asm.b(fwd_loop)
    asm.label(fwd_done)

    # Retreat k while k > 0 and a_grid[k] > a
    bwd_loop = "_lot_bwd"
    bwd_done = "_lot_bwd_done"
    asm.label(bwd_loop)
    asm.cbz(13, bwd_done)
    asm.ldr_d_reg_lsl3(2, 5, 13)
    asm.fcmp_d(2, 0)
    asm.b_cond("le", bwd_done)
    asm.sub_imm(13, 13, 1)
    asm.b(bwd_loop)
    asm.label(bwd_done)

    # w = clamp((a_grid[k+1] - a) / (a_grid[k+1] - a_grid[k]), 0.0, 1.0)
    asm.add_imm(15, 13, 1)
    asm.ldr_d_reg_lsl3(2, 5, 13)  # a_lo
    asm.ldr_d_reg_lsl3(3, 5, 15)  # a_hi
    asm.fsub_d(1, 3, 0)           # a_hi - a
    asm.fsub_d(3, 3, 2)           # a_hi - a_lo
    asm.fdiv_d(1, 1, 3)           # w
    asm.fcmp_d(1, 6)
    asm.fcsel_d(1, 6, 1, "lt")
    asm.fcmp_d(1, 7)
    asm.fcsel_d(1, 7, 1, "gt")
    asm.mov(15, 13)

    asm.label(store_iw)
    asm.str_reg_lsl3(15, 10, 14)
    asm.str_d_reg_lsl3(1, 11, 14)

    asm.add_imm(14, 14, 1)
    asm.b(i_loop)
    asm.label(i_done)

    asm.add_imm(8, 8, 1)
    asm.b(j_loop)
    asm.label(j_done)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_forward_step(asm: Arm64Asm, c_one: str) -> None:
    """_forward_step(x0=D_out, x1=D_in, x2=idx, x3=w).

    Computes D_out = PiT @ L(D_in) using NEON zeroing + Young lottery scatter + NEON matmul.
    """
    asm.label("_forward_step")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.mov(20, 0)  # save D_out

    # Zero scratch[N] with NEON stp_q_post
    asm.ldr(4, 19, CTX_SCRATCH)
    asm.ldr(5, 19, CTX_N)
    asm.eor_v16b(0, 0, 0)
    z4 = "_fwd_z4"
    z2 = "_fwd_z2"
    zdone = "_fwd_zdone"
    asm.label(z4)
    asm.cmp_imm(5, 4)
    asm.b_cond("lt", z2)
    asm.stp_q_post(0, 0, 4, 32)
    asm.sub_imm(5, 5, 4)
    asm.b(z4)
    asm.label(z2)
    asm.cbz(5, zdone)
    asm.str_q_post(0, 4, 16)
    asm.label(zdone)

    # Scatter D_in into scratch (D_mid)
    asm.ldr(4, 19, CTX_SCRATCH)
    asm.ldr(5, 19, CTX_N_E)
    asm.ldr(6, 19, CTX_N_A)
    asm.ldr_d_lit(7, c_one)

    asm.movz(7, 0)  # j = 0
    j_loop = "_fwd_j"
    j_done = "_fwd_j_done"
    asm.label(j_loop)
    asm.cmp(7, 5)
    asm.b_cond("ge", j_done)

    asm.mul(8, 7, 6)
    asm.lsl_imm(8, 8, 3)  # row byte offset
    asm.add(9, 1, 8)      # din_j
    asm.add(10, 2, 8)     # idx_j
    asm.add(11, 3, 8)     # w_j
    asm.add(12, 4, 8)     # dm_j

    asm.movz(13, 0)  # i = 0
    i_loop = "_fwd_i"
    i_done = "_fwd_i_done"
    asm.label(i_loop)
    asm.cmp(13, 6)
    asm.b_cond("ge", i_done)

    asm.ldr_reg_lsl3(14, 10, 13)   # k = idx[j, i]
    asm.ldr_d_reg_lsl3(0, 9, 13)   # d = D_in[j, i]
    asm.ldr_d_reg_lsl3(1, 11, 13)  # p = w[j, i]
    asm.fsub_d(2, 7, 1)            # 1 - p
    asm.add_imm(15, 14, 1)         # k + 1
    asm.ldr_d_reg_lsl3(3, 12, 14)  # dm[k]
    asm.ldr_d_reg_lsl3(4, 12, 15)  # dm[k+1]
    asm.fmadd_d(3, 1, 0, 3)
    asm.fmadd_d(4, 2, 0, 4)
    asm.str_d_reg_lsl3(3, 12, 14)
    asm.str_d_reg_lsl3(4, 12, 15)

    asm.add_imm(13, 13, 1)
    asm.b(i_loop)
    asm.label(i_done)

    asm.add_imm(7, 7, 1)
    asm.b(j_loop)
    asm.label(j_done)

    # D_out = PiT @ scratch
    asm.mov(0, 20)
    asm.ldr(1, 19, CTX_PIT)
    asm.ldr(2, 19, CTX_SCRATCH)
    asm.ldr_d_lit(0, c_one)
    asm.bl("_matmul_small_left")

    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_expect_step(asm: Arm64Asm, c_one: str) -> None:
    """_expect_step(x0=X_out, x1=X_in, x2=idx, x3=w).

    Computes X_out = L^T(Pi @ X_in) — exact algebraic adjoint of _forward_step.
    """
    asm.label("_expect_step")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)

    asm.mov(20, 0)  # X_out
    asm.mov(21, 2)  # idx
    asm.mov(22, 3)  # w

    # scratch = Pi @ X_in
    asm.mov(2, 1)   # X_in -> x2 BEFORE overwriting x1!
    asm.ldr(0, 19, CTX_SCRATCH)
    asm.ldr(1, 19, CTX_PI)
    asm.ldr_d_lit(0, c_one)
    asm.bl("_matmul_small_left")

    asm.ldr(4, 19, CTX_SCRATCH)
    asm.ldr(5, 19, CTX_N_E)
    asm.ldr(6, 19, CTX_N_A)
    asm.ldr_d_lit(7, c_one)

    asm.movz(7, 0)  # j = 0
    j_loop = "_exp_j"
    j_done = "_exp_j_done"
    asm.label(j_loop)
    asm.cmp(7, 5)
    asm.b_cond("ge", j_done)

    asm.mul(8, 7, 6)
    asm.lsl_imm(8, 8, 3)
    asm.add(9, 4, 8)    # xm_j
    asm.add(10, 21, 8)  # idx_j
    asm.add(11, 22, 8)  # w_j
    asm.add(12, 20, 8)  # xo_j

    asm.movz(13, 0)  # i = 0
    i_loop = "_exp_i"
    i_done = "_exp_i_done"
    asm.label(i_loop)
    asm.cmp(13, 6)
    asm.b_cond("ge", i_done)

    asm.ldr_reg_lsl3(14, 10, 13)   # k
    asm.add_imm(15, 14, 1)         # k + 1
    asm.ldr_d_reg_lsl3(0, 11, 13)  # p
    asm.fsub_d(1, 7, 0)            # 1 - p
    asm.ldr_d_reg_lsl3(2, 9, 14)   # xm[k]
    asm.ldr_d_reg_lsl3(3, 9, 15)   # xm[k+1]
    asm.fmul_d(2, 0, 2)
    asm.fmadd_d(2, 1, 3, 2)
    asm.str_d_reg_lsl3(2, 12, 13)

    asm.add_imm(13, 13, 1)
    asm.b(i_loop)
    asm.label(i_done)

    asm.add_imm(7, 7, 1)
    asm.b(j_loop)
    asm.label(j_done)

    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_build_fake_news_and_J(asm: Arm64Asm) -> None:
    """_build_fake_news_and_J(x0=F, x1=J, x2=dO_dir, x3=E_O, x4=dD).

    Computes:
      F[0, :] = dO_dir[:]
      F[1:T, :] = E_O[0:T-1, :] @ dD[0:T, :]^T  (4x4 register-blocked 128-bit NEON FP64 GEMM!)
      J[0, :] = F[0, :]
      J[t, 0] = F[t, 0], J[t, 1:T] = J[t-1, 0:T-1] + F[t, 1:T]  (NEON fadd.2d)
    Assumes N % 2 == 0 and T % 2 == 0. Preserves x19-x28, d8-d15, FP, LR.
    """
    asm.label("_build_fake_news_and_J")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 19, SP, -16)  # keep stack 16-byte aligned (save x28, x19)

    asm.mov(20, 0)  # F
    asm.mov(21, 1)  # J
    asm.mov(22, 3)  # E_O
    asm.mov(23, 4)  # dD
    asm.ldr(24, 19, CTX_T)  # T
    asm.ldr(25, 19, CTX_N)  # N
    asm.lsl_imm(26, 25, 3)  # N_bytes = N * 8
    asm.lsl_imm(27, 24, 3)  # T_bytes = T * 8

    # Step 1: Copy dO_dir -> F[0, :] and J[0, :] (NEON)
    asm.mov(5, 2)   # src dO_dir
    asm.mov(6, 20)  # dst F[0]
    asm.mov(7, 21)  # dst J[0]
    asm.mov(8, 24)  # rem = T
    r0_loop = "_fn_r0"
    r0_done = "_fn_r0_done"
    asm.label(r0_loop)
    asm.cbz(8, r0_done)
    asm.ldr_q_post(0, 5, 16)
    asm.str_q_post(0, 6, 16)
    asm.str_q_post(0, 7, 16)
    asm.sub_imm(8, 8, 2)
    asm.b(r0_loop)
    asm.label(r0_done)

    # Step 2: 4x4 register-blocked NEON GEMM for rows t_idx = 0 .. T - 2 (F row = t_idx + 1)
    # x28 = M_rows = T - 1
    asm.sub_imm(28, 24, 1)
    asm.movz(14, 0)  # t_idx = 0

    t4_loop = "_fn_t4"
    t4_rem = "_fn_t4_rem"
    asm.label(t4_loop)
    asm.add_imm(0, 14, 4)
    asm.cmp(0, 28)
    asm.b_cond("gt", t4_rem)

    # s = 0, 4, 8, ... while s + 4 <= T
    asm.movz(15, 0)
    s4_loop = "_fn_s4"
    s4_rem = "_fn_s4_rem"
    asm.label(s4_loop)
    asm.add_imm(0, 15, 4)
    asm.cmp(0, 24)
    asm.b_cond("gt", s4_rem)

    # Zero 16 NEON accumulators v16..v31
    for r in range(16, 32):
        asm.eor_v16b(r, r, r)

    # Pointers e0..e3 in x0..x3, d0..d3 in x4..x7
    asm.madd(0, 14, 26, 22)
    asm.add(1, 0, 26)
    asm.add(2, 1, 26)
    asm.add(3, 2, 26)

    asm.madd(4, 15, 26, 23)
    asm.add(5, 4, 26)
    asm.add(6, 5, 26)
    asm.add(7, 6, 26)

    # k_cnt = N >> 1 in x8
    asm.lsr_imm(8, 25, 1)
    k4_loop = "_fn_k4"
    asm.label(k4_loop)
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(1, 1, 16)
    asm.ldr_q_post(2, 2, 16)
    asm.ldr_q_post(3, 3, 16)
    asm.ldr_q_post(4, 4, 16)
    asm.ldr_q_post(5, 5, 16)
    asm.ldr_q_post(6, 6, 16)
    asm.ldr_q_post(7, 7, 16)
    # 16x 128-bit NEON FP64 FMLA (32 FP64 FMAs = 64 FLOPs per iteration!)
    for r_i in range(4):
        for c_i in range(4):
            asm.fmla_2d(16 + r_i * 4 + c_i, r_i, 4 + c_i)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", k4_loop)

    # Horizontal pair reduction v16..v31 -> d16..d31
    for r in range(16, 32):
        asm.faddp_d(r, r)

    # Store 4x4 tile into F[(t_idx + 1 + r_i) * T + s + c_i]
    asm.add_imm(9, 14, 1)   # F row = t_idx + 1
    asm.madd(9, 9, 27, 20)  # &F[t_idx + 1, 0]
    asm.add(9, 9, 15, shift_lsl=3)  # &F[t_idx + 1, s]
    for r_i in range(4):
        base_v = 16 + r_i * 4
        asm.stp_d(base_v, base_v + 1, 9, 0)
        asm.stp_d(base_v + 2, base_v + 3, 9, 16)
        if r_i < 3:
            asm.add(9, 9, 27)

    asm.add_imm(15, 15, 4)
    asm.b(s4_loop)

    # Tail columns (if T % 4 != 0) for these 4 rows
    asm.label(s4_rem)
    s4_tail_loop = "_fn_s4_tail"
    s4_tail_done = "_fn_s4_tail_done"
    asm.label(s4_tail_loop)
    asm.cmp(15, 24)
    asm.b_cond("ge", s4_tail_done)
    for r in range(16, 20):
        asm.eor_v16b(r, r, r)
    asm.madd(0, 14, 26, 22)
    asm.add(1, 0, 26)
    asm.add(2, 1, 26)
    asm.add(3, 2, 26)
    asm.madd(4, 15, 26, 23)
    asm.lsr_imm(8, 25, 1)
    k4t_loop = "_fn_k4t"
    asm.label(k4t_loop)
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(1, 1, 16)
    asm.ldr_q_post(2, 2, 16)
    asm.ldr_q_post(3, 3, 16)
    asm.ldr_q_post(4, 4, 16)
    asm.fmla_2d(16, 0, 4)
    asm.fmla_2d(17, 1, 4)
    asm.fmla_2d(18, 2, 4)
    asm.fmla_2d(19, 3, 4)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", k4t_loop)
    asm.add_imm(9, 14, 1)
    asm.madd(9, 9, 27, 20)
    asm.add(9, 9, 15, shift_lsl=3)
    for r_i in range(4):
        asm.faddp_d(16 + r_i, 16 + r_i)
        asm.str_d(16 + r_i, 9, 0)
        if r_i < 3:
            asm.add(9, 9, 27)
    asm.add_imm(15, 15, 1)
    asm.b(s4_tail_loop)
    asm.label(s4_tail_done)

    asm.add_imm(14, 14, 4)
    asm.b(t4_loop)

    # Tail rows (t_idx < T - 1, at most 3 rows): 1x4 NEON blocked
    asm.label(t4_rem)
    tr_loop = "_fn_tr"
    tr_done = "_fn_tr_done"
    asm.label(tr_loop)
    asm.cmp(14, 28)
    asm.b_cond("ge", tr_done)

    asm.movz(15, 0)
    sr4_loop = "_fn_sr4"
    sr4_rem = "_fn_sr4_rem"
    asm.label(sr4_loop)
    asm.add_imm(0, 15, 4)
    asm.cmp(0, 24)
    asm.b_cond("gt", sr4_rem)
    for r in range(16, 20):
        asm.eor_v16b(r, r, r)
    asm.madd(0, 14, 26, 22)
    asm.madd(4, 15, 26, 23)
    asm.add(5, 4, 26)
    asm.add(6, 5, 26)
    asm.add(7, 6, 26)
    asm.lsr_imm(8, 25, 1)
    kr4_loop = "_fn_kr4"
    asm.label(kr4_loop)
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(4, 4, 16)
    asm.ldr_q_post(5, 5, 16)
    asm.ldr_q_post(6, 6, 16)
    asm.ldr_q_post(7, 7, 16)
    asm.fmla_2d(16, 0, 4)
    asm.fmla_2d(17, 0, 5)
    asm.fmla_2d(18, 0, 6)
    asm.fmla_2d(19, 0, 7)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", kr4_loop)
    for r in range(16, 20):
        asm.faddp_d(r, r)
    asm.add_imm(9, 14, 1)
    asm.madd(9, 9, 27, 20)
    asm.add(9, 9, 15, shift_lsl=3)
    asm.stp_d(16, 17, 9, 0)
    asm.stp_d(18, 19, 9, 16)
    asm.add_imm(15, 15, 4)
    asm.b(sr4_loop)

    asm.label(sr4_rem)
    sr1_loop = "_fn_sr1"
    sr1_done = "_fn_sr1_done"
    asm.label(sr1_loop)
    asm.cmp(15, 24)
    asm.b_cond("ge", sr1_done)
    asm.eor_v16b(16, 16, 16)
    asm.madd(0, 14, 26, 22)
    asm.madd(4, 15, 26, 23)
    asm.lsr_imm(8, 25, 1)
    kr1_loop = "_fn_kr1"
    asm.label(kr1_loop)
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(4, 4, 16)
    asm.fmla_2d(16, 0, 4)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", kr1_loop)
    asm.faddp_d(16, 16)
    asm.add_imm(9, 14, 1)
    asm.madd(9, 9, 27, 20)
    asm.str_d_reg_lsl3(16, 9, 15)
    asm.add_imm(15, 15, 1)
    asm.b(sr1_loop)
    asm.label(sr1_done)

    asm.add_imm(14, 14, 1)
    asm.b(tr_loop)
    asm.label(tr_done)

    # Step 3: Recursive accumulation J[t, 0] = F[t, 0], J[t, s] = J[t-1, s-1] + F[t, s] (NEON)
    asm.movz(14, 1)  # t = 1
    jt_loop = "_fn_jt"
    jt_done = "_fn_jt_done"
    asm.label(jt_loop)
    asm.cmp(14, 24)
    asm.b_cond("ge", jt_done)

    asm.sub_imm(0, 14, 1)
    asm.madd(1, 0, 27, 21)   # J_prev = &J[t-1, 0]
    asm.madd(2, 14, 27, 20)  # F_curr = &F[t, 0]
    asm.madd(3, 14, 27, 21)  # J_curr = &J[t, 0]

    # s = 0
    asm.ldr_d(0, 2, 0)
    asm.str_d(0, 3, 0)

    # s = 1 .. T - 1: advance F_curr and J_curr by 8 bytes, J_prev stays at 0
    asm.add_imm(2, 2, 8)
    asm.add_imm(3, 3, 8)
    asm.sub_imm(4, 24, 1)  # rem = T - 1

    js2_loop = "_fn_js2"
    js1_lbl = "_fn_js1"
    js_done = "_fn_js_done"
    asm.label(js2_loop)
    asm.cmp_imm(4, 2)
    asm.b_cond("lt", js1_lbl)
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fadd_2d(0, 0, 1)
    asm.str_q_post(0, 3, 16)
    asm.sub_imm(4, 4, 2)
    asm.b(js2_loop)

    asm.label(js1_lbl)
    asm.cbz(4, js_done)
    asm.ldr_d(0, 1, 0)
    asm.ldr_d(1, 2, 0)
    asm.fadd_d(0, 0, 1)
    asm.str_d(0, 3, 0)
    asm.label(js_done)

    asm.add_imm(14, 14, 1)
    asm.b(jt_loop)
    asm.label(jt_done)

    asm.ldp_post(28, 19, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_lu_factorize(asm: Arm64Asm, c_one: str, c_lu_eps: str) -> None:
    """_lu_factorize(x0=A, x1=piv).

    In-place partial-pivoting LU factorization of T x T matrix A with NEON fmls.2d trailing update.
    Exits with code 3 if singular or non-finite (`!(fabs(piv) > 1e-14)` or NaN in pivot column).
    """
    asm.label("_lu_factorize")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr(2, 19, CTX_T)  # T
    asm.lsl_imm(3, 2, 3)   # T_bytes

    # piv[i] = i
    asm.movz(4, 0)
    pinit = "_lu_pinit"
    pinit_done = "_lu_pinit_done"
    asm.label(pinit)
    asm.cmp(4, 2)
    asm.b_cond("ge", pinit_done)
    asm.str_reg_lsl3(4, 1, 4)
    asm.add_imm(4, 4, 1)
    asm.b(pinit)
    asm.label(pinit_done)

    asm.ldr_d_lit(7, c_one)

    asm.movz(4, 0)  # k = 0
    k_loop = "_lu_k"
    k_done = "_lu_k_done"
    lu_fail = "_lu_fail"
    asm.label(k_loop)
    asm.cmp(4, 2)
    asm.b_cond("ge", k_done)

    # Find pivot row p in [k .. T-1] maximizing |A[i, k]|, rejecting NaN
    asm.mov(5, 4)  # p = k
    asm.madd(6, 4, 3, 0)         # row k ptr
    asm.ldr_d_reg_lsl3(0, 6, 4)  # A[k, k]
    asm.fabs_d(0, 0)             # maxv
    asm.fcmp_d(0, 0)
    asm.b_cond("vs", lu_fail)

    asm.add_imm(7, 4, 1)  # i = k + 1
    piv_loop = "_lu_piv"
    piv_done = "_lu_piv_done"
    asm.label(piv_loop)
    asm.cmp(7, 2)
    asm.b_cond("ge", piv_done)
    asm.madd(8, 7, 3, 0)
    asm.ldr_d_reg_lsl3(1, 8, 4)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("vs", lu_fail)
    piv_skip = "_lu_piv_skip"
    asm.b_cond("le", piv_skip)
    asm.fmov_d(0, 1)
    asm.mov(5, 7)
    asm.label(piv_skip)
    asm.add_imm(7, 7, 1)
    asm.b(piv_loop)
    asm.label(piv_done)

    # Check singularity & NaN: require maxv > 1e-14 (b.gt is false for NaN and <= 1e-14)
    asm.ldr_d_lit(1, c_lu_eps)
    asm.fcmp_d(0, 1)
    nonsing = "_lu_nonsing"
    asm.b_cond("gt", nonsing)
    asm.label(lu_fail)
    emit_exit(asm, 3)
    asm.label(nonsing)

    # Swap rows k and p if p != k (NEON 2D swap)
    asm.cmp(5, 4)
    no_swap = "_lu_noswap"
    asm.b_cond("eq", no_swap)
    asm.ldr_reg_lsl3(8, 1, 4)
    asm.ldr_reg_lsl3(9, 1, 5)
    asm.str_reg_lsl3(9, 1, 4)
    asm.str_reg_lsl3(8, 1, 5)
    asm.madd(8, 4, 3, 0)  # rk
    asm.madd(9, 5, 3, 0)  # rp
    asm.mov(10, 2)        # rem = T
    sw_loop = "_lu_sw"
    sw_done = "_lu_sw_done"
    asm.label(sw_loop)
    asm.cbz(10, sw_done)
    asm.ldr_q(0, 8, 0)
    asm.ldr_q(1, 9, 0)
    asm.str_q_post(1, 8, 16)
    asm.str_q_post(0, 9, 16)
    asm.sub_imm(10, 10, 2)
    asm.b(sw_loop)
    asm.label(sw_done)
    asm.label(no_swap)

    # inv_piv = 1.0 / A[k, k] -> d6
    asm.madd(6, 4, 3, 0)  # rk = &A[k, 0]
    asm.ldr_d_reg_lsl3(0, 6, 4)
    asm.fdiv_d(6, 7, 0)

    # Eliminate rows i = k + 1 .. T - 1
    asm.add_imm(7, 4, 1)  # i = k + 1
    elim_i = "_lu_ei"
    elim_i_done = "_lu_ei_done"
    asm.label(elim_i)
    asm.cmp(7, 2)
    asm.b_cond("ge", elim_i_done)

    asm.madd(8, 7, 3, 0)          # ri = &A[i, 0]
    asm.ldr_d_reg_lsl3(1, 8, 4)   # A[i, k]
    asm.fmul_d(1, 1, 6)           # lik
    asm.str_d_reg_lsl3(1, 8, 4)
    asm.dup_2d_elem0(2, 1)        # v2.2d = (lik, lik)

    # Trailing update j = k + 1 .. T - 1 (NEON fmls.2d)
    asm.add_imm(9, 4, 1)          # j_start = k + 1
    asm.add(10, 8, 9, shift_lsl=3)  # &ri[k+1]
    asm.add(11, 6, 9, shift_lsl=3)  # &rk[k+1]
    asm.sub(12, 2, 9)               # rem = T - (k + 1)

    ej2 = "_lu_ej2"
    ej1 = "_lu_ej1"
    ej_done = "_lu_ej_done"
    asm.label(ej2)
    asm.cmp_imm(12, 2)
    asm.b_cond("lt", ej1)
    asm.ldr_q(3, 10, 0)
    asm.ldr_q_post(4, 11, 16)
    asm.fmls_2d(3, 4, 2)
    asm.str_q_post(3, 10, 16)
    asm.sub_imm(12, 12, 2)
    asm.b(ej2)
    asm.label(ej1)
    asm.cbz(12, ej_done)
    asm.ldr_d(3, 10, 0)
    asm.ldr_d(4, 11, 0)
    asm.fmsub_d(3, 4, 1, 3)
    asm.str_d(3, 10, 0)
    asm.label(ej_done)

    asm.add_imm(7, 7, 1)
    asm.b(elim_i)
    asm.label(elim_i_done)

    asm.add_imm(4, 4, 1)
    asm.b(k_loop)
    asm.label(k_done)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_lu_solve(asm: Arm64Asm) -> None:
    """_lu_solve(x0=x, x1=LU, x2=piv, x3=b). Solves LU x = P b using NEON dot products."""
    asm.label("_lu_solve")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr(4, 19, CTX_T)  # T
    asm.lsl_imm(5, 4, 3)   # T_bytes

    # Permute: x[i] = b[piv[i]]
    asm.movz(6, 0)
    perm_l = "_lus_perm"
    perm_d = "_lus_perm_done"
    asm.label(perm_l)
    asm.cmp(6, 4)
    asm.b_cond("ge", perm_d)
    asm.ldr_reg_lsl3(7, 2, 6)
    asm.ldr_d_reg_lsl3(0, 3, 7)
    asm.str_d_reg_lsl3(0, 0, 6)
    asm.add_imm(6, 6, 1)
    asm.b(perm_l)
    asm.label(perm_d)

    # Forward substitution: i = 1 .. T - 1
    asm.movz(6, 1)
    fwd_i = "_lus_fi"
    fwd_d = "_lus_fi_done"
    asm.label(fwd_i)
    asm.cmp(6, 4)
    asm.b_cond("ge", fwd_d)
    asm.madd(7, 6, 5, 1)        # &LU[i, 0]
    asm.ldr_d_reg_lsl3(0, 0, 6) # s = x[i]
    asm.eor_v16b(1, 1, 1)       # acc.2d = 0
    asm.mov(8, 7)               # ptr ri
    asm.mov(9, 0)               # ptr x
    asm.mov(10, 6)              # rem = i
    fj2 = "_lus_fj2"
    fj1 = "_lus_fj1"
    fjd = "_lus_fjd"
    asm.label(fj2)
    asm.cmp_imm(10, 2)
    asm.b_cond("lt", fj1)
    asm.ldr_q_post(2, 8, 16)
    asm.ldr_q_post(3, 9, 16)
    asm.fmla_2d(1, 2, 3)
    asm.sub_imm(10, 10, 2)
    asm.b(fj2)
    asm.label(fj1)
    asm.cbz(10, fjd)
    asm.ldr_d(2, 8, 0)
    asm.ldr_d(3, 9, 0)
    asm.fmsub_d(0, 2, 3, 0)
    asm.label(fjd)
    asm.faddp_d(1, 1)
    asm.fsub_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 0, 6)
    asm.add_imm(6, 6, 1)
    asm.b(fwd_i)
    asm.label(fwd_d)

    # Back substitution: i = T - 1 down to 0
    asm.sub_imm(6, 4, 1)
    bwd_i = "_lus_bi"
    bwd_d = "_lus_bi_done"
    asm.label(bwd_i)
    asm.cmp_imm(6, 0)
    asm.b_cond("lt", bwd_d)
    asm.madd(7, 6, 5, 1)         # &LU[i, 0]
    asm.ldr_d_reg_lsl3(0, 0, 6)  # s = x[i]
    asm.eor_v16b(1, 1, 1)        # acc.2d = 0
    asm.add_imm(11, 6, 1)        # j0 = i + 1
    asm.add(8, 7, 11, shift_lsl=3)  # &LU[i, i+1]
    asm.add(9, 0, 11, shift_lsl=3)  # &x[i+1]
    asm.sub(10, 4, 11)              # rem = T - (i + 1)
    bj2 = "_lus_bj2"
    bj1 = "_lus_bj1"
    bjd = "_lus_bjd"
    asm.label(bj2)
    asm.cmp_imm(10, 2)
    asm.b_cond("lt", bj1)
    asm.ldr_q_post(2, 8, 16)
    asm.ldr_q_post(3, 9, 16)
    asm.fmla_2d(1, 2, 3)
    asm.sub_imm(10, 10, 2)
    asm.b(bj2)
    asm.label(bj1)
    asm.cbz(10, bjd)
    asm.ldr_d(2, 8, 0)
    asm.ldr_d(3, 9, 0)
    asm.fmsub_d(0, 2, 3, 0)
    asm.label(bjd)
    asm.faddp_d(1, 1)
    asm.fsub_d(0, 0, 1)
    asm.ldr_d_reg_lsl3(2, 7, 6)  # LU[i, i]
    asm.fdiv_d(0, 0, 2)
    asm.str_d_reg_lsl3(0, 0, 6)
    asm.subs_imm(6, 6, 1)
    asm.b(bwd_i)
    asm.label(bwd_d)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_matvec(asm: Arm64Asm) -> None:
    """_matvec(x0=y, x1=M, x2=x). Computes y[T] = M[T, T] @ x[T] with 4-wide NEON fmla.2d."""
    asm.label("_matvec")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr(3, 19, CTX_T)  # T
    asm.lsl_imm(4, 3, 3)   # T_bytes

    asm.movz(5, 0)  # i = 0
    i_l = "_mv_i"
    i_d = "_mv_i_done"
    asm.label(i_l)
    asm.cmp(5, 3)
    asm.b_cond("ge", i_d)

    asm.madd(6, 5, 4, 1)  # row ptr
    asm.mov(7, 2)         # x ptr
    asm.mov(8, 3)         # rem = T
    asm.eor_v16b(0, 0, 0)
    asm.eor_v16b(1, 1, 1)

    j4 = "_mv_j4"
    j2 = "_mv_j2"
    jd = "_mv_jd"
    asm.label(j4)
    asm.cmp_imm(8, 4)
    asm.b_cond("lt", j2)
    asm.ldp_q_post(2, 3, 6, 32)
    asm.ldp_q_post(4, 5, 7, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.sub_imm(8, 8, 4)
    asm.b(j4)
    asm.label(j2)
    asm.cbz(8, jd)
    asm.ldr_q_post(2, 6, 16)
    asm.ldr_q_post(4, 7, 16)
    asm.fmla_2d(0, 2, 4)
    asm.label(jd)
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.str_d_reg_lsl3(0, 0, 5)

    asm.add_imm(5, 5, 1)
    asm.b(i_l)
    asm.label(i_d)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_memcpy_neon(asm: Arm64Asm) -> None:
    """_memcpy_f64(x0=dst, x1=src, x2=count_doubles) (count even)."""
    asm.label("_memcpy_f64")
    l4 = "_mc_4"
    l2 = "_mc_2"
    ld = "_mc_done"
    asm.label(l4)
    asm.cmp_imm(2, 4)
    asm.b_cond("lt", l2)
    asm.ldp_q_post(0, 1, 1, 32)
    asm.stp_q_post(0, 1, 0, 32)
    asm.sub_imm(2, 2, 4)
    asm.b(l4)
    asm.label(l2)
    asm.cbz(2, ld)
    asm.ldr_q_post(0, 1, 16)
    asm.str_q_post(0, 0, 16)
    asm.label(ld)
    asm.ret()


def emit_diff_and_copy(asm: Arm64Asm) -> None:
    """_diff_and_copy(x0=dst_old, x1=src_new, x2=count_doubles) -> d0 = max |src_new - dst_old|."""
    asm.label("_diff_and_copy")
    asm.eor_v16b(0, 0, 0)  # v0.2d = max_diff = (0.0, 0.0)
    lp = "_dc_loop"
    dn = "_dc_done"
    asm.label(lp)
    asm.cbz(2, dn)
    asm.ldr_q(1, 0, 0)          # old
    asm.ldr_q_post(2, 1, 16)    # new
    asm.fsub_2d(3, 2, 1)
    asm.fabs_2d(3, 3)
    asm.fmax_2d(0, 0, 3)
    asm.str_q_post(2, 0, 16)
    asm.sub_imm(2, 2, 2)
    asm.b(lp)
    asm.label(dn)
    asm.fmaxp_d(0, 0)
    asm.ret()


def build_ssj_binary(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()

    # Constants in rodata
    c_zero = asm.add_f64_const("_c_zero", 0.0)
    c_one = asm.add_f64_const("_c_one", 1.0)
    c_one_2d = asm.add_f64x2_const("_c_one_2d", 1.0, 1.0)
    c_005 = asm.add_f64_const("_c_005", 0.05)
    c_1em4 = asm.add_f64_const("_c_1em4", 1e-4)
    c_lu_eps = asm.add_f64_const("_c_lu_eps", 1e-14)

    # ==================== ENTRY POINT (_main) ====================
    # macOS LC_MAIN passes x0 = argc, x1 = argv (ZERO `mov x*, sp` in entry prologue!)
    asm.label("_main")
    asm.cmp_imm(0, 3)
    args_ok = "_args_ok"
    asm.b_cond("ge", args_ok)
    emit_exit(asm, 1)
    asm.label(args_ok)

    asm.ldr(20, 1, 8)   # x20 = argv[1] (input.bin)
    asm.ldr(21, 1, 16)  # x21 = argv[2] (output.bin)

    # Open and mmap input.bin RO (min_size = 128); returns x0 = in_ptr, x1 = file_size
    asm.mov(0, 20)
    asm.movz(1, 128)
    asm.bl("_open_mmap_ro")
    asm.mov(22, 0)  # x22 = in_ptr
    asm.mov(28, 1)  # x28 = mapped file_size (temporary until payload check passes)

    # Verify INPUT_MAGIC
    asm.ldr(2, 22, 0)
    asm.mov_imm64(3, INPUT_MAGIC)
    asm.cmp(2, 3)
    asm.b_cond("ne", "_bad_input")

    # Load and validate dimensions:
    #   n_a in [4, 65536] and even (NEON .2d + two-pointer interpolation)
    #   n_e in [1, 1024]
    #   T   in [12, 4096] and even (NEON .2d + J_CY[10, 10] stdout summary)
    #   N = n_e * n_a <= 1_048_576 (overflow-free byte calculations)
    asm.ldr(23, 22, 8)   # n_a
    asm.ldr(24, 22, 16)  # n_e
    asm.ldr(25, 22, 24)  # T

    asm.cmp_imm(23, 4)
    asm.b_cond("lo", "_bad_input")
    asm.mov_imm64(2, 65536)
    asm.cmp(23, 2)
    asm.b_cond("hi", "_bad_input")
    asm.tbnz(23, 0, "_bad_input")  # reject odd n_a

    asm.cmp_imm(24, 1)
    asm.b_cond("lo", "_bad_input")
    asm.mov_imm64(2, 1024)
    asm.cmp(24, 2)
    asm.b_cond("hi", "_bad_input")

    asm.cmp_imm(25, 12)
    asm.b_cond("lo", "_bad_input")
    asm.mov_imm64(2, 4096)
    asm.cmp(25, 2)
    asm.b_cond("hi", "_bad_input")
    asm.tbnz(25, 0, "_bad_input")  # reject odd T

    asm.mul(26, 23, 24)  # N = n_e * n_a (overflow-free: <= 65536 * 1024)
    asm.mov_imm64(2, 1_048_576)
    asm.cmp(26, 2)
    asm.b_cond("hi", "_bad_input")

    # Validate max_egm_iter >= 1 and max_dist_iter >= 1
    asm.ldr(2, 22, 32)
    asm.cbz(2, "_bad_input")
    asm.ldr(2, 22, 40)
    asm.cbz(2, "_bad_input")

    # Validate finite strictly-positive scalar parameters: beta, tol_egm, tol_dist, h_fd
    for off_idx, in_off in enumerate((48, 80, 88, 96)):
        asm.ldr_d(0, 22, in_off)
        asm.fmov_x_d(2, 0)
        asm.ubfx(3, 2, 52, 11)
        asm.cmp_imm(3, 0x7FF)
        asm.b_cond("eq", "_bad_input")  # reject NaN / Inf
        asm.fcmp_d_zero(0)
        asm.b_cond("le", "_bad_input")  # reject <= 0 (le is true for <= 0 or NaN)
        _ = off_idx

    # Verify mapped file_size >= 128 + (n_a + 2*n_e + 2*n_e*n_e + 2*T) * 8
    asm.mul(2, 24, 24)       # n_e^2
    asm.add(2, 2, 24)        # n_e^2 + n_e
    asm.add(2, 2, 25)        # n_e^2 + n_e + T
    asm.lsl_imm(2, 2, 1)     # 2*n_e^2 + 2*n_e + 2*T
    asm.add(2, 2, 23)        # n_a + 2*n_e + 2*n_e^2 + 2*T
    asm.lsl_imm(2, 2, 3)     # * 8 bytes
    asm.add_imm(2, 2, 128)   # + 128B header
    asm.cmp(28, 2)
    asm.b_cond("hs", "_input_valid")
    asm.label("_bad_input")
    emit_exit(asm, 2)
    asm.label("_input_valid")

    # Compute exact output file size and total arena size
    # out_size = 128 + (3*N + 5*T*T + 4*T) * 8
    asm.mul(27, 25, 25)  # T*T
    asm.movz(2, 3)
    asm.mul(3, 26, 2)    # 3*N
    asm.movz(2, 5)
    asm.madd(3, 27, 2, 3)  # 3*N + 5*T*T
    asm.lsl_imm(4, 25, 2)  # 4*T
    asm.add(3, 3, 4)
    asm.lsl_imm(3, 3, 3)
    asm.add_imm(28, 3, 128)  # x28 = out_size

    # Scratchpad upper bound: CTX(512) + aligned(out_size) + 10*sz_N + 4*sz_TN + 8*sz_T + 2*sz_TT + 4096
    # Use helper macro: align64(x) = (x + 63) & ~63 -> compute via (x + 63) >> 6 << 6
    asm.add_imm(5, 28, 63)
    asm.lsr_imm(5, 5, 6)
    asm.lsl_imm(5, 5, 6)  # out_aligned

    asm.lsl_imm(6, 26, 3)   # N * 8
    asm.add_imm(6, 6, 63)
    asm.lsr_imm(6, 6, 6)
    asm.lsl_imm(6, 6, 6)    # sz_N (x6)

    asm.mul(7, 25, 26)
    asm.lsl_imm(7, 7, 3)
    asm.add_imm(7, 7, 63)
    asm.lsr_imm(7, 7, 6)
    asm.lsl_imm(7, 7, 6)    # sz_TN (x7)

    asm.lsl_imm(8, 25, 3)
    asm.add_imm(8, 8, 63)
    asm.lsr_imm(8, 8, 6)
    asm.lsl_imm(8, 8, 6)    # sz_T (x8)

    asm.lsl_imm(9, 27, 3)
    asm.add_imm(9, 9, 63)
    asm.lsr_imm(9, 9, 6)
    asm.lsl_imm(9, 9, 6)    # sz_TT (x9)

    # Total arena bytes in x10
    asm.mov_imm64(10, CTX_BYTES + 4096)
    asm.add(10, 10, 5)
    asm.movz(11, 10)
    asm.madd(10, 6, 11, 10)  # + 10 * sz_N
    asm.movz(11, 4)
    asm.madd(10, 7, 11, 10)  # + 4 * sz_TN
    asm.movz(11, 8)
    asm.madd(10, 8, 11, 10)  # + 8 * sz_T
    asm.movz(11, 2)
    asm.madd(10, 9, 11, 10)  # + 2 * sz_TT

    # Save aligned block sizes on stack while calling SYS_mmap
    asm.stp_pre(5, 6, SP, -16)
    asm.stp_pre(7, 8, SP, -16)
    asm.stp_pre(9, 10, SP, -16)
    emit_mmap_anon(asm, 10, 19)  # x19 = arena base = CTX!
    asm.ldp_post(9, 10, SP, 16)
    asm.ldp_post(7, 8, SP, 16)
    asm.ldp_post(5, 6, SP, 16)

    # Populate CTX fields
    asm.str(22, 19, CTX_IN_PTR)
    asm.str(21, 19, CTX_OUT_PATH)
    asm.str(23, 19, CTX_N_A)
    asm.str(24, 19, CTX_N_E)
    asm.str(25, 19, CTX_T)
    asm.str(26, 19, CTX_N)
    asm.str(28, 19, CTX_OUT_SIZE)

    # Copy scalar parameters from input header into CTX
    asm.ldr(0, 22, 32)
    asm.str(0, 19, CTX_MAX_EGM)
    asm.ldr(0, 22, 40)
    asm.str(0, 19, CTX_MAX_DIST)
    for in_off, ctx_off in [
        (48, CTX_BETA),
        (56, CTX_R_SS),
        (64, CTX_Z_SS),
        (72, CTX_B_SS),
        (80, CTX_TOL_EGM),
        (88, CTX_TOL_DIST),
        (96, CTX_H_FD),
    ]:
        asm.ldr(0, 22, in_off)
        asm.str(0, 19, ctx_off)

    # Input array pointers (cursor x11 starting at in_ptr + 128)
    asm.add_imm(11, 22, 128)
    asm.str(11, 19, CTX_A_GRID)
    asm.add(11, 11, 23, shift_lsl=3)
    asm.str(11, 19, CTX_E_GRID)
    asm.add(11, 11, 24, shift_lsl=3)
    asm.str(11, 19, CTX_PI_SS)
    asm.add(11, 11, 24, shift_lsl=3)
    asm.str(11, 19, CTX_PI)
    asm.mul(12, 24, 24)  # n_e * n_e
    asm.add(11, 11, 12, shift_lsl=3)
    asm.str(11, 19, CTX_PIT)
    asm.add(11, 11, 12, shift_lsl=3)
    asm.str(11, 19, CTX_DR_MON)
    asm.add(11, 11, 25, shift_lsl=3)
    asm.str(11, 19, CTX_NEG_DT)

    # Output buffer pointers (contiguous starting at x19 + CTX_BYTES)
    asm.add_imm(11, 19, CTX_BYTES)
    asm.str(11, 19, CTX_OUT_BUF)
    asm.add_imm(12, 11, 128)  # past 128-byte output header
    asm.lsl_imm(13, 26, 3)    # N*8
    asm.lsl_imm(14, 27, 3)    # T*T*8
    asm.lsl_imm(15, 25, 3)    # T*8
    for ctx_off, sz_reg in [
        (CTX_A_SS, 13),
        (CTX_C_SS, 13),
        (CTX_D_SS, 13),
        (CTX_F_CY, 14),
        (CTX_J_CR, 14),
        (CTX_J_AR, 14),
        (CTX_J_CY, 14),
        (CTX_J_AY, 14),
        (CTX_DY_MON, 15),
        (CTX_DA_MON, 15),
        (CTX_DY_FISC, 15),
        (CTX_DA_FISC, 15),
    ]:
        asm.str(12, 19, ctx_off)
        asm.add(12, 12, sz_reg)

    # Scratchpad pointers starting at out_buf + out_aligned (x5)
    asm.add(12, 11, 5)
    for ctx_off, sz_reg in [
        (CTX_VA_SS, 6),
        (CTX_VA_TMP, 6),
        (CTX_A_TMP, 6),
        (CTX_C_TMP, 6),
        (CTX_SCRATCH, 6),
        (CTX_D_TMP, 6),
        (CTX_IDX_SS, 6),
        (CTX_W_SS, 6),
        (CTX_IDX_TMP, 6),
        (CTX_W_TMP, 6),
        (CTX_E_C, 7),
        (CTX_E_A, 7),
        (CTX_DD_R, 7),
        (CTX_DD_Y, 7),
        (CTX_DC_R, 8),
        (CTX_DA_R, 8),
        (CTX_DC_Y, 8),
        (CTX_DA_Y, 8),
        (CTX_F_TMP, 9),
        (CTX_H_U, 9),
        (CTX_PIV, 8),
        (CTX_RHS_MON, 8),
        (CTX_RHS_FISC, 8),
        (CTX_VEC_TMP, 8),
    ]:
        asm.str(12, 19, ctx_off)
        asm.add(12, 12, sz_reg)

    # ==================== START COMPUTE-ONLY TIMER ====================
    asm.mrs_cntfrq_el0(0)
    asm.str(0, 19, CTX_CNTFRQ)
    asm.isb()
    asm.mrs_cntvct_el0(0)
    asm.str(0, 19, CTX_T0)

    # ==================== STAGE 1: STEADY-STATE EGM + YOUNG LOTTERY ====================
    # Init Va_ss[j, i] = (1 + r_ss) / max(0.05 * a_grid[i] + Z_ss * e_grid[j], 1e-4)
    asm.ldr(20, 19, CTX_VA_SS)
    asm.ldr(21, 19, CTX_A_GRID)
    asm.ldr(22, 19, CTX_E_GRID)
    asm.ldr_d(4, 19, CTX_R_SS)
    asm.ldr_d_lit(5, c_one)
    asm.fadd_d(4, 4, 5)          # d4 = 1 + r_ss
    asm.ldr_d(5, 19, CTX_Z_SS)   # d5 = Z_ss
    asm.ldr_d_lit(6, c_005)      # d6 = 0.05
    asm.ldr_d_lit(7, c_1em4)     # d7 = 1e-4

    asm.movz(10, 0)  # j = 0
    init_j = "_s1_init_j"
    init_j_done = "_s1_init_j_done"
    asm.label(init_j)
    asm.cmp(10, 24)
    asm.b_cond("ge", init_j_done)
    asm.ldr_d_reg_lsl3(3, 22, 10)
    asm.fmul_d(3, 3, 5)  # Ze = Z_ss * e_grid[j]
    asm.mul(11, 10, 23)
    asm.add(12, 20, 11, shift_lsl=3)  # &Va_ss[j, 0]
    asm.movz(13, 0)  # i = 0
    init_i = "_s1_init_i"
    init_i_done = "_s1_init_i_done"
    asm.label(init_i)
    asm.cmp(13, 23)
    asm.b_cond("ge", init_i_done)
    asm.ldr_d_reg_lsl3(0, 21, 13)
    asm.fmadd_d(0, 6, 0, 3)  # 0.05 * a + Ze
    asm.fcmp_d(0, 7)
    asm.fcsel_d(0, 7, 0, "lt")
    asm.fdiv_d(0, 4, 0)
    asm.str_d_reg_lsl3(0, 12, 13)
    asm.add_imm(13, 13, 1)
    asm.b(init_i)
    asm.label(init_i_done)
    asm.add_imm(10, 10, 1)
    asm.b(init_j)
    asm.label(init_j_done)

    # EGM fixed-point loop (x20 = it, x21 = max_egm_iter); exits 7 on non-convergence or NaN
    asm.movz(20, 1)
    asm.ldr(21, 19, CTX_MAX_EGM)
    asm.movz(22, 0)  # egm_iters
    egm_loop = "_s1_egm"
    egm_done = "_s1_egm_done"
    egm_fail = "_s1_egm_fail"
    asm.label(egm_loop)
    asm.cmp(20, 21)
    asm.b_cond("gt", egm_fail)
    asm.ldr(0, 19, CTX_VA_TMP)
    asm.ldr(1, 19, CTX_A_SS)
    asm.ldr(2, 19, CTX_C_SS)
    asm.ldr(3, 19, CTX_VA_SS)
    asm.ldr_d(0, 19, CTX_R_SS)
    asm.ldr_d(1, 19, CTX_Z_SS)
    asm.bl("_egm_step")

    asm.ldr(0, 19, CTX_VA_SS)
    asm.ldr(1, 19, CTX_VA_TMP)
    asm.ldr(2, 19, CTX_N)
    asm.bl("_diff_and_copy")
    asm.mov(22, 20)
    asm.ldr_d(1, 19, CTX_TOL_EGM)
    asm.fcmp_d(0, 1)
    asm.b_cond("vs", egm_fail)   # NaN -> immediate failure
    asm.b_cond("mi", egm_done)   # strict ordered d0 < tol_egm
    asm.add_imm(20, 20, 1)
    asm.b(egm_loop)
    asm.label(egm_fail)
    emit_exit(asm, 7)
    asm.label(egm_done)
    # Save egm_iters in output header (offset 32)
    asm.ldr(0, 19, CTX_OUT_BUF)
    asm.str(22, 0, 32)

    # Young (2010) lottery for a_ss
    asm.ldr(0, 19, CTX_IDX_SS)
    asm.ldr(1, 19, CTX_W_SS)
    asm.ldr(2, 19, CTX_A_SS)
    asm.bl("_get_lottery")

    # Initialize D_ss = 0, D_ss[j, 0] = pi_ss[j]
    asm.ldr(4, 19, CTX_D_SS)
    asm.ldr(5, 19, CTX_N)
    asm.eor_v16b(0, 0, 0)
    zd = "_s1_zd"
    zdd = "_s1_zdd"
    asm.label(zd)
    asm.cbz(5, zdd)
    asm.str_q_post(0, 4, 16)
    asm.sub_imm(5, 5, 2)
    asm.b(zd)
    asm.label(zdd)

    asm.ldr(4, 19, CTX_D_SS)
    asm.ldr(5, 19, CTX_PI_SS)
    asm.lsl_imm(6, 23, 3)  # n_a * 8
    asm.movz(7, 0)
    dp_l = "_s1_dp"
    dp_d = "_s1_dp_done"
    asm.label(dp_l)
    asm.cmp(7, 24)
    asm.b_cond("ge", dp_d)
    asm.ldr_d_reg_lsl3(0, 5, 7)
    asm.madd(8, 7, 6, 4)
    asm.str_d(0, 8, 0)
    asm.add_imm(7, 7, 1)
    asm.b(dp_l)
    asm.label(dp_d)

    # Stationary distribution iteration; exits 8 on non-convergence or NaN
    asm.movz(20, 1)
    asm.ldr(21, 19, CTX_MAX_DIST)
    asm.movz(22, 0)  # dist_iters
    dist_loop = "_s1_dist"
    dist_done = "_s1_dist_done"
    dist_fail = "_s1_dist_fail"
    asm.label(dist_loop)
    asm.cmp(20, 21)
    asm.b_cond("gt", dist_fail)
    asm.ldr(0, 19, CTX_D_TMP)
    asm.ldr(1, 19, CTX_D_SS)
    asm.ldr(2, 19, CTX_IDX_SS)
    asm.ldr(3, 19, CTX_W_SS)
    asm.bl("_forward_step")

    asm.ldr(0, 19, CTX_D_SS)
    asm.ldr(1, 19, CTX_D_TMP)
    asm.ldr(2, 19, CTX_N)
    asm.bl("_diff_and_copy")
    asm.mov(22, 20)
    asm.ldr_d(1, 19, CTX_TOL_DIST)
    asm.fcmp_d(0, 1)
    asm.b_cond("vs", dist_fail)   # NaN -> immediate failure
    asm.b_cond("mi", dist_done)   # strict ordered d0 < tol_dist
    asm.add_imm(20, 20, 1)
    asm.b(dist_loop)
    asm.label(dist_fail)
    emit_exit(asm, 8)
    asm.label(dist_done)
    asm.ldr(0, 19, CTX_OUT_BUF)
    asm.str(22, 0, 40)

    # Aggregate A_ss = <D_ss, a_ss>, C_ss = <D_ss, c_ss> (NEON)
    asm.ldr(0, 19, CTX_D_SS)
    asm.ldr(1, 19, CTX_A_SS)
    asm.ldr(2, 19, CTX_C_SS)
    asm.ldr(3, 19, CTX_N)
    asm.eor_v16b(0, 0, 0)
    asm.eor_v16b(1, 1, 1)
    ag_l = "_s1_agg"
    ag_d = "_s1_agg_done"
    asm.label(ag_l)
    asm.cbz(3, ag_d)
    asm.ldr_q_post(2, 0, 16)
    asm.ldr_q_post(3, 1, 16)
    asm.ldr_q_post(4, 2, 16)
    asm.fmla_2d(0, 2, 3)
    asm.fmla_2d(1, 2, 4)
    asm.sub_imm(3, 3, 2)
    asm.b(ag_l)
    asm.label(ag_d)
    asm.faddp_d(0, 0)  # A_ss
    asm.faddp_d(1, 1)  # C_ss
    asm.ldr(4, 19, CTX_OUT_BUF)
    asm.str_d(0, 4, 88)  # out_hdr.A_ss
    asm.str_d(1, 4, 96)  # out_hdr.C_ss

    asm.isb()
    asm.mrs_cntvct_el0(0)
    asm.str(0, 19, CTX_T1)

    # ==================== STAGE 2: ABRS (2021) FAKE-NEWS ALGORITHM ====================
    # Step 2A: Expectation vectors E_C[0..T-2], E_A[0..T-2]
    asm.ldr(0, 19, CTX_E_C)
    asm.ldr(1, 19, CTX_C_SS)
    asm.ldr(2, 19, CTX_N)
    asm.bl("_memcpy_f64")
    asm.ldr(0, 19, CTX_E_A)
    asm.ldr(1, 19, CTX_A_SS)
    asm.ldr(2, 19, CTX_N)
    asm.bl("_memcpy_f64")

    asm.movz(20, 1)         # t = 1
    asm.sub_imm(21, 25, 1)  # T - 1
    asm.lsl_imm(22, 26, 3)  # N_bytes
    ec_l = "_s2_ec"
    ec_d = "_s2_ec_done"
    asm.label(ec_l)
    asm.cmp(20, 21)
    asm.b_cond("ge", ec_d)

    asm.sub_imm(4, 20, 1)
    asm.ldr(5, 19, CTX_E_C)
    asm.madd(0, 20, 22, 5)
    asm.madd(1, 4, 22, 5)
    asm.ldr(2, 19, CTX_IDX_SS)
    asm.ldr(3, 19, CTX_W_SS)
    asm.bl("_expect_step")

    asm.sub_imm(4, 20, 1)
    asm.ldr(5, 19, CTX_E_A)
    asm.madd(0, 20, 22, 5)
    asm.madd(1, 4, 22, 5)
    asm.ldr(2, 19, CTX_IDX_SS)
    asm.ldr(3, 19, CTX_W_SS)
    asm.bl("_expect_step")

    asm.add_imm(20, 20, 1)
    asm.b(ec_l)
    asm.label(ec_d)

    # Step 2B: Backward impulses for shock_idx = 0 (r) and shock_idx = 1 (Y)
    asm.movz(27, 0)  # shock_idx = 0 (r), then 1 (Y)
    sh_l = "_s2_shock"
    sh_d = "_s2_shock_done"
    asm.label(sh_l)
    asm.cmp_imm(27, 2)
    asm.b_cond("ge", sh_d)

    # Va_tmp = copy(Va_ss)
    asm.ldr(0, 19, CTX_VA_TMP)
    asm.ldr(1, 19, CTX_VA_SS)
    asm.ldr(2, 19, CTX_N)
    asm.bl("_memcpy_f64")

    asm.movz(20, 0)  # s = 0 .. T - 1
    bs_l = "_s2_bs"
    bs_d = "_s2_bs_done"
    asm.label(bs_l)
    asm.cmp(20, 25)
    asm.b_cond("ge", bs_d)

    # r_s = r_ss + (s==0 && shock_idx==0 ? h : 0)
    # Z_s = Z_ss + (s==0 && shock_idx==1 ? h : 0)
    asm.ldr_d(0, 19, CTX_R_SS)
    asm.ldr_d(1, 19, CTX_Z_SS)
    asm.cbnz(20, "_s2_no_pert")
    asm.ldr_d(2, 19, CTX_H_FD)
    asm.cbnz(27, "_s2_pert_y")
    asm.fadd_d(0, 0, 2)
    asm.b("_s2_no_pert")
    asm.label("_s2_pert_y")
    asm.fadd_d(1, 1, 2)
    asm.label("_s2_no_pert")

    # EGM step: (Va_out=D_tmp, a_tmp, c_tmp, Va_next=Va_tmp)
    asm.ldr(0, 19, CTX_D_TMP)
    asm.ldr(1, 19, CTX_A_TMP)
    asm.ldr(2, 19, CTX_C_TMP)
    asm.ldr(3, 19, CTX_VA_TMP)
    asm.bl("_egm_step")

    # Va_tmp = copy(D_tmp)
    asm.ldr(0, 19, CTX_VA_TMP)
    asm.ldr(1, 19, CTX_D_TMP)
    asm.ldr(2, 19, CTX_N)
    asm.bl("_memcpy_f64")

    # Direct responses dC_dir[s], dA_dir[s] via NEON
    asm.ldr(0, 19, CTX_D_SS)
    asm.ldr(1, 19, CTX_C_TMP)
    asm.ldr(2, 19, CTX_C_SS)
    asm.ldr(3, 19, CTX_A_TMP)
    asm.ldr(4, 19, CTX_A_SS)
    asm.ldr(5, 19, CTX_N)
    asm.eor_v16b(0, 0, 0)
    asm.eor_v16b(1, 1, 1)
    dir_l = "_s2_dir"
    dir_d = "_s2_dir_done"
    asm.label(dir_l)
    asm.cbz(5, dir_d)
    asm.ldr_q_post(2, 0, 16)
    asm.ldr_q_post(3, 1, 16)
    asm.ldr_q_post(4, 2, 16)
    asm.fsub_2d(3, 3, 4)
    asm.fmla_2d(0, 2, 3)
    asm.ldr_q_post(5, 3, 16)
    asm.ldr_q_post(6, 4, 16)
    asm.fsub_2d(5, 5, 6)
    asm.fmla_2d(1, 2, 5)
    asm.sub_imm(5, 5, 2)
    asm.b(dir_l)
    asm.label(dir_d)
    asm.faddp_d(0, 0)
    asm.faddp_d(1, 1)
    asm.ldr_d(2, 19, CTX_H_FD)
    asm.fdiv_d(0, 0, 2)
    asm.fdiv_d(1, 1, 2)

    # Store into dC_r/dA_r or dC_Y/dA_Y
    asm.cbnz(27, "_s2_store_dir_y")
    asm.ldr(6, 19, CTX_DC_R)
    asm.ldr(7, 19, CTX_DA_R)
    asm.b("_s2_store_dir_go")
    asm.label("_s2_store_dir_y")
    asm.ldr(6, 19, CTX_DC_Y)
    asm.ldr(7, 19, CTX_DA_Y)
    asm.label("_s2_store_dir_go")
    asm.str_d_reg_lsl3(0, 6, 20)
    asm.str_d_reg_lsl3(1, 7, 20)

    # Distribution impulse: D_tmp = forward_step(D_ss, lottery(a_tmp))
    asm.ldr(0, 19, CTX_IDX_TMP)
    asm.ldr(1, 19, CTX_W_TMP)
    asm.ldr(2, 19, CTX_A_TMP)
    asm.bl("_get_lottery")

    asm.ldr(0, 19, CTX_D_TMP)
    asm.ldr(1, 19, CTX_D_SS)
    asm.ldr(2, 19, CTX_IDX_TMP)
    asm.ldr(3, 19, CTX_W_TMP)
    asm.bl("_forward_step")

    # dD_buf[s, :] = (D_tmp - D_ss) / h (NEON)
    asm.cbnz(27, "_s2_dd_y")
    asm.ldr(6, 19, CTX_DD_R)
    asm.b("_s2_dd_go")
    asm.label("_s2_dd_y")
    asm.ldr(6, 19, CTX_DD_Y)
    asm.label("_s2_dd_go")
    asm.madd(0, 20, 22, 6)  # dst = dD_buf + s * N_bytes
    asm.ldr(1, 19, CTX_D_TMP)
    asm.ldr(2, 19, CTX_D_SS)
    asm.ldr(3, 19, CTX_N)
    asm.ldr_d_lit(4, c_one)
    asm.ldr_d(5, 19, CTX_H_FD)
    asm.fdiv_d(4, 4, 5)
    asm.dup_2d_elem0(4, 4)  # v4.2d = 1/h
    dd_l = "_s2_dd_l"
    dd_d = "_s2_dd_d"
    asm.label(dd_l)
    asm.cbz(3, dd_d)
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fsub_2d(0, 0, 1)
    asm.fmul_2d(0, 0, 4)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(3, 3, 2)
    asm.b(dd_l)
    asm.label(dd_d)

    asm.add_imm(20, 20, 1)
    asm.b(bs_l)
    asm.label(bs_d)

    asm.add_imm(27, 27, 1)
    asm.b(sh_l)
    asm.label(sh_d)

    # Step 2C: Build all 4 Fake-News matrices & full T x T Jacobians
    # J_Cr
    asm.ldr(0, 19, CTX_F_TMP)
    asm.ldr(1, 19, CTX_J_CR)
    asm.ldr(2, 19, CTX_DC_R)
    asm.ldr(3, 19, CTX_E_C)
    asm.ldr(4, 19, CTX_DD_R)
    asm.bl("_build_fake_news_and_J")
    # J_Ar
    asm.ldr(0, 19, CTX_F_TMP)
    asm.ldr(1, 19, CTX_J_AR)
    asm.ldr(2, 19, CTX_DA_R)
    asm.ldr(3, 19, CTX_E_A)
    asm.ldr(4, 19, CTX_DD_R)
    asm.bl("_build_fake_news_and_J")
    # F_CY & J_CY
    asm.ldr(0, 19, CTX_F_CY)
    asm.ldr(1, 19, CTX_J_CY)
    asm.ldr(2, 19, CTX_DC_Y)
    asm.ldr(3, 19, CTX_E_C)
    asm.ldr(4, 19, CTX_DD_Y)
    asm.bl("_build_fake_news_and_J")
    # J_AY
    asm.ldr(0, 19, CTX_F_TMP)
    asm.ldr(1, 19, CTX_J_AY)
    asm.ldr(2, 19, CTX_DA_Y)
    asm.ldr(3, 19, CTX_E_A)
    asm.ldr(4, 19, CTX_DD_Y)
    asm.bl("_build_fake_news_and_J")

    asm.isb()
    asm.mrs_cntvct_el0(0)
    asm.str(0, 19, CTX_T2)

    # ==================== STAGE 3: HANK GENERAL EQUILIBRIUM LU SOLVE ====================
    # H_U = I_T - J_CY (NEON fneg.2d + add 1.0 on diagonal)
    asm.ldr(0, 19, CTX_H_U)
    asm.ldr(1, 19, CTX_J_CY)
    asm.mul(2, 25, 25)  # T*T
    hu_l = "_s3_hu"
    hu_d = "_s3_hu_done"
    asm.label(hu_l)
    asm.cbz(2, hu_d)
    asm.ldr_q_post(0, 1, 16)
    asm.fneg_2d(0, 0)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(2, 2, 2)
    asm.b(hu_l)
    asm.label(hu_d)

    asm.ldr(0, 19, CTX_H_U)
    asm.add_imm(1, 25, 1)  # diagonal stride in doubles = T + 1
    asm.lsl_imm(1, 1, 3)   # diagonal stride in bytes
    asm.ldr_d_lit(1, c_one)
    asm.mov(2, 25)
    hd_l = "_s3_hd"
    hd_d = "_s3_hd_done"
    asm.label(hd_l)
    asm.cbz(2, hd_d)
    asm.ldr_d(0, 0, 0)
    asm.fadd_d(0, 0, 1)
    asm.str_d(0, 0, 0)
    asm.add(0, 0, 1)
    asm.sub_imm(2, 2, 1)
    asm.b(hd_l)
    asm.label(hd_d)

    # Factorize H_U in-place
    asm.ldr(0, 19, CTX_H_U)
    asm.ldr(1, 19, CTX_PIV)
    asm.bl("_lu_factorize")

    # Monetary shock: rhs_mon = J_Cr @ dr_mon - B_ss * (J_CY @ dr_mon)
    asm.ldr(0, 19, CTX_RHS_MON)
    asm.ldr(1, 19, CTX_J_CR)
    asm.ldr(2, 19, CTX_DR_MON)
    asm.bl("_matvec")

    asm.ldr(0, 19, CTX_VEC_TMP)
    asm.ldr(1, 19, CTX_J_CY)
    asm.ldr(2, 19, CTX_DR_MON)
    asm.bl("_matvec")

    asm.ldr(0, 19, CTX_RHS_MON)
    asm.ldr(1, 19, CTX_VEC_TMP)
    asm.ldr_d(2, 19, CTX_B_SS)
    asm.dup_2d_elem0(2, 2)
    asm.mov(2, 25)
    rm_l = "_s3_rm"
    rm_d = "_s3_rm_d"
    asm.label(rm_l)
    asm.cbz(2, rm_d)
    asm.ldr_q(0, 0, 0)
    asm.ldr_q_post(1, 1, 16)
    asm.fmls_2d(0, 1, 2)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(2, 2, 2)
    asm.b(rm_l)
    asm.label(rm_d)

    # Solve H_U dY_mon = rhs_mon
    asm.ldr(0, 19, CTX_DY_MON)
    asm.ldr(1, 19, CTX_H_U)
    asm.ldr(2, 19, CTX_PIV)
    asm.ldr(3, 19, CTX_RHS_MON)
    asm.bl("_lu_solve")

    # dA_mon = J_Ar @ dr_mon + J_AY @ (dY_mon - B_ss * dr_mon)
    asm.ldr(0, 19, CTX_DA_MON)
    asm.ldr(1, 19, CTX_J_AR)
    asm.ldr(2, 19, CTX_DR_MON)
    asm.bl("_matvec")

    asm.ldr(0, 19, CTX_VEC_TMP)
    asm.ldr(1, 19, CTX_DY_MON)
    asm.ldr(2, 19, CTX_DR_MON)
    asm.ldr_d(2, 19, CTX_B_SS)
    asm.dup_2d_elem0(2, 2)
    asm.mov(3, 25)
    am1_l = "_s3_am1"
    am1_d = "_s3_am1_d"
    asm.label(am1_l)
    asm.cbz(3, am1_d)
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fmls_2d(0, 1, 2)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(3, 3, 2)
    asm.b(am1_l)
    asm.label(am1_d)

    asm.ldr(0, 19, CTX_RHS_FISC)  # temp
    asm.ldr(1, 19, CTX_J_AY)
    asm.ldr(2, 19, CTX_VEC_TMP)
    asm.bl("_matvec")

    asm.ldr(0, 19, CTX_DA_MON)
    asm.ldr(1, 19, CTX_RHS_FISC)
    asm.mov(2, 25)
    am2_l = "_s3_am2"
    am2_d = "_s3_am2_d"
    asm.label(am2_l)
    asm.cbz(2, am2_d)
    asm.ldr_q(0, 0, 0)
    asm.ldr_q_post(1, 1, 16)
    asm.fadd_2d(0, 0, 1)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(2, 2, 2)
    asm.b(am2_l)
    asm.label(am2_d)

    # Fiscal shock: rhs_fisc = J_CY @ neg_dT; solve H_U dY_fisc = rhs_fisc
    asm.ldr(0, 19, CTX_RHS_FISC)
    asm.ldr(1, 19, CTX_J_CY)
    asm.ldr(2, 19, CTX_NEG_DT)
    asm.bl("_matvec")

    asm.ldr(0, 19, CTX_DY_FISC)
    asm.ldr(1, 19, CTX_H_U)
    asm.ldr(2, 19, CTX_PIV)
    asm.ldr(3, 19, CTX_RHS_FISC)
    asm.bl("_lu_solve")

    # dA_fisc = J_AY @ (dY_fisc + neg_dT)
    asm.ldr(0, 19, CTX_VEC_TMP)
    asm.ldr(1, 19, CTX_DY_FISC)
    asm.ldr(2, 19, CTX_NEG_DT)
    asm.mov(3, 25)
    af_l = "_s3_af"
    af_d = "_s3_af_d"
    asm.label(af_l)
    asm.cbz(3, af_d)
    asm.ldr_q_post(0, 1, 16)
    asm.ldr_q_post(1, 2, 16)
    asm.fadd_2d(0, 0, 1)
    asm.str_q_post(0, 0, 16)
    asm.sub_imm(3, 3, 2)
    asm.b(af_l)
    asm.label(af_d)

    asm.ldr(0, 19, CTX_DA_FISC)
    asm.ldr(1, 19, CTX_J_AY)
    asm.ldr(2, 19, CTX_VEC_TMP)
    asm.bl("_matvec")

    # ==================== STOP COMPUTE-ONLY TIMER ====================
    asm.isb()
    asm.mrs_cntvct_el0(28)  # x28 = t3

    # Populate output header (128 bytes at out_buf)
    asm.ldr(0, 19, CTX_OUT_BUF)
    asm.mov_imm64(1, OUTPUT_MAGIC)
    asm.str(1, 0, 0)
    asm.str(23, 0, 8)   # n_a
    asm.str(24, 0, 16)  # n_e
    asm.str(25, 0, 24)  # T
    # offsets 32, 40 already hold egm_iters, dist_iters
    asm.ldr(2, 19, CTX_T0)
    asm.ldr(3, 19, CTX_T1)
    asm.ldr(4, 19, CTX_T2)
    asm.ldr(5, 19, CTX_CNTFRQ)
    asm.sub(6, 28, 2)   # ticks_total = t3 - t0
    asm.sub(7, 3, 2)    # ticks_ss = t1 - t0
    asm.sub(8, 4, 3)    # ticks_fn = t2 - t1
    asm.sub(9, 28, 4)   # ticks_ge = t3 - t2
    asm.str(6, 0, 48)
    asm.str(5, 0, 56)
    asm.str(7, 0, 64)
    asm.str(8, 0, 72)
    asm.str(9, 0, 80)
    # offsets 88, 96 already hold A_ss, C_ss
    asm.ldr(10, 19, CTX_J_CY)
    asm.ldr_d(0, 10, 0)
    asm.str_d(0, 0, 104)  # mpc_impact
    asm.ldr(10, 19, CTX_DY_MON)
    asm.ldr_d(0, 10, 0)
    asm.str_d(0, 0, 112)  # dY_mon_0
    asm.ldr(10, 19, CTX_DY_FISC)
    asm.ldr_d(0, 10, 0)
    asm.str_d(0, 0, 120)  # dY_fisc_0

    # Write output file
    asm.ldr(0, 19, CTX_OUT_PATH)
    asm.ldr(1, 19, CTX_OUT_BUF)
    asm.ldr(2, 19, CTX_OUT_SIZE)
    asm.bl("_write_file")

    # ==================== STDOUT 17-DIGIT FP64 SUMMARY ====================
    asm.ldr(20, 19, CTX_OUT_BUF)
    emit_write_literal(asm, "_lbl_ass", b"A_ss       = ")
    asm.ldr_d(0, 20, 88)
    asm.bl("_print_f64_17")
    emit_write_literal(asm, "_lbl_css", b"\nC_ss       = ")
    asm.ldr_d(0, 20, 96)
    asm.bl("_print_f64_17")
    emit_write_literal(asm, "_lbl_mpc", b"\nMPC_0      = ")
    asm.ldr_d(0, 20, 104)
    asm.bl("_print_f64_17")
    emit_write_literal(asm, "_lbl_jcr", b"\nJ_Cr_0_0   = ")
    asm.ldr(0, 19, CTX_J_CR)
    asm.ldr_d(0, 0, 0)
    asm.bl("_print_f64_17")
    emit_write_literal(asm, "_lbl_jcy10", b"\nJ_CY_10_10 = ")
    asm.ldr(0, 19, CTX_J_CY)
    asm.movz(1, 10)
    asm.mul(2, 1, 25)
    asm.add_imm(2, 2, 10)
    asm.ldr_d_reg_lsl3(0, 0, 2)
    asm.bl("_print_f64_17")
    emit_write_literal(asm, "_lbl_mon", b"\ndY_mon_0   = ")
    asm.ldr_d(0, 20, 112)
    asm.bl("_print_f64_17")
    emit_write_literal(asm, "_lbl_fisc", b"\ndY_fisc_0  = ")
    asm.ldr_d(0, 20, 120)
    asm.bl("_print_f64_17")
    emit_write_literal(asm, "_lbl_ticks", b"\nticks      = ")
    asm.ldr(0, 20, 48)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_lbl_freq", b" (freq=")
    asm.ldr(0, 20, 56)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_lbl_ss", b" Hz, ss_ticks=")
    asm.ldr(0, 20, 64)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_lbl_fn", b", fn_ticks=")
    asm.ldr(0, 20, 72)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_lbl_ge", b", ge_ticks=")
    asm.ldr(0, 20, 80)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_lbl_end", b")\n")

    emit_exit(asm, 0)

    # ==================== SUBROUTINES ====================
    emit_open_lseek_mmap_ro_subroutine(asm, "_open_mmap_ro")
    emit_write_file_subroutine(asm, "_write_file")
    emit_print_u64_subroutine(asm, "_print_u64")
    emit_print_f64_17_subroutine(asm, "_print_f64_17")
    emit_matmul_small_left(asm)
    emit_egm_step(asm, c_one_2d, c_one)
    emit_get_lottery(asm, c_zero, c_one)
    emit_forward_step(asm, c_one)
    emit_expect_step(asm, c_one)
    emit_build_fake_news_and_J(asm)
    emit_lu_factorize(asm, c_one, c_lu_eps)
    emit_lu_solve(asm)
    emit_matvec(asm)
    emit_memcpy_neon(asm)
    emit_diff_and_copy(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="ssj_arm64")


def main() -> int:
    out_path = ROOT / "dist" / "ssj_arm64"
    meta = build_ssj_binary(out_path)
    print(
        f"Built {meta['binary']}: {meta['total_bytes']} bytes "
        f"({meta['instruction_count']} ARM64 instructions, {meta['rodata_bytes']} B rodata, "
        f"sha256={meta['sha256'][:16]}...)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
