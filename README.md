<p align="center">
  <img src="assets/header.jpg" alt="ssj-silicon header" width="100%" />
</p>

# ssj-silicon

**Auclert, Bardoczy, Rognlie & Straub (2021, *Econometrica*) Sequence-Space Jacobians, Fake-News Algorithm, and 1-Asset HANK General Equilibrium in Raw ARM64 + 128-bit NEON Machine Code.**

`dist/ssj_arm64` is a **16,630-byte (16.2 KiB)** standalone, ad-hoc signed macOS ARM64 Mach-O executable emitted directly from Python stdlib (`silicon/build_ssj.py`) — zero C compiler, zero assembler, zero linker, zero `libc`/`libm` (`nm -u` is empty), and direct XNU kernel syscalls (`svc #0x80`).

On Apple M4, the entire heterogeneous-agent pipeline — steady-state Carroll (2006) EGM + Young (2010) lottery stationary distribution, all four `200 × 200` Sequence-Space Jacobians ($J^{C,r}, J^{A,r}, J^{C,Y}, J^{A,Y}$) via the ABRS (2021) Fake-News Algorithm, and general-equilibrium HANK LU solves for both monetary-policy and deficit-financed fiscal-transfer shocks — completes in **9.98 ms compute-only (12.47 ms end-to-end wall clock)**, achieving **Parity Class A** (`max |err| = 9.77e-15` vs matched C, `2.47e-11` vs independent Python NumPy/SciPy).

<p align="center">
  <img src="assets/ssj_benchmark.png" alt="HANK Consumption Jacobian and Benchmark Throughput" width="100%" />
</p>

---

## Published Calibration & Data Provenance

> **Explicit Provenance Notice:** `data/abrs_hank_input.bin` contains deterministic grids, Markov transition matrices, and shock paths for the **published theoretical calibration** of Auclert, Bardoczy, Rognlie & Straub (2021, *Econometrica* 89(5): 2375–2408, DOI: `10.3982/ECTA17434`). It is **not** raw household survey microdata. Exact SHA-256 checksums and full citations are recorded in [`data/manifest.json`](data/manifest.json).

| Parameter | Value | Description |
|---|---|---|
| $n_a$ | `128` | Double-exponential asset grid on $[0, 500]$ (`ABRS grids.agrid`) |
| $n_e$ | `7` | Rouwenhorst (1995) idiosyncratic log-income Markov chain ($\rho_e = 0.966$, $\sigma_e = 0.5$) |
| $T$ | `200` | Sequence-space truncation horizon (50 years quarterly) |
| $\sigma$ | `1.0` | CRRA log utility ($u'(c) = c^{-1}$, exact IEEE-754 `fdiv`) |
| $r_{ss}$ | `0.005` | Quarterly real interest rate (2.0% annualized) |
| $B_{ss}$ | `1.4` | Steady-state liquid asset supply (35% annual GDP; $Z_{ss} = 1 - r_{ss} B_{ss} = 0.993$) |
| $\beta^*$ | `0.9820214183557082` | Calibrated quarterly discount factor clearing $A_{ss} = B_{ss}$ to `5.2e-15` |
| $h$ | `1e-4` | Forward finite-difference step for Fake-News backward impulses |
| Monetary shock | $dr_t = -0.0025 \cdot 0.7^t$ | `-25 bps` quarterly (`-100 bps` annualized) real-rate cut, balanced debt ($dB_t = 0$) |
| Fiscal transfer | $dB_t = 0.01 \cdot 0.8^t$ | `+1%` quarterly GDP deficit-financed transfer ($-dT_t = dB_t - (1+r_{ss})dB_{t-1}$) |

### Key Steady-State & General Equilibrium Outputs (`dist/ssj_arm64`)

| Quantity | Value (17-digit FP64) | Economic Check |
|---|---|---|
| Steady-state assets $A_{ss}$ | `1.3999999999999948e+00` | Asset-market residual $|A_{ss} - B_{ss}| = 5.1 \times 10^{-15}$ |
| Steady-state consumption $C_{ss}$ | `9.9999999999848864e-01` | Steady-state Walras' Law $|C_{ss} - Y_{ss}| = 1.51 \times 10^{-12}$ |
| Impact MPC $J^{C,Y}_{0,0}$ | `3.3551929918540956e-01` | 45.74% borrowing-constrained hand-to-mouth mass |
| Anticipated peak $J^{C,Y}_{10,10}$ | `3.1296175291367492e-01` | Non-zero anticipatory buildup for $t < 10$ |
| Monetary impact GDP $dY^{\text{mon}}_0$ | `7.7481289793376448e-03` | `+0.775%` GDP; GE Walras $\max_{t<100} |dA^{\text{mon}}_t| = 3.89 \times 10^{-9}$ |
| Fiscal impact GDP $dY^{\text{fisc}}_0$ | `4.3958316078601240e-03` | Non-Ricardian transfer multiplier `0.440`; $\max_{t<100} |dA^{\text{fisc}}_t - dB_t| = 1.56 \times 10^{-9}$ |

---

## Verified Benchmark Results (Apple M4, macOS arm64)

All native timings are measured internally with hardware monotonic counters (`cntvct_el0 / cntfrq_el0`, verified against external wall clock) across 15 post-warmup trials (`data/benchmark_results.json`):

| Implementation | Compute Median (ms) | Wall Median (ms) | Stage 1 SS (ms) | Stage 2 Fake-News (ms) | Stage 3 GE LU (ms) | Speedup vs ARM64 (Compute) |
|---|---:|---:|---:|---:|---:|---:|
| **`dist/ssj_arm64` (Raw ARM64 NEON, 16.2 KiB, 0 libc)** | **9.984** | **12.466** | **1.718** | **7.739** (`36.9 GFLOP/s`) | **0.547** | **1.00×** |
| `baselines/c/ssj_c` (`clang -O3 -mcpu=native`, strict FP64) | 34.908 | 37.562 | 2.583 | 31.815 | 0.514 | **3.50× slower** (4.11× on FN) |
| `baselines/c/ssj_c` (`clang -O3 -mcpu=native -ffast-math`) | 17.478 | 20.217 | — | 14.883 | — | **1.75× slower** |
| Official `sequence-jacobian` (Numba LLVM JIT, warm) | 40.300 | 1420.68 *(incl. JIT)* | — | — | — | **4.04× slower** (36.6× cold `365.4 ms`) |
| `baselines/python/ssj_oracle.py` (NumPy + Accelerate BLAS) | 64.616 | 168.961 | 24.567 | 46.119 | 0.553 | **6.47× slower** (13.55× wall) |

---

## Parity Verification (Parity Class A)

Verified elementwise across all 12 output tensors (steady-state policies, stationary distribution, Fake-News matrix $F^{C,Y}$, all four $200 \times 200$ Sequence-Space Jacobians, and monetary/fiscal GE IRFs):

| Tensor | Shape | Max Abs Error vs Matched C | Max Abs Error vs Python NumPy | Max Rel Error vs Python NumPy |
|---|---|---:|---:|---:|
| `a_ss` | `(7, 128)` | `0.000e+00` | `1.137e-13` | `2.305e-16` |
| `c_ss` | `(7, 128)` | `0.000e+00` | `1.137e-13` | `9.327e-15` |
| `D_ss` | `(7, 128)` | `0.000e+00` | `2.776e-16` | `2.776e-16` |
| `F_CY` | `(200, 200)` | `3.031e-15` | `1.110e-12` | `1.110e-12` |
| `J_Cr` | `(200, 200)` | `8.273e-15` | `7.315e-12` | `7.315e-12` |
| `J_Ar` | `(200, 200)` | `9.770e-15` | `1.553e-11` | `2.274e-12` |
| `J_CY` | `(200, 200)` | `3.208e-15` | `6.361e-12` | `6.361e-12` |
| `J_AY` | `(200, 200)` | `7.964e-15` | `2.467e-11` | `2.467e-11` |
| `dY_mon` | `(200,)` | `5.113e-16` | `6.251e-14` | `6.251e-14` |
| `dA_mon` | `(200,)` | `1.292e-15` | `3.010e-13` | `3.010e-13` |
| `dY_fisc` | `(200,)` | `1.064e-16` | `4.737e-13` | `4.737e-13` |
| `dA_fisc` | `(200,)` | `2.527e-16` | `1.923e-12` | `1.923e-12` |

- **Overall Parity Class:** **Class A** (`worst max_abs = 9.77e-15` vs C, `2.47e-11` vs independent Python NumPy).
- **Live Official `sequence-jacobian` Cross-Check** (`baselines/python/sj_package_oracle.py`): steady-state policy `a_ss` matches to `2.07e-10` abs (`4.20e-13` rel), GE IRFs `dY_mon` and `dY_fisc` match to `2.16e-8` and `1.30e-8`, and the four $200 \times 200$ Jacobians match to `5.19e-7`–`4.53e-5` (the `O(h)` difference between propagating nonlinear $V_a^{(s)}$ directly vs `sequence-jacobian`'s per-step tangent rescaling at $h = 10^{-4}$).

---

## Hand-Emitted ARM64 + 128-bit NEON Disassembly (`otool -tvj dist/ssj_arm64`)

`dist/ssj_arm64` contains **1,704 ARM64 instructions**, including **132 explicit 128-bit NEON SIMD instructions** (`37 fmla.2d`, `36 eor.16b`, `32 faddp.2d`, `6 dup.2d`, `5 fadd.2d`, `4 fsub.2d`, `4 fmul.2d`, `3 fmls.2d`, `1 fneg.2d`, `1 fmaxp.2d`, `1 fmax.2d`, `1 fdiv.2d`, `1 fabs.2d`).

The Fake-News matrix step $F^{O,x}_{1:T, :} = \mathbf{E}^O (\mathbf{D}^x)^T$ (`285.3 MFLOPs` across all 4 Jacobians) is driven by a **4×4 register-blocked 128-bit NEON FP64 microkernel** holding 16 independent accumulators in `v16..v31` (zero callee-saved SIMD spills, 32 FP64 FMAs per 8 vector loads = **36.9 GFLOP/s** sustained single-core):

| Address | Machine Word | Instruction | Role in 4×4 NEON Fake-News GEMM |
|---|---|---|---|
| `0x100002478` | `3cc10400` | `ldr q0, [x0], #0x10` | Load 2×FP64 from expectation row $E^O_{t}$ |
| `0x10000247c` | `3cc10421` | `ldr q1, [x1], #0x10` | Load 2×FP64 from expectation row $E^O_{t+1}$ |
| `0x100002480` | `3cc10442` | `ldr q2, [x2], #0x10` | Load 2×FP64 from expectation row $E^O_{t+2}$ |
| `0x100002484` | `3cc10463` | `ldr q3, [x3], #0x10` | Load 2×FP64 from expectation row $E^O_{t+3}$ |
| `0x100002488` | `3cc10484` | `ldr q4, [x4], #0x10` | Load 2×FP64 from distribution impulse $\mathcal{D}^x_{s}$ |
| `0x10000248c` | `3cc104a5` | `ldr q5, [x5], #0x10` | Load 2×FP64 from distribution impulse $\mathcal{D}^x_{s+1}$ |
| `0x100002490` | `3cc104c6` | `ldr q6, [x6], #0x10` | Load 2×FP64 from distribution impulse $\mathcal{D}^x_{s+2}$ |
| `0x100002494` | `3cc104e7` | `ldr q7, [x7], #0x10` | Load 2×FP64 from distribution impulse $\mathcal{D}^x_{s+3}$ |
| `0x100002498` | `4e64cc10` | `fmla.2d v16, v0, v4` | Tile `(0,0)` 2-wide FP64 fused multiply-accumulate |
| `0x10000249c` | `4e65cc11` | `fmla.2d v17, v0, v5` | Tile `(0,1)` 2-wide FP64 FMA *(16 total across `v16..v31`)* |
| `0x1000024d4` | `4e67cc7f` | `fmla.2d v31, v3, v7` | Tile `(3,3)` 2-wide FP64 FMA |
| `0x1000024d8` | `f1000508` | `subs x8, x8, #0x1` | Decrement `N / 2` vector loop counter |
| `0x1000024dc` | `54fffce1` | `b.ne 0x100002478` | Loop across $N = n_e \cdot n_a = 896$ state-space points |
| `0x1000024e0` | `7e70da10` | `faddp.2d d16, v16` | Horizontal lane sum reducing NEON pair to scalar FP64 |

---

## Reproduction

```bash
# Run all 6 local CI verification gates (data, ARM64 build, C build, hygiene, parity, cost guard)
./scripts/verify.sh

# Run the standalone raw ARM64 binary directly
./dist/ssj_arm64 data/abrs_hank_input.bin /tmp/ssj_arm64_out.bin

# Re-run multi-trial benchmarks and regenerate assets/ssj_benchmark.png
python3 scripts/benchmark.py
python3 scripts/make_visuals.py
```

---

## Scope, Limitations & Where We Lose

1. **Log Utility ($\sigma = 1$) Specialization:** `dist/ssj_arm64` hardcodes CRRA $\sigma = 1$ so $(u')^{-1}(W) = W^{-1}$ executes via exact IEEE-754 `fdiv.2d` without transcendental `pow()` calls. Arbitrary EIS ($\sigma \neq 1$) would require emitting a minimax `exp`/`log` NEON polynomial (~80 additional instructions).
2. **Where Apple Accelerate / AMX Wins:** On very large $T \ge 500$ or dense 2-asset state spaces ($N \ge 5{,}000$), Apple's undocumented AMX matrix coprocessor (`cblas_dgemm` in Accelerate) exceeds single-core NEON FP64 throughput (~37 GFLOP/s here vs >100 GFLOP/s on AMX). Notice that even in Stage 3 (`200 × 200` LU solve), `clang -O3 -mcpu=native` slightly edges out our single-column-pivoted NEON LU (`0.514 ms` vs `0.547 ms`) because Clang aggressively unrolls the small triangular back-substitution loops.
3. **1-Asset Rigid-Price / Real-Rate HANK Closure:** Stage 3 solves the Intertemporal Keynesian Cross system $(I_T - J^{C,Y}) dY = \text{rhs}$ for real-rate monetary shocks and deficit-financed transfers. Multi-block DAG models (2-asset HANK with illiquid capital, sticky-wage NKPC + Taylor rule, or nonlinear transition paths) require a general DAG composer like `sequence-jacobian`, where Python's expressiveness beats hand-written machine code for rapid model prototyping.
4. **Even-Dimension Alignment Contract:** The NEON `.2d` kernels require even $n_a$ and even $T$ (satisfied by standard choices $n_a \in \{100, 128, 200\}$, $T \in \{200, 300\}$).
5. **macOS Apple Silicon Only:** The Mach-O container, ad-hoc SHA-256 `LC_CODE_SIGNATURE`, and XNU `svc #0x80` syscall numbers target `arm64-apple-darwin` exclusively.
