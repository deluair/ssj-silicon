<p align="center">
  <img src="assets/header.jpg" alt="ssj-silicon header" width="100%" />
</p>

# ssj-silicon

**ABRS-Style Sequence-Space Jacobians, Fake-News Algorithm, and Log-Utility Fixed-Income Rigid-Price 1-Asset HANK General Equilibrium in Raw ARM64 + 128-bit NEON Machine Code.**

`dist/ssj_arm64` is a **16,630-byte (16.2 KiB)** standalone, ad-hoc signed macOS ARM64 Mach-O executable emitted directly from Python stdlib (`silicon/build_ssj.py`) — zero C compiler, zero assembler, zero linker, **zero `libc`/`libm` calls** (`nm -u` is empty), and direct XNU kernel syscalls (`svc #0x80`). (Per Apple Silicon dyld rules, the Mach-O header carries a single `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` load command verified by `otool -L`, with zero imported symbols.)

On **Apple M5 Max** (macOS arm64, Apple Clang 21.0.0, **15 interleaved post-warmup trials**), the entire heterogeneous-agent pipeline — steady-state Carroll (2006) EGM + Young (2010) lottery stationary distribution, all four `200 × 200` Sequence-Space Jacobians ($J^{C,r}, J^{A,r}, J^{C,Y}, J^{A,Y}$) via the Auclert, Bardoczy, Rognlie & Straub (2021, *Econometrica*) Fake-News Algorithm, and general-equilibrium Intertemporal Keynesian Cross LU solves for monetary and deficit-financed fiscal-transfer shocks — completes in **10.07 ms compute-only (12.97 ms end-to-end wall clock)** in `dist/ssj_arm64`:
- **0.89× of strict-IEEE-754 Fair NEON-C** (`baselines/c/ssj_c_simd.c`, `-O3 -mcpu=native`, **`8.98 ms`** — once C is given matched full-pipeline NEON intrinsics and sliding-window Young lottery scatter without Apple Silicon `ldp`/`stp` partial store-to-load forwarding stalls, compiled strict-FP64 C is **1.12× faster** than raw ARM64+NEON!)
- **0.90× of `-ffast-math` Fair NEON-C** (`baselines/c/ssj_c_simd.c`, `-O3 -mcpu=native -ffast-math`, `9.03 ms` — strict `-O3 -mcpu=native` actually edges out `-ffast-math` without sacrificing FP64 strictness)
- **1.59× / 3.64× faster** than 1×4 column-unrolled C (`baselines/c/ssj_c.c`, `-ffast-math` `16.03 ms` / strict `-O3` `36.61 ms`)
- **3.70× faster** than Python NumPy/SciPy (`37.25 ms` compute, `94.41 ms` wall; prior Apple M5 cross-check vs warmed-up official `sequence-jacobian` Numba JIT: `28.81 ms` warm, `342.4 ms` cold)

Achieves **Parity Class A**: `max |err| = 4.01e-15` (`0.000e+00` on `a_ss`/`c_ss`/`D_ss`, worst non-zero $\ell_\infty$ `rel_err = 1.06e-14`) vs strict Fair NEON-C, `9.74e-15` vs strict 1×4 C, and `1.23e-11` (`1.18e-10` worst $\ell_\infty$ relative error on non-zero tensors) vs independent Python NumPy/SciPy.

<p align="center">
  <img src="assets/ssj_benchmark.png" alt="HANK Consumption Jacobian and Live Apple M5 Max Fair-C Benchmark Throughput" width="100%" />
</p>

---

## Model Specialization, Calibration & Data Provenance

> **Explicit Provenance Notice:** `data/abrs_hank_input.bin` contains deterministic grids, Rouwenhorst Markov transitions, and shock paths for an **authors'-own ABRS-style log-utility, fixed-income, rigid-price 1-Asset HANK specialization** (Intertemporal Keynesian Cross closure). It is **not** raw household survey microdata, and it is **not** the published ABRS (2021, *Econometrica* 89(5): 2375–2408, DOI: `10.3982/ECTA17434`, Supplement Table B.II / `hank.py`) endogenous-labor NKPC calibration. Pinned SHA-256 checksums for both the input dataset and the deterministic `dist/ssj_arm64` binary are recorded in [`data/manifest.json`](data/manifest.json).

### Exact Differences vs Published ABRS (2021) Table B.II / `hank.py`

| Feature / Parameter | Published ABRS (2021) Table B.II / `hank.ipynb` | This Repo (`ssj-silicon`) | Reason / Impact |
|---|---|---|---|
| Bond supply $B_{ss}$ | `5.6` quarterly GDP (`1.4` annual GDP) | `1.4` quarterly GDP (`0.35` annual GDP) | Lower liquidity yields higher impact MPC (`0.336`) and constrained share (`44.93%`) |
| Inverse EIS $\sigma$ | `2.0` (EIS = `0.5`) | `1.0` (log utility, $u'(c)=c^{-1}$) | Enables exact IEEE-754 `fdiv.2d` inversion without transcendental `pow()` |
| Labor supply | Endogenous (inverse Frisch $\varphi = 2.0$) | Fixed income (no labor-supply block) | Isolates pure incomplete-markets consumption-savings block |
| Asset grid points $n_a$ | `500` | `128` | Compact double-exponential grid (`grids.asset_grid` formula) |
| Upper asset bound $a_{\max}$ / horizon $T$ | `150` / `300` (`hank.ipynb`) | `500` / `200` | 50-year quarterly sequence-space truncation |
| General equilibrium closure | NKPC + Taylor monetary policy rule | Rigid-price real-rate Keynesian cross | Linear GE system $(I_T - J^{C,Y}) dY = \text{rhs}$ |

*(Note: calibrated $\beta^* = 0.9820214183557082$ sits near ABRS's published `0.982` only by coincidence under this different $(B_{ss}, \sigma)$ parameterization.)*

### Specialization Parameters (`data/abrs_hank_input.bin`)

| Parameter | Value | Description |
|---|---|---|
| $n_a$ | `128` | Double-exponential asset grid on $[0, 500]$ (`sequence-jacobian` `grids.asset_grid` formula) |
| $n_e$ | `7` | Rouwenhorst (1995) idiosyncratic log-income Markov chain ($\rho_e = 0.966$, $\sigma_e = 0.5$, exact binomial $\pi_{ss}$) |
| $T$ | `200` | Sequence-space truncation horizon (50 years quarterly) |
| $\sigma$ | `1.0` | CRRA log utility ($u'(c) = c^{-1}$, exact IEEE-754 `fdiv.2d`) |
| $r_{ss}$ | `0.005` | Quarterly real interest rate (2.0% annualized) |
| $B_{ss}$ | `1.4` | Steady-state liquid asset supply (35% annual GDP; $Z_{ss} = 1 - r_{ss} B_{ss} = 0.993$) |
| $\beta^*$ | `0.9820214183557082` | Calibrated quarterly discount factor clearing $A_{ss} = B_{ss}$ to `1.15e-14` |
| $h$ | `1e-4` | Forward finite-difference step for Fake-News backward impulses |
| Monetary shock | $dr_t = -0.0025 \cdot 0.7^t$ | `-25 bps` quarterly (`-100 bps` annualized) real-rate cut, balanced debt ($dB_t = 0$) |
| Fiscal transfer | $dB_t = 0.01 \cdot 0.8^t$ | `+1%` quarterly GDP deficit-financed transfer ($-dT_t = dB_t - (1+r_{ss})dB_{t-1}$) |

### Key Steady-State & General Equilibrium Outputs (`dist/ssj_arm64`)

Binary outputs store exact IEEE-754 binary64 values; the pure-ARM64 stdout printer (`_print_f64_17`) formats 17 decimal digits via iterative base-10 scaling + `fcvtns` (guarded against NaN/Inf, accurate to ~1–2 ULP in the 17th displayed digit rather than a full Ryu/Dragonbox correctly-rounded formatter):

| Quantity | Value (`dist/ssj_arm64` stdout) | Economic Check |
|---|---|---|
| Steady-state assets $A_{ss}$ | `1.3999999999999884e+00` | Asset-market residual $|A_{ss} - B_{ss}| = 1.15 \times 10^{-14}$ |
| Steady-state consumption $C_{ss}$ | `9.9999999999848464e-01` | Steady-state Walras' Law $|C_{ss} - Y_{ss}| = 1.52 \times 10^{-12}$ |
| Impact MPC $J^{C,Y}_{0,0}$ | `3.3551929918547740e-01` | **44.93% borrowing-constrained** ($a' = a_{\min}$; distinct from 45.74% mass at current $a = a_{\min}$) |
| Anticipated peak $J^{C,Y}_{10,10}$ | `3.1296175291492316e-01` | Non-zero anticipatory buildup for $t < 10$ |
| Monetary impact GDP $dY^{\text{mon}}_0$ | `7.7481289794353184e-03` | `+0.775%` GDP; full-horizon GE Walras $\max_{t<200} |dA^{\text{mon}}_t| = 6.41 \times 10^{-9}$ (at $t=199$) |
| Fiscal impact GDP $dY^{\text{fisc}}_0$ | `4.3958316077302024e-03` | Non-Ricardian transfer multiplier `0.440`; full-horizon $\max_{t<200} |dA^{\text{fisc}}_t - dB_t| = 2.56 \times 10^{-9}$ (at $t=199$) |

---

## Verified Equal-Trial Fair-C Benchmark Results (Apple M5 Max, macOS arm64)

All 6 local implementations were benchmarked across **15 post-warmup trials** on **Apple M5 Max** (macOS arm64, Apple Clang 21.0.0); all 5 native binaries were **interleaved per trial** with rotating order to equalize thermal/frequency drift (`data/benchmark_results.json`). All native binaries serialize timing with `isb; mrs cntvct_el0` and divide by `cntfrq_el0` (`dist/ssj_arm64` declares `LC_BUILD_VERSION` macOS 14.0, where XNU exposes the legacy 24 MHz virtual counter scale, while Clang binaries target the host SDK's 1 GHz ARMv8.6 counter; both convert identically to physical milliseconds via `ticks * 1e3 / cntfrq_hz`).

| Implementation | Blocking / Compiler Flags | Compute Median (ms) | Wall Median (ms) | Stage 1 SS (ms) | Stage 2 FN (ms) | Stage 3 GE (ms) | Ratio vs ARM64 (Compute) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`baselines/c/ssj_c_simd`** (`-O3 -mcpu=native`, strict FP64) | **Matched full-pipeline NEON + 4×4 GEMM** | **8.977** | **11.744** | **1.336** | **7.185** | 0.477 | **0.892×** *(Fair-C is **1.12× faster**, exact FP64 parity)* |
| `baselines/c/ssj_c_simd_fast` (`-O3 -mcpu=native -ffast-math`) | **Matched full-pipeline NEON + 4×4 GEMM** | 9.033 | 11.926 | 1.357 | 7.187 | 0.470 | **0.897×** *(1.11× faster; trades FP64 strictness)* |
| **`dist/ssj_arm64`** (Raw ARM64, 16.2 KiB, 0 libc calls) | 4×4 NEON hand-emitted | 10.070 | 12.972 | 1.748 | 7.778 | 0.542 | **1.00× (ARM64 baseline)** |
| `baselines/c/ssj_c_fast` (`-O3 -mcpu=native -ffast-math`) | 1×4 column-unrolled auto-vec | 16.034 | 19.122 | 2.214 | 13.355 | 0.447 | **1.59× slower** |
| `baselines/c/ssj_c` (`-O3 -mcpu=native`, strict FP64) | 1×4 scalar (no reassociation) | 36.612 | 39.770 | 2.687 | 33.400 | 0.524 | **3.64× slower** *(4.29× on FN)* |
| `baselines/python/ssj_oracle.py` (NumPy + Accelerate) | Vectorized NumPy + BLAS | 37.253 | 94.414 | 13.973 | 22.876 | **0.330** | **3.70× slower** *(7.28× wall)* |

*(Reference cross-check from prior Apple M5 run with cached official `sequence-jacobian` Numba JIT, 15 warm solves: `28.808 ms` warm compute / `342.4 ms` cold JIT; not re-timed on this offline Apple M5 Max audit host.)*

**Fair-C Scientific Integrity Audit — Root Cause of the `1.13× → 0.89×` Reversal:**
- An earlier revision of `baselines/c/ssj_c_simd.c` reported `11.13 ms` strict `-O3` (`1.13×` slower than raw ARM64), attributing the edge to hand-written Stage-1 kernels. Instruction-level profiling and disassembly on Apple M5 Max uncovered **two real handicaps** in that earlier NEON-C baseline:
  1. **Apple Silicon partial store-to-load forwarding (STLF) stall from Clang `ldp`/`stp` coalescing in `forward_step` (`~1.7 ms` penalty across 909 calls):** Clang's `AArch64LoadStoreOptimizer` merged `dm[k] += p * d; dm[k + 1] += (1 - p) * d;` into 16-byte paired `ldp`/`stp` (and `ldr q`/`str q` under `-ffast-math`). Because the monotone EGM asset policy steps `k → k + 1` across consecutive asset grid points, a 16-byte store to `dm[k..k+1]` followed by a 16-byte load at `dm[k+1..k+2]` partially overlaps by 8 bytes, stalling Apple Silicon's store-forwarding queue (~12–15 cycles/point), whereas `dist/ssj_arm64` used separate 8-byte `ldr d`/`str d`. Promoting `(dm[k], dm[k+1])` in pure C registers (`prev_k`, `v0`, `v1`) preserves the **exact bit-for-bit IEEE-754 summation order** for arbitrary `idx[]` while eliminating the partial-STLF hazard.
  2. **Unvectorized auxiliary loops (`~0.35 ms` penalty):** `diff_and_copy` (950 calls in Stage 1) previously placed a per-element `if (is_nan_bits(d))` early exit inside the inner loop, blocking Clang auto-vectorization; steady-state aggregates, Stage-2 direct responses (400 calls), `lu_solve`, and `matvec` were also scalar strict-FP64 loops forbidden from reassociating into `fmla.2d`. Upgrading them to matched `<arm_neon.h>` intrinsics (`vmaxq_f64`/`vmaxvq_f64` emitting NaN-propagating `fmax.2d`/`fmaxp.2d`, plus `vfmaq_f64`/`vpaddd_f64`) matches `dist/ssj_arm64` kernel-for-kernel.
- Once both handicaps are removed under strict IEEE-754 `-O3 -mcpu=native` (zero `-ffast-math`), compiled C reaches **`8.977 ms`** (`0.892×` of ARM64 — **1.12× faster** than raw ARM64's `10.070 ms`, while keeping exact `0.000e+00` parity on `a_ss`/`c_ss`/`D_ss` and `4.011e-15` worst `max_abs` across all 12 tensors), thanks to LLVM's 4× NEON-unrolled `matmul_small_left`, 4× `fdiv.2d` in `egm_step`, and pairwise `faddp.2d` + `str q` epilogue in the 4×4 Fake-News GEMM.
- In `baselines/c/ssj_c.c` (1×4 column-unrolled), strict IEEE-754 C still forbids Clang from reassociating the scalar dot-product accumulation into vector lanes (`36.61 ms`), illustrating how much of the naive `3.64×` speedup over scalar `-O3` C comes from explicit NEON intrinsics rather than bypassing the compiler.

---

## Parity Verification (Parity Class A)

Verified elementwise across all 12 output tensors (steady-state policies, stationary distribution, Fake-News matrix $F^{C,Y}$, all four $200 \times 200$ Sequence-Space Jacobians, and monetary/fiscal GE IRFs). Relative error reports the **true $\ell_\infty$ relative error** $\max |a - b| / \max(\max |b|, 10^{-15})$; `dA_mon` is identically zero in equilibrium by Walras' Law, so only its absolute error is meaningful:

| Tensor | Shape | Max Abs vs Fair NEON-C (`-O3`) | True $\ell_\infty$ Rel vs Fair NEON-C | Max Abs vs 1×4 C (`-O3`) | Max Abs vs Python NumPy | True $\ell_\infty$ Rel vs Python NumPy |
|---|---|---:|---:|---:|---:|---:|
| `a_ss` | `(7, 128)` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.137e-13` | `2.305e-16` |
| `c_ss` | `(7, 128)` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.137e-13` | `9.327e-15` |
| `D_ss` | `(7, 128)` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `1.010e-15` | `5.381e-15` |
| `F_CY` | `(200, 200)` | `1.110e-15` | `3.309e-15` | `3.250e-15` | `8.519e-13` | `2.539e-12` |
| `J_Cr` | `(200, 200)` | `2.436e-15` | `4.007e-15` | `6.752e-15` | `4.462e-12` | `7.341e-12` |
| `J_Ar` | `(200, 200)` | `4.011e-15` | `5.872e-16` | `9.743e-15` | `1.229e-11` | `1.800e-12` |
| `J_CY` | `(200, 200)` | `1.152e-15` | `3.433e-15` | `3.971e-15` | `4.332e-12` | `1.291e-11` |
| `J_AY` | `(200, 200)` | `1.443e-15` | `2.172e-15` | `6.320e-15` | `9.700e-12` | `1.460e-11` |
| `dY_mon` | `(200,)` | `8.229e-17` | `1.062e-14` | `5.091e-16` | `9.181e-13` | `1.185e-10` |
| `dA_mon` | `(200,)` | `2.126e-16` | *N/A (zero)* | `1.331e-15` | `3.760e-12` | *N/A (zero by Walras' Law)* |
| `dY_fisc` | `(200,)` | `4.501e-17` | `1.024e-14` | `8.920e-17` | `2.301e-13` | `5.235e-11` |
| `dA_fisc` | `(200,)` | `9.519e-17` | `9.519e-15` | `1.576e-16` | `9.345e-13` | `9.345e-11` |

- **Overall Parity Class:** **Class A** (`max_abs <= 4.01e-15` and non-zero $\ell_\infty$ `rel_err <= 1.06e-14` vs strict Fair NEON-C; `max_abs < 1e-13` vs strict 1×4 C; `max_abs < 1e-10` and true $\ell_\infty$ `rel_err < 1e-9` on all non-zero tensors vs Python NumPy). Note that Fair NEON-C `-ffast-math` drifts to `max_abs = 1.34e-11` due to reciprocal approximation/reassociation.
- **Live Official `sequence-jacobian` Cross-Check** (`baselines/python/sj_package_oracle.py`, custom `@sj.het` block matching this specialization): steady-state `a_ss` matches to `2.07e-10` abs (`4.20e-13` rel), GE IRFs match to `2.16e-8` (`dY_mon`), `6.41e-9` (`dA_mon`), `1.30e-8` (`dY_fisc`), and `2.56e-9` (`dA_fisc`), and the four $200 \times 200$ Jacobians match to `5.18e-7`–`4.53e-5` (the $O(h)$ difference between propagating nonlinear $V_a^{(s)}$ directly vs `sequence-jacobian`'s per-step tangent rescaling at $h = 10^{-4}$).
- **Independent Nonlinear Brute-Force Check** (`tests/test_parity.py`): verifies both income-shock (`J_CY[:, 10]`, `J_AY[:, 10]`) and real-rate-shock (`J_Cr[:, 10]`, `J_Ar[:, 10]`) Fake-News columns against direct nonlinear sequence perturbations at $h = 10^{-6}$.

---

## Hand-Emitted ARM64 + 128-bit NEON Disassembly (`otool -tvj dist/ssj_arm64`)

`dist/ssj_arm64` contains **1,812 ARM64 instructions**, including **132 explicit 128-bit NEON SIMD instructions** (`37 fmla.2d`, `36 eor.16b`, `32 faddp.2d`, `6 dup.2d`, `5 fadd.2d`, `4 fsub.2d`, `4 fmul.2d`, `3 fmls.2d`, `1 fneg.2d`, `1 fmaxp.2d`, `1 fmax.2d`, `1 fdiv.2d`, `1 fabs.2d`). Full-disassembly hygiene verification (`tests/test_binary_hygiene.py`) confirms zero `mov *, xzr/wzr`, zero `mov x*, sp` in `_main`, and only the two intentional `ADD Xd, SP, #0` stack-buffer pointer setups in `_print_f64_17`.

The Fake-News matrix step $F^{O,x}_{1:T, :} = \mathbf{E}^O (\mathbf{D}^x)^T$ (`285.3 MFLOPs` across all 4 Jacobians) is driven by a **4×4 register-blocked 128-bit NEON FP64 microkernel** holding 16 independent accumulators in `v16..v31` (zero callee-saved SIMD spills, 32 FP64 FMAs per 8 vector loads; **36.7 GFLOP/s Stage-2 effective rate** on Apple M5 Max dividing the 285.3 MFLOPs GEMM by total Stage-2 time `7.778 ms`, which also includes backward EGM/lottery impulses and expectation propagation — so the GEMM microkernel itself runs above this Stage-2 average):

| Address | Machine Word | Instruction | Role in 4×4 NEON Fake-News GEMM |
|---|---|---|---|
| `0x100002618` | `3cc10400` | `ldr q0, [x0], #0x10` | Load 2×FP64 from expectation row $E^O_{t}$ |
| `0x10000261c` | `3cc10421` | `ldr q1, [x1], #0x10` | Load 2×FP64 from expectation row $E^O_{t+1}$ |
| `0x100002620` | `3cc10442` | `ldr q2, [x2], #0x10` | Load 2×FP64 from expectation row $E^O_{t+2}$ |
| `0x100002624` | `3cc10463` | `ldr q3, [x3], #0x10` | Load 2×FP64 from expectation row $E^O_{t+3}$ |
| `0x100002628` | `3cc10484` | `ldr q4, [x4], #0x10` | Load 2×FP64 from distribution impulse $\mathcal{D}^x_{s}$ |
| `0x10000262c` | `3cc104a5` | `ldr q5, [x5], #0x10` | Load 2×FP64 from distribution impulse $\mathcal{D}^x_{s+1}$ |
| `0x100002630` | `3cc104c6` | `ldr q6, [x6], #0x10` | Load 2×FP64 from distribution impulse $\mathcal{D}^x_{s+2}$ |
| `0x100002634` | `3cc104e7` | `ldr q7, [x7], #0x10` | Load 2×FP64 from distribution impulse $\mathcal{D}^x_{s+3}$ |
| `0x100002638` | `4e64cc10` | `fmla.2d v16, v0, v4` | Tile `(0,0)` 2-wide FP64 fused multiply-accumulate |
| `0x10000263c` | `4e65cc11` | `fmla.2d v17, v0, v5` | Tile `(0,1)` 2-wide FP64 FMA *(16 total across `v16..v31`)* |
| `0x100002674` | `4e67cc7f` | `fmla.2d v31, v3, v7` | Tile `(3,3)` 2-wide FP64 FMA |
| `0x100002678` | `f1000508` | `subs x8, x8, #0x1` | Decrement `N / 2` vector loop counter |
| `0x10000267c` | `54fffce1` | `b.ne 0x100002618` | Loop across $N = n_e \cdot n_a = 896$ state-space points |
| `0x100002680` | `7e70da10` | `faddp.2d d16, v16` | Horizontal lane sum reducing NEON pair to scalar FP64 |

---

## Reproduction

```bash
# Run all 6 local CI verification gates (read-only pinned hash verify, ARM64 build + hash check,
# all 4 C baselines, full-disasm hygiene, Parity Class A + safety guards, local CI cost guard)
./scripts/verify.sh

# Run the standalone raw ARM64 binary directly
./dist/ssj_arm64 data/abrs_hank_input.bin /tmp/ssj_arm64_out.bin

# Re-run 15-trial interleaved benchmarks and regenerate assets/ssj_benchmark.png
python3 scripts/benchmark.py
python3 scripts/make_visuals.py
```

---

## Scope, Runtime Safety & Where We Lose

1. **Log Utility ($\sigma = 1$) & Fixed-Income Specialization:** `dist/ssj_arm64` hardcodes CRRA $\sigma = 1$ with fixed income so $(u')^{-1}(W) = W^{-1}$ executes via exact IEEE-754 `fdiv.2d` without transcendental `pow()` calls. Arbitrary EIS ($\sigma \neq 1$) or endogenous labor supply would require emitting a minimax `exp`/`log` NEON kernel and labor-choice root solver.
2. **Where Compiled C, Accelerate BLAS & `sequence-jacobian` Win:**
   - **Matched Fair NEON-C (`ssj_c_simd`, strict `-O3 -mcpu=native`):** beats hand-emitted ARM64 across all three stages (`8.977 ms` vs `10.070 ms`, `1.12×` faster; SS `1.336` vs `1.748 ms`, FN `7.185` vs `7.778 ms`, GE `0.477` vs `0.542 ms`) with identical strict-IEEE-754 parity (`max_abs = 4.01e-15`) and portable C source.
   - **Apple Accelerate / NumPy Stage-3 LU:** `np.linalg.solve` (Accelerate LAPACK) completes Stage 3 in `0.33 ms` vs `0.54 ms` for our scalar/NEON LU, and vendor BLAS (`cblas_dgemm`) scales much better for very large $T$ or dense 2-asset state spaces.
   - **General DAG models (`sequence-jacobian`):** Multi-block models (2-asset HANK with illiquid capital, endogenous labor, sticky-wage NKPC + Taylor rule, or nonlinear transition paths) belong in a general DAG composer like `sequence-jacobian`, where Python expressiveness beats hand-emitted machine code for model iteration.
3. **Enforced Runtime Input & Numerical Safety Guards:** Both `dist/ssj_arm64` and the C baselines validate mapped file length against overflow-checked header dimensions (`n_a in [4, 65536]` even, `n_e in [1, 1024]`, `T in [12, 4096]` even, `N <= 1,048,576`, finite positive `beta`, `tol_egm`, `tol_dist`, `h_fd`), check anonymous `mmap` / allocation failure (exit 6), reject non-convergent EGM/distribution runs or NaN iterates (exits 7/8), reject singular or NaN LU pivots (`!(fabs(piv) > 1e-14)`, exit 3), and guard `_print_f64_17` against NaN/`±Inf`. All guards are verified with timeout tests in `tests/test_parity.py`.
4. **macOS Apple Silicon Only:** The Mach-O container, ad-hoc SHA-256 `LC_CODE_SIGNATURE`, and XNU `svc #0x80` syscall numbers target `arm64-apple-darwin` exclusively.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (ssj-silicon, Apple M5 Max Fair-C Re-Audit):** **No — Compiled Rust / C with matched full-pipeline NEON intrinsics (`-O3 -mcpu=native`, strict IEEE-754) wins (`0.892×` Fair-C/ARM64 ratio; Fair-C is `1.12×` faster than raw ARM64+NEON).** Removing two hidden handicaps from the earlier C baseline (Clang's `ldp`/`stp` 8-byte partial store-to-load forwarding stall in `forward_step` and unvectorized Stage 1/2/3 auxiliary loops) flips the earlier `1.13×` ARM64 edge to a `1.12×` strict Fair-C win (`8.977 ms` vs `10.070 ms`, `max_abs = 4.01e-15`). Raw ARM64+NEON still demonstrates a `16,630 B` zero-import Mach-O artifact, while Rust/C + NEON intrinsics delivers higher throughput with strict FP64 parity, compile-time memory safety, cross-platform portability, and trivial multi-threading.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched Fair NEON-C / LLVM (`-O3 -mcpu=native`, strict FP64) | Scalar 1×4 C (`-O3` strict) | High-Level Baseline (NumPy/SciPy) |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Auclert et al. HANK SSJ Fake-News GE (strict FP64)`) | `10.070 ms` (`1.00×`) | **`8.977 ms`** (**`0.892×`**, **1.12× faster**) | `36.612 ms` (`3.64×`) | `37.253 ms` compute / `94.414 ms` wall (`3.70×` / `7.28×`) |
| **Binary Footprint & Imports** | **`16,630 B`**, `132` NEON vector ops, **`0` libc/libm imports** | `51,000 B` (`clang`/LLVM; same backend as `rustc`) | `50,888 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
