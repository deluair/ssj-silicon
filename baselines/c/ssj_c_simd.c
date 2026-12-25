/*
 * Matched Fair NEON-intrinsics C baseline for an ABRS-style
 * (Auclert, Bardoczy, Rognlie & Straub 2021) log-utility, fixed-income,
 * rigid-price 1-Asset HANK Sequence-Space Jacobian specialization.
 *
 * Implements the EXACT same 128-bit NEON FP64 microkernels across all three stages as
 * `dist/ssj_arm64`:
 *   - Stage 1: NEON `vmaxq_f64`/`vmaxvq_f64` (`fmax.2d`/`fmaxp.2d`) NaN-propagating
 *     `diff_and_copy_neon`, sliding-window register-promoted Young lottery scatter
 *     (exact bit-for-bit FP64 order; avoids Clang `ldp`/`stp` 8B partial store-to-load
 *     forwarding stalls on Apple Silicon), and NEON `vfmaq_f64` steady-state aggregates.
 *   - Stage 2: NEON `vfmaq_f64` direct responses and 4x4 register-blocked 128-bit NEON
 *     FP64 Fake-News GEMM (16 `float64x2_t` accumulators via `vfmaq_f64` + `vpaddd_f64`).
 *   - Stage 3: NEON `vfmaq_f64` `lu_solve` and `matvec`, plus serialized
 *     `isb; mrs cntvct_el0` timing.
 *
 * Compiled as both:
 *   - Strict FP64: clang -O3 -mcpu=native -Wall -Wextra -o baselines/c/ssj_c_simd baselines/c/ssj_c_simd.c -lm
 *   - Fast-math:   clang -O3 -mcpu=native -ffast-math -Wall -Wextra -o baselines/c/ssj_c_simd_fast baselines/c/ssj_c_simd.c -lm
 */

#include <arm_neon.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define INPUT_MAGIC  0x53534A315F41524DULL
#define OUTPUT_MAGIC 0x53534A4F55543031ULL

typedef struct {
    uint64_t magic;
    uint64_t n_a;
    uint64_t n_e;
    uint64_t T;
    uint64_t max_egm_iter;
    uint64_t max_dist_iter;
    double beta;
    double r_ss;
    double Z_ss;
    double B_ss;
    double tol_egm;
    double tol_dist;
    double h_fd;
    double reserved0;
    uint64_t reserved1;
    uint64_t reserved2;
} InputHeader;

typedef struct {
    uint64_t magic;
    uint64_t n_a;
    uint64_t n_e;
    uint64_t T;
    uint64_t egm_iters;
    uint64_t dist_iters;
    uint64_t ticks_total;
    uint64_t cntfrq_hz;
    uint64_t ticks_ss;
    uint64_t ticks_fn;
    uint64_t ticks_ge;
    double A_ss;
    double C_ss;
    double mpc_impact;
    double dY_mon_0;
    double dY_fisc_0;
} OutputHeader;

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static inline int is_finite_bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline int is_nan_bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return (((u >> 52) & 0x7FFULL) == 0x7FFULL) && ((u & 0x000FFFFFFFFFFFFFULL) != 0ULL);
}

static void *alloc64(size_t bytes) {
    size_t rounded = ((bytes + 63U) / 64U) * 64U;
    if (rounded == 0) rounded = 64U;
    void *ptr = aligned_alloc(64U, rounded);
    if (!ptr) {
        fprintf(stderr, "Allocation failed (%zu bytes)\n", rounded);
        exit(6);
    }
    return ptr;
}

/*
 * NEON convergence norm & copy: dst_old <- src_new, returning max_k |src_new[k] - dst_old[k]|.
 * Uses ARM64 fmax.2d / fmaxp.2d (vmaxq_f64 / vmaxvq_f64), which strictly propagate IEEE-754 NaN,
 * matching `dist/ssj_arm64:_diff_and_copy` without a per-element branch blocking vectorization.
 */
static double diff_and_copy_neon(double *restrict dst_old, const double *restrict src_new, size_t N) {
    float64x2_t m0 = vdupq_n_f64(0.0);
    float64x2_t m1 = vdupq_n_f64(0.0);
    size_t k = 0;
    for (; k + 4 <= N; k += 4) {
        float64x2_t o0 = vld1q_f64(dst_old + k);
        float64x2_t n0 = vld1q_f64(src_new + k);
        float64x2_t o1 = vld1q_f64(dst_old + k + 2);
        float64x2_t n1 = vld1q_f64(src_new + k + 2);
        m0 = vmaxq_f64(m0, vabsq_f64(vsubq_f64(n0, o0)));
        m1 = vmaxq_f64(m1, vabsq_f64(vsubq_f64(n1, o1)));
        vst1q_f64(dst_old + k, n0);
        vst1q_f64(dst_old + k + 2, n1);
    }
    for (; k + 2 <= N; k += 2) {
        float64x2_t o0 = vld1q_f64(dst_old + k);
        float64x2_t n0 = vld1q_f64(src_new + k);
        m0 = vmaxq_f64(m0, vabsq_f64(vsubq_f64(n0, o0)));
        vst1q_f64(dst_old + k, n0);
    }
    m0 = vmaxq_f64(m0, m1);
    double max_diff = vmaxvq_f64(m0);
    for (; k < N; ++k) {
        double d = fabs(src_new[k] - dst_old[k]);
        if (is_nan_bits(d)) return d;
        if (d > max_diff) max_diff = d;
        dst_old[k] = src_new[k];
    }
    return max_diff;
}

/* Dense small-left matmul: out[n_e, n_a] = scale * (M[n_e, n_e] @ X[n_e, n_a]) */
static void matmul_small_left(
    double *restrict out,
    const double *restrict M,
    const double *restrict X,
    size_t n_e,
    size_t n_a,
    double scale
) {
    for (size_t j = 0; j < n_e; ++j) {
        double *restrict oj = out + j * n_a;
        double m0 = scale * M[j * n_e + 0];
        const double *restrict x0 = X;
        for (size_t i = 0; i < n_a; ++i) {
            oj[i] = m0 * x0[i];
        }
        for (size_t k = 1; k < n_e; ++k) {
            double mk = scale * M[j * n_e + k];
            const double *restrict xk = X + k * n_a;
            for (size_t i = 0; i < n_a; ++i) {
                oj[i] += mk * xk[i];
            }
        }
    }
}

/* Single Carroll (2006) EGM backward step */
static void egm_step(
    double *restrict Va_out,
    double *restrict a_pol,
    double *restrict c_pol,
    double *restrict scratch_W,
    const double *restrict Va_next,
    const double *restrict a_grid,
    const double *restrict e_grid,
    const double *restrict Pi,
    size_t n_e,
    size_t n_a,
    double beta,
    double r,
    double Z
) {
    const double one_plus_r = 1.0 + r;
    matmul_small_left(scratch_W, Pi, Va_next, n_e, n_a, beta);

    for (size_t j = 0; j < n_e; ++j) {
        double *restrict m_endog = scratch_W + j * n_a;
        for (size_t i = 0; i < n_a; ++i) {
            m_endog[i] = (1.0 / m_endog[i]) + a_grid[i];
        }

        double *restrict ap = a_pol + j * n_a;
        double *restrict cp = c_pol + j * n_a;
        double *restrict vo = Va_out + j * n_a;
        const double Ze = Z * e_grid[j];
        size_t idx = 0;

        for (size_t i = 0; i < n_a; ++i) {
            double m = one_plus_r * a_grid[i] + Ze;
            double a_val;
            if (m <= m_endog[0]) {
                a_val = a_grid[0];
            } else if (m >= m_endog[n_a - 1]) {
                a_val = a_grid[n_a - 1];
            } else {
                while (idx < n_a - 2 && m_endog[idx + 1] < m) {
                    idx++;
                }
                double t = (m - m_endog[idx]) / (m_endog[idx + 1] - m_endog[idx]);
                a_val = a_grid[idx] + t * (a_grid[idx + 1] - a_grid[idx]);
            }
            ap[i] = a_val;
            double c_val = m - a_val;
            cp[i] = c_val;
            vo[i] = one_plus_r / c_val;
        }
    }
}

/* Compute Young (2010) lottery indices & lower-bracket weights for a_pol */
static void get_lottery(
    uint64_t *restrict idx_out,
    double *restrict w_out,
    const double *restrict a_pol,
    const double *restrict a_grid,
    size_t n_e,
    size_t n_a
) {
    for (size_t j = 0; j < n_e; ++j) {
        const double *restrict ap = a_pol + j * n_a;
        uint64_t *restrict io = idx_out + j * n_a;
        double *restrict wo = w_out + j * n_a;
        size_t k = 0;
        for (size_t i = 0; i < n_a; ++i) {
            double a = ap[i];
            if (a <= a_grid[0]) {
                io[i] = 0;
                wo[i] = 1.0;
            } else if (a >= a_grid[n_a - 1]) {
                io[i] = n_a - 2;
                wo[i] = 0.0;
            } else {
                while (k < n_a - 2 && a_grid[k + 1] <= a) {
                    k++;
                }
                while (k > 0 && a_grid[k] > a) {
                    k--;
                }
                double w = (a_grid[k + 1] - a) / (a_grid[k + 1] - a_grid[k]);
                if (w < 0.0) w = 0.0;
                if (w > 1.0) w = 1.0;
                io[i] = (uint64_t)k;
                wo[i] = w;
            }
        }
    }
}

/* Forward distribution step: D_out = PiT @ L(D_in) */
static void forward_step(
    double *restrict D_out,
    double *restrict D_mid,
    const double *restrict D_in,
    const uint64_t *restrict idx,
    const double *restrict w,
    const double *restrict PiT,
    size_t n_e,
    size_t n_a
) {
    memset(D_mid, 0, n_e * n_a * sizeof(double));
    if (n_a == 0) return;
    for (size_t j = 0; j < n_e; ++j) {
        const double *restrict din = D_in + j * n_a;
        const uint64_t *restrict ij = idx + j * n_a;
        const double *restrict wj = w + j * n_a;
        double *restrict dm = D_mid + j * n_a;
        /*
         * Sliding-window register promotion for (dm[k], dm[k+1]).
         * Preserves the exact bit-for-bit IEEE-754 accumulation order for any idx[]
         * while eliminating Clang's ldp/stp 16B coalescing -> 8B partial store-to-load
         * forwarding hazard on Apple Silicon when monotone lottery brackets step k -> k+1.
         */
        size_t prev_k = (size_t)ij[0];
        double v0 = dm[prev_k];
        double v1 = dm[prev_k + 1];
        for (size_t i = 0; i < n_a; ++i) {
            size_t k = (size_t)ij[i];
            double d = din[i];
            double p = wj[i];
            if (k == prev_k) {
                v0 += p * d;
                v1 += (1.0 - p) * d;
            } else if (k == prev_k + 1) {
                dm[prev_k] = v0;
                prev_k = k;
                v0 = v1 + p * d;
                v1 = dm[k + 1] + (1.0 - p) * d;
            } else {
                dm[prev_k] = v0;
                dm[prev_k + 1] = v1;
                prev_k = k;
                v0 = dm[k] + p * d;
                v1 = dm[k + 1] + (1.0 - p) * d;
            }
        }
        dm[prev_k] = v0;
        dm[prev_k + 1] = v1;
    }
    matmul_small_left(D_out, PiT, D_mid, n_e, n_a, 1.0);
}

/* Adjoint expectation step: X_out = L^T(Pi @ X_in) */
static void expect_step(
    double *restrict X_out,
    double *restrict X_mid,
    const double *restrict X_in,
    const uint64_t *restrict idx,
    const double *restrict w,
    const double *restrict Pi,
    size_t n_e,
    size_t n_a
) {
    matmul_small_left(X_mid, Pi, X_in, n_e, n_a, 1.0);
    for (size_t j = 0; j < n_e; ++j) {
        const double *restrict xm = X_mid + j * n_a;
        const uint64_t *restrict ij = idx + j * n_a;
        const double *restrict wj = w + j * n_a;
        double *restrict xo = X_out + j * n_a;
        for (size_t i = 0; i < n_a; ++i) {
            size_t k = (size_t)ij[i];
            double p = wj[i];
            xo[i] = p * xm[k] + (1.0 - p) * xm[k + 1];
        }
    }
}

/*
 * Matched 4x4 register-blocked 128-bit NEON FP64 Fake-News GEMM & Jacobian accumulation.
 * Mirrors `silicon/build_ssj.py:_build_fake_news_and_J` tile-for-tile:
 *   16 float64x2_t accumulators (4 expectation rows x 4 distribution-impulse columns),
 *   8 vector loads per 16 vfmaq_f64 (32 FP64 FMAs = 64 FLOPs per k-step of 2 doubles).
 */
static void build_fake_news_and_J_neon4x4(
    double *restrict F,
    double *restrict J,
    const double *restrict dO_dir,
    const double *restrict E_O,
    const double *restrict dD,
    size_t T,
    size_t N
) {
    memcpy(F, dO_dir, T * sizeof(double));

    const size_t M = T - 1;
    size_t t_idx = 0;

    /* 4x4 register-blocked NEON main tiles */
    for (; t_idx + 4 <= M; t_idx += 4) {
        const double *restrict e0 = E_O + (t_idx + 0) * N;
        const double *restrict e1 = E_O + (t_idx + 1) * N;
        const double *restrict e2 = E_O + (t_idx + 2) * N;
        const double *restrict e3 = E_O + (t_idx + 3) * N;
        double *restrict f0 = F + (t_idx + 1) * T;
        double *restrict f1 = F + (t_idx + 2) * T;
        double *restrict f2 = F + (t_idx + 3) * T;
        double *restrict f3 = F + (t_idx + 4) * T;

        size_t s = 0;
        for (; s + 4 <= T; s += 4) {
            const double *restrict d0 = dD + (s + 0) * N;
            const double *restrict d1 = dD + (s + 1) * N;
            const double *restrict d2 = dD + (s + 2) * N;
            const double *restrict d3 = dD + (s + 3) * N;

            float64x2_t c00 = vdupq_n_f64(0.0), c01 = vdupq_n_f64(0.0), c02 = vdupq_n_f64(0.0), c03 = vdupq_n_f64(0.0);
            float64x2_t c10 = vdupq_n_f64(0.0), c11 = vdupq_n_f64(0.0), c12 = vdupq_n_f64(0.0), c13 = vdupq_n_f64(0.0);
            float64x2_t c20 = vdupq_n_f64(0.0), c21 = vdupq_n_f64(0.0), c22 = vdupq_n_f64(0.0), c23 = vdupq_n_f64(0.0);
            float64x2_t c30 = vdupq_n_f64(0.0), c31 = vdupq_n_f64(0.0), c32 = vdupq_n_f64(0.0), c33 = vdupq_n_f64(0.0);

            for (size_t k = 0; k < N; k += 2) {
                float64x2_t ve0 = vld1q_f64(e0 + k);
                float64x2_t ve1 = vld1q_f64(e1 + k);
                float64x2_t ve2 = vld1q_f64(e2 + k);
                float64x2_t ve3 = vld1q_f64(e3 + k);

                float64x2_t vd0 = vld1q_f64(d0 + k);
                float64x2_t vd1 = vld1q_f64(d1 + k);
                float64x2_t vd2 = vld1q_f64(d2 + k);
                float64x2_t vd3 = vld1q_f64(d3 + k);

                c00 = vfmaq_f64(c00, ve0, vd0);
                c01 = vfmaq_f64(c01, ve0, vd1);
                c02 = vfmaq_f64(c02, ve0, vd2);
                c03 = vfmaq_f64(c03, ve0, vd3);

                c10 = vfmaq_f64(c10, ve1, vd0);
                c11 = vfmaq_f64(c11, ve1, vd1);
                c12 = vfmaq_f64(c12, ve1, vd2);
                c13 = vfmaq_f64(c13, ve1, vd3);

                c20 = vfmaq_f64(c20, ve2, vd0);
                c21 = vfmaq_f64(c21, ve2, vd1);
                c22 = vfmaq_f64(c22, ve2, vd2);
                c23 = vfmaq_f64(c23, ve2, vd3);

                c30 = vfmaq_f64(c30, ve3, vd0);
                c31 = vfmaq_f64(c31, ve3, vd1);
                c32 = vfmaq_f64(c32, ve3, vd2);
                c33 = vfmaq_f64(c33, ve3, vd3);
            }

            f0[s + 0] = vpaddd_f64(c00); f0[s + 1] = vpaddd_f64(c01); f0[s + 2] = vpaddd_f64(c02); f0[s + 3] = vpaddd_f64(c03);
            f1[s + 0] = vpaddd_f64(c10); f1[s + 1] = vpaddd_f64(c11); f1[s + 2] = vpaddd_f64(c12); f1[s + 3] = vpaddd_f64(c13);
            f2[s + 0] = vpaddd_f64(c20); f2[s + 1] = vpaddd_f64(c21); f2[s + 2] = vpaddd_f64(c22); f2[s + 3] = vpaddd_f64(c23);
            f3[s + 0] = vpaddd_f64(c30); f3[s + 1] = vpaddd_f64(c31); f3[s + 2] = vpaddd_f64(c32); f3[s + 3] = vpaddd_f64(c33);
        }

        /* Tail columns (if T % 4 != 0) */
        for (; s < T; ++s) {
            const double *restrict ds = dD + s * N;
            float64x2_t c0 = vdupq_n_f64(0.0), c1 = vdupq_n_f64(0.0);
            float64x2_t c2 = vdupq_n_f64(0.0), c3 = vdupq_n_f64(0.0);
            for (size_t k = 0; k < N; k += 2) {
                float64x2_t vd = vld1q_f64(ds + k);
                c0 = vfmaq_f64(c0, vld1q_f64(e0 + k), vd);
                c1 = vfmaq_f64(c1, vld1q_f64(e1 + k), vd);
                c2 = vfmaq_f64(c2, vld1q_f64(e2 + k), vd);
                c3 = vfmaq_f64(c3, vld1q_f64(e3 + k), vd);
            }
            f0[s] = vpaddd_f64(c0);
            f1[s] = vpaddd_f64(c1);
            f2[s] = vpaddd_f64(c2);
            f3[s] = vpaddd_f64(c3);
        }
    }

    /* Tail rows (at most 3 rows): 1x4 NEON blocked */
    for (; t_idx < M; ++t_idx) {
        const double *restrict et = E_O + t_idx * N;
        double *restrict ft = F + (t_idx + 1) * T;
        size_t s = 0;
        for (; s + 4 <= T; s += 4) {
            const double *restrict d0 = dD + (s + 0) * N;
            const double *restrict d1 = dD + (s + 1) * N;
            const double *restrict d2 = dD + (s + 2) * N;
            const double *restrict d3 = dD + (s + 3) * N;
            float64x2_t c0 = vdupq_n_f64(0.0), c1 = vdupq_n_f64(0.0);
            float64x2_t c2 = vdupq_n_f64(0.0), c3 = vdupq_n_f64(0.0);
            for (size_t k = 0; k < N; k += 2) {
                float64x2_t ve = vld1q_f64(et + k);
                c0 = vfmaq_f64(c0, ve, vld1q_f64(d0 + k));
                c1 = vfmaq_f64(c1, ve, vld1q_f64(d1 + k));
                c2 = vfmaq_f64(c2, ve, vld1q_f64(d2 + k));
                c3 = vfmaq_f64(c3, ve, vld1q_f64(d3 + k));
            }
            ft[s + 0] = vpaddd_f64(c0);
            ft[s + 1] = vpaddd_f64(c1);
            ft[s + 2] = vpaddd_f64(c2);
            ft[s + 3] = vpaddd_f64(c3);
        }
        for (; s < T; ++s) {
            const double *restrict ds = dD + s * N;
            float64x2_t c0 = vdupq_n_f64(0.0);
            for (size_t k = 0; k < N; k += 2) {
                c0 = vfmaq_f64(c0, vld1q_f64(et + k), vld1q_f64(ds + k));
            }
            ft[s] = vpaddd_f64(c0);
        }
    }

    /* Recursive accumulation J[t, s] = J[t-1, s-1] + F[t, s] */
    memcpy(J, F, T * sizeof(double));
    for (size_t t = 1; t < T; ++t) {
        const double *restrict jprev = J + (t - 1) * T;
        const double *restrict ft = F + t * T;
        double *restrict jt = J + t * T;
        jt[0] = ft[0];
        for (size_t s = 1; s < T; ++s) {
            jt[s] = jprev[s - 1] + ft[s];
        }
    }
}

/* In-place partial-pivoting LU factorization of A[T, T] with row permutation piv[T] */
static int lu_factorize(double *restrict A, size_t *restrict piv, size_t T) {
    for (size_t i = 0; i < T; ++i) piv[i] = i;
    for (size_t k = 0; k < T; ++k) {
        size_t p = k;
        double maxv = fabs(A[k * T + k]);
        if (is_nan_bits(maxv)) return -1;
        for (size_t i = k + 1; i < T; ++i) {
            double v = fabs(A[i * T + k]);
            if (is_nan_bits(v)) return -1;
            if (v > maxv) {
                maxv = v;
                p = i;
            }
        }
        if (!(maxv > 1e-14)) return -1;
        if (p != k) {
            size_t tmp = piv[k];
            piv[k] = piv[p];
            piv[p] = tmp;
            double *rk = A + k * T;
            double *rp = A + p * T;
            for (size_t j = 0; j < T; ++j) {
                double t = rk[j];
                rk[j] = rp[j];
                rp[j] = t;
            }
        }
        double inv_piv = 1.0 / A[k * T + k];
        const double *restrict rk = A + k * T;
        for (size_t i = k + 1; i < T; ++i) {
            double *restrict ri = A + i * T;
            double lik = ri[k] * inv_piv;
            ri[k] = lik;
            for (size_t j = k + 1; j < T; ++j) {
                ri[j] -= lik * rk[j];
            }
        }
    }
    return 0;
}

/* Solve LU x = P b using explicit NEON vfmaq_f64 dot products (matching dist/ssj_arm64) */
static void lu_solve(
    double *restrict x,
    const double *restrict LU,
    const size_t *restrict piv,
    const double *restrict b,
    size_t T
) {
    for (size_t i = 0; i < T; ++i) {
        x[i] = b[piv[i]];
    }
    for (size_t i = 1; i < T; ++i) {
        const double *restrict ri = LU + i * T;
        float64x2_t acc = vdupq_n_f64(0.0);
        size_t j = 0;
        for (; j + 2 <= i; j += 2) {
            acc = vfmaq_f64(acc, vld1q_f64(ri + j), vld1q_f64(x + j));
        }
        double s = x[i] - vpaddd_f64(acc);
        if (j < i) s -= ri[j] * x[j];
        x[i] = s;
    }
    for (size_t ii = T; ii-- > 0;) {
        const double *restrict ri = LU + ii * T;
        float64x2_t acc = vdupq_n_f64(0.0);
        size_t j = ii + 1;
        for (; j + 2 <= T; j += 2) {
            acc = vfmaq_f64(acc, vld1q_f64(ri + j), vld1q_f64(x + j));
        }
        double s = x[ii] - vpaddd_f64(acc);
        if (j < T) s -= ri[j] * x[j];
        x[ii] = s / ri[ii];
    }
}

/* Dense matvec y = M @ x using 2x unrolled NEON vfmaq_f64 (matching dist/ssj_arm64) */
static void matvec(double *restrict y, const double *restrict M, const double *restrict x, size_t T) {
    for (size_t i = 0; i < T; ++i) {
        const double *restrict ri = M + i * T;
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        size_t j = 0;
        for (; j + 4 <= T; j += 4) {
            a0 = vfmaq_f64(a0, vld1q_f64(ri + j), vld1q_f64(x + j));
            a1 = vfmaq_f64(a1, vld1q_f64(ri + j + 2), vld1q_f64(x + j + 2));
        }
        for (; j + 2 <= T; j += 2) {
            a0 = vfmaq_f64(a0, vld1q_f64(ri + j), vld1q_f64(x + j));
        }
        double acc = vpaddd_f64(vaddq_f64(a0, a1));
        for (; j < T; ++j) {
            acc += ri[j] * x[j];
        }
        y[i] = acc;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open input");
        return 2;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(InputHeader)) {
        close(fd);
        return 2;
    }
    void *mapped = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        perror("mmap input");
        return 2;
    }

    const InputHeader *hdr = (const InputHeader *)mapped;
    if (hdr->magic != INPUT_MAGIC) {
        fprintf(stderr, "Bad input magic\n");
        munmap(mapped, (size_t)st.st_size);
        return 2;
    }

    if (hdr->n_a < 4 || hdr->n_a > 65536 || (hdr->n_a & 1ULL) != 0 ||
        hdr->n_e < 1 || hdr->n_e > 1024 ||
        hdr->T < 12 || hdr->T > 4096 || (hdr->T & 1ULL) != 0 ||
        hdr->max_egm_iter < 1 || hdr->max_dist_iter < 1 ||
        !is_finite_bits(hdr->beta) || hdr->beta <= 0.0 ||
        !is_finite_bits(hdr->tol_egm) || hdr->tol_egm <= 0.0 ||
        !is_finite_bits(hdr->tol_dist) || hdr->tol_dist <= 0.0 ||
        !is_finite_bits(hdr->h_fd) || hdr->h_fd <= 0.0) {
        fprintf(stderr, "Invalid input dimensions or scalar parameters\n");
        munmap(mapped, (size_t)st.st_size);
        return 2;
    }

    const size_t n_a = (size_t)hdr->n_a;
    const size_t n_e = (size_t)hdr->n_e;
    const size_t T = (size_t)hdr->T;
    const size_t N = n_e * n_a;
    if (N > 1048576U) {
        fprintf(stderr, "State space N=%zu exceeds safety limit\n", N);
        munmap(mapped, (size_t)st.st_size);
        return 2;
    }
    const uint64_t expected_doubles =
        (uint64_t)n_a + 2ULL * (uint64_t)n_e + 2ULL * (uint64_t)n_e * (uint64_t)n_e + 2ULL * (uint64_t)T;
    const uint64_t expected_bytes = 128ULL + expected_doubles * sizeof(double);
    if ((uint64_t)st.st_size < expected_bytes) {
        fprintf(stderr, "Truncated input file: got %lld bytes, expected >= %llu\n",
                (long long)st.st_size, (unsigned long long)expected_bytes);
        munmap(mapped, (size_t)st.st_size);
        return 2;
    }

    const double *p = (const double *)((const uint8_t *)mapped + 128);
    const double *a_grid = p; p += n_a;
    const double *e_grid = p; p += n_e;
    const double *pi_ss  = p; p += n_e;
    const double *Pi     = p; p += n_e * n_e;
    const double *PiT    = p; p += n_e * n_e;
    const double *dr_mon = p; p += T;
    const double *neg_dT = p;

    /* Workspace allocation (64-byte aligned, NULL-checked) */
    double *Va_ss     = alloc64(N * sizeof(double));
    double *Va_tmp    = alloc64(N * sizeof(double));
    double *a_ss      = alloc64(N * sizeof(double));
    double *c_ss      = alloc64(N * sizeof(double));
    double *a_tmp     = alloc64(N * sizeof(double));
    double *c_tmp     = alloc64(N * sizeof(double));
    double *scratch   = alloc64(N * sizeof(double));
    double *D_ss      = alloc64(N * sizeof(double));
    double *D_tmp     = alloc64(N * sizeof(double));
    uint64_t *idx_ss  = alloc64(N * sizeof(uint64_t));
    double *w_ss      = alloc64(N * sizeof(double));
    uint64_t *idx_tmp = alloc64(N * sizeof(uint64_t));
    double *w_tmp     = alloc64(N * sizeof(double));

    double *E_C       = alloc64((T - 1) * N * sizeof(double));
    double *E_A       = alloc64((T - 1) * N * sizeof(double));
    double *dD_r      = alloc64(T * N * sizeof(double));
    double *dD_Y      = alloc64(T * N * sizeof(double));
    double *dC_r      = alloc64(T * sizeof(double));
    double *dA_r      = alloc64(T * sizeof(double));
    double *dC_Y      = alloc64(T * sizeof(double));
    double *dA_Y      = alloc64(T * sizeof(double));

    double *F_tmp     = alloc64(T * T * sizeof(double));
    double *F_CY      = alloc64(T * T * sizeof(double));
    double *J_Cr      = alloc64(T * T * sizeof(double));
    double *J_Ar      = alloc64(T * T * sizeof(double));
    double *J_CY      = alloc64(T * T * sizeof(double));
    double *J_AY      = alloc64(T * T * sizeof(double));

    double *H_U       = alloc64(T * T * sizeof(double));
    size_t *piv       = alloc64(T * sizeof(size_t));
    double *rhs_mon   = alloc64(T * sizeof(double));
    double *rhs_fisc  = alloc64(T * sizeof(double));
    double *dY_mon    = alloc64(T * sizeof(double));
    double *dA_mon    = alloc64(T * sizeof(double));
    double *dY_fisc   = alloc64(T * sizeof(double));
    double *dA_fisc   = alloc64(T * sizeof(double));
    double *vec_tmp   = alloc64(T * sizeof(double));

    uint64_t cntfrq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    /* ---------- STAGE 1: Steady-state EGM + Young lottery stationary dist ---------- */
    for (size_t j = 0; j < n_e; ++j) {
        for (size_t i = 0; i < n_a; ++i) {
            double c0 = 0.05 * a_grid[i] + hdr->Z_ss * e_grid[j];
            if (c0 < 1e-4) c0 = 1e-4;
            Va_ss[j * n_a + i] = (1.0 + hdr->r_ss) / c0;
        }
    }

    uint64_t egm_iters = 0;
    int egm_converged = 0;
    for (uint64_t it = 1; it <= hdr->max_egm_iter; ++it) {
        egm_step(Va_tmp, a_ss, c_ss, scratch, Va_ss, a_grid, e_grid, Pi, n_e, n_a, hdr->beta, hdr->r_ss, hdr->Z_ss);
        double max_diff = diff_and_copy_neon(Va_ss, Va_tmp, N);
        if (is_nan_bits(max_diff)) {
            fprintf(stderr, "EGM produced NaN at iter %llu\n", (unsigned long long)it);
            return 7;
        }
        egm_iters = it;
        if (max_diff < hdr->tol_egm) {
            egm_converged = 1;
            break;
        }
    }
    if (!egm_converged) {
        fprintf(stderr, "EGM failed to converge within %llu iterations\n", (unsigned long long)hdr->max_egm_iter);
        return 7;
    }

    get_lottery(idx_ss, w_ss, a_ss, a_grid, n_e, n_a);
    memset(D_ss, 0, N * sizeof(double));
    for (size_t j = 0; j < n_e; ++j) {
        D_ss[j * n_a + 0] = pi_ss[j];
    }

    uint64_t dist_iters = 0;
    int dist_converged = 0;
    for (uint64_t dit = 1; dit <= hdr->max_dist_iter; ++dit) {
        forward_step(D_tmp, scratch, D_ss, idx_ss, w_ss, PiT, n_e, n_a);
        double max_diff = diff_and_copy_neon(D_ss, D_tmp, N);
        if (is_nan_bits(max_diff)) {
            fprintf(stderr, "Stationary distribution produced NaN at iter %llu\n", (unsigned long long)dit);
            return 8;
        }
        dist_iters = dit;
        if (max_diff < hdr->tol_dist) {
            dist_converged = 1;
            break;
        }
    }
    if (!dist_converged) {
        fprintf(stderr, "Stationary distribution failed to converge within %llu iterations\n",
                (unsigned long long)hdr->max_dist_iter);
        return 8;
    }

    float64x2_t vA0 = vdupq_n_f64(0.0), vC0 = vdupq_n_f64(0.0);
    float64x2_t vA1 = vdupq_n_f64(0.0), vC1 = vdupq_n_f64(0.0);
    size_t k_agg = 0;
    for (; k_agg + 4 <= N; k_agg += 4) {
        float64x2_t d0 = vld1q_f64(D_ss + k_agg);
        float64x2_t d1 = vld1q_f64(D_ss + k_agg + 2);
        vA0 = vfmaq_f64(vA0, d0, vld1q_f64(a_ss + k_agg));
        vC0 = vfmaq_f64(vC0, d0, vld1q_f64(c_ss + k_agg));
        vA1 = vfmaq_f64(vA1, d1, vld1q_f64(a_ss + k_agg + 2));
        vC1 = vfmaq_f64(vC1, d1, vld1q_f64(c_ss + k_agg + 2));
    }
    for (; k_agg + 2 <= N; k_agg += 2) {
        float64x2_t d0 = vld1q_f64(D_ss + k_agg);
        vA0 = vfmaq_f64(vA0, d0, vld1q_f64(a_ss + k_agg));
        vC0 = vfmaq_f64(vC0, d0, vld1q_f64(c_ss + k_agg));
    }
    double A_ss = vpaddd_f64(vaddq_f64(vA0, vA1));
    double C_ss = vpaddd_f64(vaddq_f64(vC0, vC1));
    for (; k_agg < N; ++k_agg) {
        A_ss += D_ss[k_agg] * a_ss[k_agg];
        C_ss += D_ss[k_agg] * c_ss[k_agg];
    }

    uint64_t t1 = read_cntvct();

    /* ---------- STAGE 2: ABRS (2021) Fake-News Algorithm (4x4 NEON GEMM) ---------- */
    memcpy(E_C, c_ss, N * sizeof(double));
    memcpy(E_A, a_ss, N * sizeof(double));
    for (size_t t = 1; t < T - 1; ++t) {
        expect_step(E_C + t * N, scratch, E_C + (t - 1) * N, idx_ss, w_ss, Pi, n_e, n_a);
        expect_step(E_A + t * N, scratch, E_A + (t - 1) * N, idx_ss, w_ss, Pi, n_e, n_a);
    }

    const double h = hdr->h_fd;
    const double inv_h = 1.0 / h;

    for (int shock_idx = 0; shock_idx < 2; ++shock_idx) {
        double *dC_dir = (shock_idx == 0) ? dC_r : dC_Y;
        double *dA_dir = (shock_idx == 0) ? dA_r : dA_Y;
        double *dD_buf = (shock_idx == 0) ? dD_r : dD_Y;

        memcpy(Va_tmp, Va_ss, N * sizeof(double));
        for (size_t s = 0; s < T; ++s) {
            double r_s = hdr->r_ss + ((s == 0 && shock_idx == 0) ? h : 0.0);
            double Z_s = hdr->Z_ss + ((s == 0 && shock_idx == 1) ? h : 0.0);
            egm_step(D_tmp, a_tmp, c_tmp, scratch, Va_tmp, a_grid, e_grid, Pi, n_e, n_a, hdr->beta, r_s, Z_s);
            memcpy(Va_tmp, D_tmp, N * sizeof(double));

            float64x2_t vc0 = vdupq_n_f64(0.0), va0 = vdupq_n_f64(0.0);
            float64x2_t vc1 = vdupq_n_f64(0.0), va1 = vdupq_n_f64(0.0);
            size_t k_dir = 0;
            for (; k_dir + 4 <= N; k_dir += 4) {
                float64x2_t d0 = vld1q_f64(D_ss + k_dir);
                float64x2_t d1 = vld1q_f64(D_ss + k_dir + 2);
                vc0 = vfmaq_f64(vc0, d0, vsubq_f64(vld1q_f64(c_tmp + k_dir), vld1q_f64(c_ss + k_dir)));
                va0 = vfmaq_f64(va0, d0, vsubq_f64(vld1q_f64(a_tmp + k_dir), vld1q_f64(a_ss + k_dir)));
                vc1 = vfmaq_f64(vc1, d1, vsubq_f64(vld1q_f64(c_tmp + k_dir + 2), vld1q_f64(c_ss + k_dir + 2)));
                va1 = vfmaq_f64(va1, d1, vsubq_f64(vld1q_f64(a_tmp + k_dir + 2), vld1q_f64(a_ss + k_dir + 2)));
            }
            for (; k_dir + 2 <= N; k_dir += 2) {
                float64x2_t d0 = vld1q_f64(D_ss + k_dir);
                vc0 = vfmaq_f64(vc0, d0, vsubq_f64(vld1q_f64(c_tmp + k_dir), vld1q_f64(c_ss + k_dir)));
                va0 = vfmaq_f64(va0, d0, vsubq_f64(vld1q_f64(a_tmp + k_dir), vld1q_f64(a_ss + k_dir)));
            }
            double dc = vpaddd_f64(vaddq_f64(vc0, vc1));
            double da = vpaddd_f64(vaddq_f64(va0, va1));
            for (; k_dir < N; ++k_dir) {
                dc += D_ss[k_dir] * (c_tmp[k_dir] - c_ss[k_dir]);
                da += D_ss[k_dir] * (a_tmp[k_dir] - a_ss[k_dir]);
            }
            dC_dir[s] = dc / h;
            dA_dir[s] = da / h;

            get_lottery(idx_tmp, w_tmp, a_tmp, a_grid, n_e, n_a);
            forward_step(D_tmp, scratch, D_ss, idx_tmp, w_tmp, PiT, n_e, n_a);
            double *dst = dD_buf + s * N;
            for (size_t k = 0; k < N; ++k) {
                dst[k] = (D_tmp[k] - D_ss[k]) * inv_h;
            }
        }
    }

    build_fake_news_and_J_neon4x4(F_tmp, J_Cr, dC_r, E_C, dD_r, T, N);
    build_fake_news_and_J_neon4x4(F_tmp, J_Ar, dA_r, E_A, dD_r, T, N);
    build_fake_news_and_J_neon4x4(F_CY,  J_CY, dC_Y, E_C, dD_Y, T, N);
    build_fake_news_and_J_neon4x4(F_tmp, J_AY, dA_Y, E_A, dD_Y, T, N);

    uint64_t t2 = read_cntvct();

    /* ---------- STAGE 3: General Equilibrium Linearized 1-Asset HANK LU Solve ---------- */
    for (size_t i = 0; i < T; ++i) {
        for (size_t j = 0; j < T; ++j) {
            H_U[i * T + j] = (i == j ? 1.0 : 0.0) - J_CY[i * T + j];
        }
    }
    if (lu_factorize(H_U, piv, T) != 0) {
        fprintf(stderr, "Singular H_U matrix\n");
        return 3;
    }

    /* Monetary RHS: (J_Cr - B_ss * J_CY) @ dr_mon */
    matvec(rhs_mon, J_Cr, dr_mon, T);
    matvec(vec_tmp, J_CY, dr_mon, T);
    for (size_t i = 0; i < T; ++i) rhs_mon[i] -= hdr->B_ss * vec_tmp[i];
    lu_solve(dY_mon, H_U, piv, rhs_mon, T);

    /* Asset response to monetary shock: J_Ar @ dr_mon + J_AY @ (dY_mon - B_ss * dr_mon) */
    matvec(dA_mon, J_Ar, dr_mon, T);
    for (size_t i = 0; i < T; ++i) vec_tmp[i] = dY_mon[i] - hdr->B_ss * dr_mon[i];
    matvec(rhs_fisc, J_AY, vec_tmp, T);
    for (size_t i = 0; i < T; ++i) dA_mon[i] += rhs_fisc[i];

    /* Fiscal RHS: J_CY @ neg_dT */
    matvec(rhs_fisc, J_CY, neg_dT, T);
    lu_solve(dY_fisc, H_U, piv, rhs_fisc, T);

    /* Asset response to fiscal shock: J_AY @ (dY_fisc + neg_dT) */
    for (size_t i = 0; i < T; ++i) vec_tmp[i] = dY_fisc[i] + neg_dT[i];
    matvec(dA_fisc, J_AY, vec_tmp, T);

    uint64_t t3 = read_cntvct();

    /* Write binary output */
    OutputHeader out_hdr;
    out_hdr.magic = OUTPUT_MAGIC;
    out_hdr.n_a = n_a;
    out_hdr.n_e = n_e;
    out_hdr.T = T;
    out_hdr.egm_iters = egm_iters;
    out_hdr.dist_iters = dist_iters;
    out_hdr.ticks_total = t3 - t0;
    out_hdr.cntfrq_hz = cntfrq;
    out_hdr.ticks_ss = t1 - t0;
    out_hdr.ticks_fn = t2 - t1;
    out_hdr.ticks_ge = t3 - t2;
    out_hdr.A_ss = A_ss;
    out_hdr.C_ss = C_ss;
    out_hdr.mpc_impact = J_CY[0];
    out_hdr.dY_mon_0 = dY_mon[0];
    out_hdr.dY_fisc_0 = dY_fisc[0];

    FILE *fp = fopen(argv[2], "wb");
    if (!fp) {
        perror("fopen output");
        return 4;
    }
    fwrite(&out_hdr, sizeof(out_hdr), 1, fp);
    fwrite(a_ss, sizeof(double), N, fp);
    fwrite(c_ss, sizeof(double), N, fp);
    fwrite(D_ss, sizeof(double), N, fp);
    fwrite(F_CY, sizeof(double), T * T, fp);
    fwrite(J_Cr, sizeof(double), T * T, fp);
    fwrite(J_Ar, sizeof(double), T * T, fp);
    fwrite(J_CY, sizeof(double), T * T, fp);
    fwrite(J_AY, sizeof(double), T * T, fp);
    fwrite(dY_mon, sizeof(double), T, fp);
    fwrite(dA_mon, sizeof(double), T, fp);
    fwrite(dY_fisc, sizeof(double), T, fp);
    fwrite(dA_fisc, sizeof(double), T, fp);
    if (ferror(fp) || fclose(fp) != 0) {
        fprintf(stderr, "Error writing output file\n");
        return 5;
    }

    double ms_tot = (double)(t3 - t0) * 1000.0 / (double)cntfrq;
    double ms_ss  = (double)(t1 - t0) * 1000.0 / (double)cntfrq;
    double ms_fn  = (double)(t2 - t1) * 1000.0 / (double)cntfrq;
    double ms_ge  = (double)(t3 - t2) * 1000.0 / (double)cntfrq;

    printf("A_ss       = %.17g\n", A_ss);
    printf("C_ss       = %.17g\n", C_ss);
    printf("MPC_0      = %.17g\n", J_CY[0]);
    printf("J_Cr_0_0   = %.17g\n", J_Cr[0]);
    printf("J_CY_10_10 = %.17g\n", J_CY[10 * T + 10]);
    printf("dY_mon_0   = %.17g\n", dY_mon[0]);
    printf("dY_fisc_0  = %.17g\n", dY_fisc[0]);
    printf("ticks      = %llu (freq=%llu Hz, total=%.3f ms, ss=%.3f ms, fn=%.3f ms, ge=%.3f ms)\n",
           (unsigned long long)(t3 - t0),
           (unsigned long long)cntfrq,
           ms_tot, ms_ss, ms_fn, ms_ge);

    munmap(mapped, (size_t)st.st_size);
    return 0;
}
