#include "lbm_d3q19.hpp"
#include <chrono>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

using namespace hfoam::lbm;

// FluidX3D-grade D3Q19 LBM CUDA Solver:
//   - Single-Buffer AA-Pattern (default, 50% VRAM) OR Pull-Scheme (-DHFOAM_LBM_PULL)
//   - FP16S mode (-DHFOAM_LBM_FP16S): shifted (f_q - w_q) in __half (38 B/cell!),
//     collision in FP32 registers -> 4x smaller VRAM than two-buffer FP32!
//   - Compile-time constexpr D3Q19 lattice vectors (zero constant-mem loads, zero-multiplies folded)
//   - Templated hot-path kernels with zero register spilling
//   - Fan P-Q momentum body-force zone (Guo forcing)
//   - Optional passive scalar temperature advection-diffusion for forced-air cooling
//   - Momentum-exchange obstacle drag/lift (Cd, Cl) integration

#if defined(HFOAM_LBM_FP16S)
using store_t = __half;
#else
using store_t = real;
#endif
static constexpr uint8_t FAST_INTERIOR_BIT = 0x80;


__device__ static constexpr int kCX[Q]  = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
__device__ static constexpr int kCY[Q]  = {0, 0, 0, 1,-1, 0, 0, 1, 1,-1,-1, 0, 0, 0, 0, 1,-1, 1,-1};
__device__ static constexpr int kCZ[Q]  = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1, 1,-1,-1, 1, 1,-1,-1};
__device__ static constexpr int kOPP[Q] = {0, 2, 1, 4, 3, 6, 5,10, 9, 8, 7,14,13,12,11,18,17,16,15};
__device__ static constexpr real kW[Q]  = {
    real(1.0/3.0),
    real(1.0/18.0), real(1.0/18.0), real(1.0/18.0), real(1.0/18.0), real(1.0/18.0), real(1.0/18.0),
    real(1.0/36.0), real(1.0/36.0), real(1.0/36.0), real(1.0/36.0), real(1.0/36.0), real(1.0/36.0),
    real(1.0/36.0), real(1.0/36.0), real(1.0/36.0), real(1.0/36.0), real(1.0/36.0), real(1.0/36.0)
};

__device__ __forceinline__ real load_f(const store_t* ptr, int q) {
#if defined(HFOAM_LBM_FP16S)
    return __half2float(__ldg(ptr)) + kW[q];
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ void save_f(store_t* ptr, real val, int q) {
#if defined(HFOAM_LBM_FP16S)
    *ptr = __float2half_rn(val - kW[q]);
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void collide_d3q19(
    real loc[Q], uint8_t fl, real tau0, real u_in, real cs2_factor, real fx,
    real& r, real& vx, real& vy, real& vz
) {
    // Explicit algebraically simplified D3Q19 moment sums (no 0-multiplies)
    r = loc[0] + loc[1] + loc[2] + loc[3] + loc[4] + loc[5] + loc[6]
      + loc[7] + loc[8] + loc[9] + loc[10] + loc[11] + loc[12] + loc[13] + loc[14]
      + loc[15] + loc[16] + loc[17] + loc[18];

    vx = (loc[1] - loc[2]) + (loc[7] - loc[8]) + (loc[9] - loc[10]) + (loc[11] - loc[12]) + (loc[13] - loc[14]);
    vy = (loc[3] - loc[4]) + (loc[7] + loc[8]) - (loc[9] + loc[10]) + (loc[15] - loc[16]) + (loc[17] - loc[18]);
    vz = (loc[5] - loc[6]) + (loc[11] + loc[12]) - (loc[13] + loc[14]) + (loc[15] + loc[16]) - (loc[17] + loc[18]);

    const real inv_r = (r > real(1e-6)) ? (real(1) / r) : real(1);
    vx = vx * inv_r + real(0.5) * fx;
    vy *= inv_r;
    vz *= inv_r;

    if (fl == INLET) { r = real(1); vx = u_in; vy = 0; vz = 0; }
    else if (fl == OUTLET) { r = real(1); }

    const real u2 = vx * vx + vy * vy + vz * vz;
    const real one_m_15u2 = real(1) - real(1.5) * u2;
    real tau = tau0;

    if (cs2_factor > real(0)) {
        real qxx = 0, qyy = 0, qzz = 0, qxy = 0, qxz = 0, qyz = 0;
        #pragma unroll
        for (int q = 1; q < Q; ++q) {
            const real cu = real(kCX[q]) * vx + real(kCY[q]) * vy + real(kCZ[q]) * vz;
            const real feq = kW[q] * r * (one_m_15u2 + real(3) * cu + real(4.5) * cu * cu);
            const real fneq = loc[q] - feq;
            if (kCX[q] != 0) qxx += fneq;
            if (kCY[q] != 0) qyy += fneq;
            if (kCZ[q] != 0) qzz += fneq;
            if (kCX[q] * kCY[q] != 0) qxy += real(kCX[q] * kCY[q]) * fneq;
            if (kCX[q] * kCZ[q] != 0) qxz += real(kCX[q] * kCZ[q]) * fneq;
            if (kCY[q] * kCZ[q] != 0) qyz += real(kCY[q] * kCZ[q]) * fneq;
        }
        const real qmag = sqrt(qxx*qxx + qyy*qyy + qzz*qzz + real(2)*(qxy*qxy + qxz*qxz + qyz*qyz));
        tau = real(0.5) * (tau0 + sqrt(tau0 * tau0 + cs2_factor * qmag * inv_r));
    }

    const real inv_tau = real(1) / tau;
    const real one_m_inv_tau = real(1) - inv_tau;
    const real force_pref = (real(1) - real(0.5) * inv_tau) * real(3) * fx * r;

    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        const real cu = real(kCX[q]) * vx + real(kCY[q]) * vy + real(kCZ[q]) * vz;
        const real feq = kW[q] * r * (one_m_15u2 + real(3) * cu + real(4.5) * cu * cu);
        const real src = (fx != real(0) && kCX[q] != 0) ? (force_pref * kW[q] * real(kCX[q])) : real(0);
        loc[q] = (fl == INLET) ? feq : (one_m_inv_tau * loc[q] + inv_tau * feq + src);
    }
}

#if !defined(HFOAM_LBM_PULL)
// =========================================================================
// SINGLE-BUFFER AA-PATTERN KERNELS (38 B/cell in FP16S, zero register spill)
// =========================================================================

__global__ __launch_bounds__(256)
void lbm_aa_even_kernel(
    store_t* __restrict__ f,
    const uint8_t* __restrict__ flags,
    int nx, int ny, int nz, size_t n,
    real tau0, real u_in, real cs2_factor,
    int fan_en, int fx0, int fx1, int fy0, int fy1, int fz0, int fz1, real fan_fx
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint8_t fl = __ldg(flags + idx) & 0x7F;
    if (fl == SOLID || fl == OBSTACLE) return;

    real fx = 0;
    if (fan_en) {
        const int i = static_cast<int>(idx % nx);
        const size_t rem = idx / nx;
        const int j = static_cast<int>(rem % ny);
        const int k = static_cast<int>(rem / ny);
        if (i >= fx0 && i <= fx1 && j >= fy0 && j <= fy1 && k >= fz0 && k <= fz1) fx = fan_fx;
    }

    real loc[Q];
    #pragma unroll
    for (int q = 0; q < Q; ++q) loc[q] = load_f(f + static_cast<size_t>(q) * n + idx, q);

    real r, vx, vy, vz;
    collide_d3q19(loc, fl, tau0, u_in, cs2_factor, fx, r, vx, vy, vz);

    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        constexpr int oq_arr[Q] = {0, 2, 1, 4, 3, 6, 5,10, 9, 8, 7,14,13,12,11,18,17,16,15};
        const int oq = oq_arr[q];
        save_f(f + static_cast<size_t>(oq) * n + idx, loc[q], oq);
    }
}

template <bool WRITE_MACRO, bool ACCUM_FORCE>
__global__ __launch_bounds__(256)
void lbm_aa_odd_kernel(
    store_t* __restrict__ f,
    const uint8_t* __restrict__ flags,
    real* __restrict__ out_rho,
    real* __restrict__ out_ux,
    real* __restrict__ out_uy,
    real* __restrict__ out_uz,
    double* __restrict__ force_xyz,
    int nx, int ny, int nz, size_t n,
    real tau0, real u_in, real cs2_factor,
    int fan_en, int fx0, int fx1, int fy0, int fy1, int fz0, int fz1, real fan_fx
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint8_t raw_fl = __ldg(flags + idx);
    const uint8_t fl = raw_fl & 0x7F;
    if (fl == SOLID || fl == OBSTACLE) {
        if constexpr (WRITE_MACRO) { out_rho[idx] = real(1); out_ux[idx] = 0; out_uy[idx] = 0; out_uz[idx] = 0; }
        return;
    }

    const ptrdiff_t sz = static_cast<ptrdiff_t>(nx) * ny;
    real fx = real(0);
    if (fan_en) {
        const int i = static_cast<int>(idx % nx);
        const size_t rem = idx / nx;
        const int j = static_cast<int>(rem % ny);
        const int k = static_cast<int>(rem / ny);
        if (i >= fx0 && i <= fx1 && j >= fy0 && j <= fy1 && k >= fz0 && k <= fz1) fx = fan_fx;
    }

    real loc[Q];
    loc[0] = load_f(f + idx, 0);
    const bool fast_int = (raw_fl & FAST_INTERIOR_BIT) != 0;

    if (fast_int) {
        // Branchless, zero-flag-read interior pull (maximum memory-level parallelism!)
        #pragma unroll
        for (int q = 1; q < Q; ++q) {
            const int oq = kOPP[q];
            const ptrdiff_t off = static_cast<ptrdiff_t>(kCX[q]) + static_cast<ptrdiff_t>(kCY[q]) * nx + static_cast<ptrdiff_t>(kCZ[q]) * sz;
            loc[q] = load_f(f + static_cast<size_t>(oq) * n + static_cast<size_t>(static_cast<ptrdiff_t>(idx) - off), oq);
        }
    } else {
        const int i = static_cast<int>(idx % nx);
        const size_t rem = idx / nx;
        const int j = static_cast<int>(rem % ny);
        const int k = static_cast<int>(rem / ny);
        #pragma unroll
        for (int q = 1; q < Q; ++q) {
            const int oq = kOPP[q];
            const int si = i - kCX[q], sj = j - kCY[q], sk = k - kCZ[q];
            if (si >= 0 && si < nx && sj >= 0 && sj < ny && sk >= 0 && sk < nz) {
                const size_t sidx = (static_cast<size_t>(sk) * ny + sj) * nx + si;
                const uint8_t sfl = __ldg(flags + sidx) & 0x7F;
                if (sfl == SOLID || sfl == OBSTACLE) {
                    loc[q] = load_f(f + static_cast<size_t>(q) * n + idx, q);
                } else {
                    loc[q] = load_f(f + static_cast<size_t>(oq) * n + sidx, oq);
                }
            } else {
                loc[q] = load_f(f + static_cast<size_t>(q) * n + idx, q);
            }
        }
    }

    real r, vx, vy, vz;
    collide_d3q19(loc, fl, tau0, u_in, cs2_factor, fx, r, vx, vy, vz);

    save_f(f + idx, loc[0], 0);
    double dfx = 0.0, dfy = 0.0, dfz = 0.0;
    if (fast_int) {
        #pragma unroll
        for (int q = 1; q < Q; ++q) {
            const ptrdiff_t off = static_cast<ptrdiff_t>(kCX[q]) + static_cast<ptrdiff_t>(kCY[q]) * nx + static_cast<ptrdiff_t>(kCZ[q]) * sz;
            save_f(f + static_cast<size_t>(q) * n + static_cast<size_t>(static_cast<ptrdiff_t>(idx) + off), loc[q], q);
        }
    } else {
        const int i = static_cast<int>(idx % nx);
        const size_t rem = idx / nx;
        const int j = static_cast<int>(rem % ny);
        const int k = static_cast<int>(rem / ny);
        #pragma unroll
        for (int q = 1; q < Q; ++q) {
            const int di = i + kCX[q], dj = j + kCY[q], dk = k + kCZ[q];
            if (di >= 0 && di < nx && dj >= 0 && dj < ny && dk >= 0 && dk < nz) {
                const size_t didx = (static_cast<size_t>(dk) * ny + dj) * nx + di;
                const uint8_t dfl = __ldg(flags + didx) & 0x7F;
                if (dfl == SOLID || dfl == OBSTACLE) {
                    const int oq = kOPP[q];
                    save_f(f + static_cast<size_t>(oq) * n + idx, loc[q], oq);
                    if constexpr (ACCUM_FORCE) {
                        if (dfl == OBSTACLE) {
                            const double p = 2.0 * static_cast<double>(loc[q]);
                            dfx += p * kCX[q];
                            dfy += p * kCY[q];
                            dfz += p * kCZ[q];
                        }
                    }
                } else {
                    save_f(f + static_cast<size_t>(q) * n + didx, loc[q], q);
                }
            } else {
                const int oq = kOPP[q];
                save_f(f + static_cast<size_t>(oq) * n + idx, loc[q], oq);
            }
        }
    }

    if constexpr (ACCUM_FORCE) {
        if (dfx != 0.0 || dfy != 0.0 || dfz != 0.0) {
            atomicAdd(force_xyz + 0, dfx);
            atomicAdd(force_xyz + 1, dfy);
            atomicAdd(force_xyz + 2, dfz);
        }
    }
    if constexpr (WRITE_MACRO) { out_rho[idx] = r; out_ux[idx] = vx; out_uy[idx] = vy; out_uz[idx] = vz; }
}

#else
// =========================================================================
// TWO-BUFFER PULL-SCHEME KERNEL (100% coalesced writes every step)
// =========================================================================
template <bool WRITE_MACRO, bool ACCUM_FORCE>
__global__ __launch_bounds__(256)
void lbm_pull_kernel(
    const store_t* __restrict__ f_in,
    store_t* __restrict__ f_out,
    const uint8_t* __restrict__ flags,
    real* __restrict__ out_rho,
    real* __restrict__ out_ux,
    real* __restrict__ out_uy,
    real* __restrict__ out_uz,
    double* __restrict__ force_xyz,
    int nx, int ny, int nz, size_t n,
    real tau0, real u_in, real cs2_factor,
    int fan_en, int fx0, int fx1, int fy0, int fy1, int fz0, int fz1, real fan_fx
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint8_t raw_fl = __ldg(flags + idx);
    const uint8_t fl = raw_fl & 0x7F;
    if (fl == SOLID || fl == OBSTACLE) {
        if constexpr (WRITE_MACRO) { out_rho[idx] = real(1); out_ux[idx] = 0; out_uy[idx] = 0; out_uz[idx] = 0; }
        return;
    }

    const ptrdiff_t sz = static_cast<ptrdiff_t>(nx) * ny;
    real fx = real(0);
    if (fan_en) {
        const int i = static_cast<int>(idx % nx);
        const size_t rem = idx / nx;
        const int j = static_cast<int>(rem % ny);
        const int k = static_cast<int>(rem / ny);
        if (i >= fx0 && i <= fx1 && j >= fy0 && j <= fy1 && k >= fz0 && k <= fz1) fx = fan_fx;
    }

    real loc[Q];
    loc[0] = load_f(f_in + idx, 0);
    double dfx = 0.0, dfy = 0.0, dfz = 0.0;

    if (raw_fl & FAST_INTERIOR_BIT) {
        #pragma unroll
        for (int q = 1; q < Q; ++q) {
            const ptrdiff_t off = static_cast<ptrdiff_t>(kCX[q]) + static_cast<ptrdiff_t>(kCY[q]) * nx + static_cast<ptrdiff_t>(kCZ[q]) * sz;
            loc[q] = load_f(f_in + static_cast<size_t>(q) * n + static_cast<size_t>(static_cast<ptrdiff_t>(idx) - off), q);
        }
    } else {
        const int i = static_cast<int>(idx % nx);
        const size_t rem = idx / nx;
        const int j = static_cast<int>(rem % ny);
        const int k = static_cast<int>(rem / ny);
        #pragma unroll
        for (int q = 1; q < Q; ++q) {
            const int si = i - kCX[q], sj = j - kCY[q], sk = k - kCZ[q];
            if (si >= 0 && si < nx && sj >= 0 && sj < ny && sk >= 0 && sk < nz) {
                const size_t sidx = (static_cast<size_t>(sk) * ny + sj) * nx + si;
                const uint8_t sfl = __ldg(flags + sidx) & 0x7F;
                if (sfl == SOLID || sfl == OBSTACLE) {
                    const int oq = kOPP[q];
                    loc[q] = load_f(f_in + static_cast<size_t>(oq) * n + idx, oq);
                    if constexpr (ACCUM_FORCE) {
                        if (sfl == OBSTACLE) {
                            const double p = 2.0 * static_cast<double>(loc[q]);
                            dfx -= p * kCX[q];
                            dfy -= p * kCY[q];
                            dfz -= p * kCZ[q];
                        }
                    }
                } else {
                    loc[q] = load_f(f_in + static_cast<size_t>(q) * n + sidx, q);
                }
            } else {
                const int oq = kOPP[q];
                loc[q] = load_f(f_in + static_cast<size_t>(oq) * n + idx, oq);
            }
        }
    }

    real r, vx, vy, vz;
    collide_d3q19(loc, fl, tau0, u_in, cs2_factor, fx, r, vx, vy, vz);

    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        save_f(f_out + static_cast<size_t>(q) * n + idx, loc[q], q);
    }

    if constexpr (ACCUM_FORCE) {
        if (dfx != 0.0 || dfy != 0.0 || dfz != 0.0) {
            atomicAdd(force_xyz + 0, dfx);
            atomicAdd(force_xyz + 1, dfy);
            atomicAdd(force_xyz + 2, dfz);
        }
    }
    if constexpr (WRITE_MACRO) { out_rho[idx] = r; out_ux[idx] = vx; out_uy[idx] = vy; out_uz[idx] = vz; }
}
#endif

// Optional coupled passive scalar temperature advection-diffusion step
__global__ __launch_bounds__(256)
void thermal_scalar_step_kernel(
    const float* __restrict__ T_in,
    float* __restrict__ T_out,
    const real* __restrict__ ux,
    const real* __restrict__ uy,
    const real* __restrict__ uz,
    const uint8_t* __restrict__ flags,
    int nx, int ny, int nz, size_t n,
    float alpha, float t_in, float t_solid
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint8_t fl = __ldg(flags + idx) & 0x7F;
    if (fl == OBSTACLE) { T_out[idx] = t_solid; return; }
    if (fl == INLET) { T_out[idx] = t_in; return; }
    if (fl == SOLID) { T_out[idx] = __ldg(T_in + idx); return; }

    const int i = static_cast<int>(idx % nx);
    const size_t rem = idx / nx;
    const int j = static_cast<int>(rem % ny);
    const int k = static_cast<int>(rem / ny);
    const size_t sz = static_cast<size_t>(nx) * ny;

    float tc = __ldg(T_in + idx);
    float txm = (i > 0) ? __ldg(T_in + idx - 1) : t_in;
    float txp = (i + 1 < nx) ? __ldg(T_in + idx + 1) : tc;
    float tym = (j > 0) ? __ldg(T_in + idx - nx) : tc;
    float typ = (j + 1 < ny) ? __ldg(T_in + idx + nx) : tc;
    float tzm = (k > 0) ? __ldg(T_in + idx - sz) : tc;
    float tzp = (k + 1 < nz) ? __ldg(T_in + idx + sz) : tc;

    float vx = static_cast<float>(__ldg(ux + idx));
    float vy = static_cast<float>(__ldg(uy + idx));
    float vz = static_cast<float>(__ldg(uz + idx));

    float adv = (vx > 0 ? vx * (tc - txm) : vx * (txp - tc))
              + (vy > 0 ? vy * (tc - tym) : vy * (typ - tc))
              + (vz > 0 ? vz * (tc - tzm) : vz * (tzp - tc));
    float lap = (txm + txp + tym + typ + tzm + tzp - 6.0f * tc);
    T_out[idx] = tc - adv + alpha * lap;
}

int main(int argc, char** argv) {
    try {
        LbmConfig c = parse_args(argc, argv);
        const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
        std::vector<uint8_t> flags;
        double ref_area = 1.0;
        build_scene_flags(c, flags, ref_area);

        std::vector<store_t> f_init(static_cast<size_t>(Q) * n);
        for (size_t idx = 0; idx < n; ++idx) {
            real u0 = (flags[idx] == SOLID || flags[idx] == OBSTACLE) ? real(0) : real(c.u_in);
            real u2 = u0 * u0;
            for (int q = 0; q < Q; ++q) {
                real cu = real(CX[q]) * u0;
                real feq = real(W[q]) * (real(1) + real(3) * cu + real(4.5) * cu * cu - real(1.5) * u2);
#if defined(HFOAM_LBM_FP16S)
                f_init[static_cast<size_t>(q) * n + idx] = __float2half_rn(feq - real(W[q]));
#else
                f_init[static_cast<size_t>(q) * n + idx] = feq;
#endif
            }
        }

        store_t* df = nullptr;
#if defined(HFOAM_LBM_PULL)
        store_t* df2 = nullptr;
#endif
        real *drho = nullptr, *dux = nullptr, *duy = nullptr, *duz = nullptr;
        uint8_t* dflags = nullptr;
        double* dforce = nullptr;
        float *dT = nullptr, *dTnew = nullptr;

        const size_t f_bytes = static_cast<size_t>(Q) * n * sizeof(store_t);
        const size_t s_bytes = n * sizeof(real);
#if defined(HFOAM_LBM_PULL)
        size_t total_vram = 2 * f_bytes + n + (c.save_vtk || c.thermal_lbm ? 4 * s_bytes : 0) + 3 * sizeof(double);
#else
        size_t total_vram = f_bytes + n + (c.save_vtk || c.thermal_lbm ? 4 * s_bytes : 0) + 3 * sizeof(double);
#endif
        if (c.thermal_lbm) total_vram += 2 * n * sizeof(float);

        cudaMalloc(&df, f_bytes);
#if defined(HFOAM_LBM_PULL)
        cudaMalloc(&df2, f_bytes);
#endif
        cudaMalloc(&dflags, n);
        cudaMalloc(&dforce, 3 * sizeof(double));
        cudaMemset(dforce, 0, 3 * sizeof(double));
        if (c.save_vtk || c.thermal_lbm) {
            cudaMalloc(&drho, s_bytes);
            cudaMalloc(&dux, s_bytes);
            cudaMalloc(&duy, s_bytes);
            cudaMalloc(&duz, s_bytes);
        }
        if (c.thermal_lbm) {
            std::vector<float> t0(n, static_cast<float>(c.t_in));
            for (size_t i = 0; i < n; ++i) if (flags[i] == OBSTACLE) t0[i] = static_cast<float>(c.t_solid);
            cudaMalloc(&dT, n * sizeof(float));
            cudaMalloc(&dTnew, n * sizeof(float));
            cudaMemcpy(dT, t0.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        }

        cudaMemcpy(df, f_init.data(), f_bytes, cudaMemcpyHostToDevice);
#if defined(HFOAM_LBM_PULL)
        cudaMemcpy(df2, f_init.data(), f_bytes, cudaMemcpyHostToDevice);
#endif
        std::vector<uint8_t> dflags_host = flags;
        for (int k = 1; k + 1 < c.nz; ++k) {
            for (int j = 1; j + 1 < c.ny; ++j) {
                for (int i = 1; i + 1 < c.nx; ++i) {
                    size_t idx = (static_cast<size_t>(k) * c.ny + j) * c.nx + i;
                    if (flags[idx] == SOLID || flags[idx] == OBSTACLE) continue;
                    bool all_fluid = true;
                    for (int q = 1; q < Q; ++q) {
                        size_t nidx = (static_cast<size_t>(k + CZ[q]) * c.ny + (j + CY[q])) * c.nx + (i + CX[q]);
                        if (flags[nidx] == SOLID || flags[nidx] == OBSTACLE) { all_fluid = false; break; }
                    }
                    if (all_fluid) dflags_host[idx] |= FAST_INTERIOR_BIT;
                }
            }
        }
        cudaMemcpy(dflags, dflags_host.data(), n, cudaMemcpyHostToDevice);

        const int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        const real tau0 = real(3.0 * c.nu + 0.5);
        const real cs2_factor = real(18.0 * c.cs_les * c.cs_les);
        const float alpha_th = static_cast<float>(c.nu / std::max(0.1, c.pr));

        // Warmup 4 steps
        for (int w = 0; w < 2; ++w) {
#if !defined(HFOAM_LBM_PULL)
            lbm_aa_even_kernel<<<blocks, threads>>>(
                df, dflags, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
            lbm_aa_odd_kernel<false, false><<<blocks, threads>>>(
                df, dflags, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
#else
            lbm_pull_kernel<false, false><<<blocks, threads>>>(
                df, df2, dflags, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
            std::swap(df, df2);
            lbm_pull_kernel<false, false><<<blocks, threads>>>(
                df, df2, dflags, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
            std::swap(df, df2);
#endif
        }
        cudaDeviceSynchronize();

        auto t0 = std::chrono::steady_clock::now();
#if !defined(HFOAM_LBM_PULL)
        const int pairs = c.steps / 2;
        for (int p = 0; p < pairs; ++p) {
            const bool is_last = (p == pairs - 1);
            const bool need_macro = (is_last && c.save_vtk) || c.thermal_lbm;
            const bool need_force = (is_last && c.compute_forces);

            lbm_aa_even_kernel<<<blocks, threads>>>(
                df, dflags, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));

            if (!need_macro && !need_force) {
                lbm_aa_odd_kernel<false, false><<<blocks, threads>>>(
                    df, dflags, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                    c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
            } else if (need_macro && !need_force) {
                lbm_aa_odd_kernel<true, false><<<blocks, threads>>>(
                    df, dflags, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                    c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
            } else if (!need_macro && need_force) {
                lbm_aa_odd_kernel<false, true><<<blocks, threads>>>(
                    df, dflags, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                    c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
            } else {
                lbm_aa_odd_kernel<true, true><<<blocks, threads>>>(
                    df, dflags, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                    c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
            }

            if (c.thermal_lbm) {
                thermal_scalar_step_kernel<<<blocks, threads>>>(
                    dT, dTnew, dux, duy, duz, dflags, c.nx, c.ny, c.nz, n,
                    alpha_th, static_cast<float>(c.t_in), static_cast<float>(c.t_solid));
                std::swap(dT, dTnew);
            }
        }
        const char* kStreamingMode = "aa_single_buf";
#else
        for (int s = 0; s < c.steps; ++s) {
            const bool is_last = (s == c.steps - 1);
            const bool need_macro = (is_last && c.save_vtk) || c.thermal_lbm;
            const bool need_force = (is_last && c.compute_forces);
            if (!need_macro && !need_force) {
                lbm_pull_kernel<false, false><<<blocks, threads>>>(
                    df, df2, dflags, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                    c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
            } else if (need_macro && !need_force) {
                lbm_pull_kernel<true, false><<<blocks, threads>>>(
                    df, df2, dflags, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                    c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
            } else if (!need_macro && need_force) {
                lbm_pull_kernel<false, true><<<blocks, threads>>>(
                    df, df2, dflags, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                    c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
            } else {
                lbm_pull_kernel<true, true><<<blocks, threads>>>(
                    df, df2, dflags, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                    c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
            }
            std::swap(df, df2);
            if (c.thermal_lbm) {
                thermal_scalar_step_kernel<<<blocks, threads>>>(
                    dT, dTnew, dux, duy, duz, dflags, c.nx, c.ny, c.nz, n,
                    alpha_th, static_cast<float>(c.t_in), static_cast<float>(c.t_solid));
                std::swap(dT, dTnew);
            }
        }
        const char* kStreamingMode = "pull_two_buf";
#endif
        cudaDeviceSynchronize();
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double mlups = (wall_s > 0.0) ? (static_cast<double>(n) * c.steps / wall_s / 1e6) : 0.0;
        double vram_mb = static_cast<double>(total_vram) / (1024.0 * 1024.0);

        double fxyz[3] = {0.0, 0.0, 0.0};
        cudaMemcpy(fxyz, dforce, 3 * sizeof(double), cudaMemcpyDeviceToHost);
        double q_dyn = 0.5 * c.u_in * c.u_in * ref_area;
        double cd = (q_dyn > 1e-12) ? (fxyz[0] / q_dyn) : 0.0;
        double cl = (q_dyn > 1e-12) ? (fxyz[1] / q_dyn) : 0.0;

        if (c.save_vtk) {
            std::vector<real> rho(n), ux(n), uy(n), uz(n);
            std::vector<float> temp;
            cudaMemcpy(rho.data(), drho, s_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(ux.data(), dux, s_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(uy.data(), duy, s_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(uz.data(), duz, s_bytes, cudaMemcpyDeviceToHost);
            if (c.thermal_lbm) {
                temp.resize(n);
                cudaMemcpy(temp.data(), dT, n * sizeof(float), cudaMemcpyDeviceToHost);
            }
            write_vtk(c, rho, ux, uy, uz, flags, c.thermal_lbm ? &temp : nullptr, c.out_prefix + ".vtk");
        }

        cudaFree(df);
#if defined(HFOAM_LBM_PULL)
        cudaFree(df2);
#endif
        cudaFree(dflags); cudaFree(dforce);
        if (drho) { cudaFree(drho); cudaFree(dux); cudaFree(duy); cudaFree(duz); }
        if (dT) { cudaFree(dT); cudaFree(dTnew); }

        write_perf_json(c, wall_s, mlups, vram_mb, cd, cl, "hfoam_lbm_3d_gpu");
        std::cout << std::fixed << std::setprecision(3)
                  << "scene=" << c.scene << " precision=" << kPrecisionName
                  << " streaming=" << kStreamingMode << " cells=" << n << " steps=" << c.steps
                  << " vram=" << vram_mb << "MB wall=" << wall_s << "s MLUPS=" << mlups;
        if (c.compute_forces) std::cout << " Cd=" << cd << " Cl=" << cl;
        std::cout << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
