#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// HFOAM-GPU: Multi-Level 2:1 Static Grid Refinement (AMR) D3Q19 Cumulant + Bouzidi LBM
//   - Acoustic scaling: dx_f = dx_c / 2, dt_f = dt_c / 2, nu_f = 2 * nu_c, tau_f = 2*tau_c - 0.5
//   - Cell-centered 2x2x2 bijective refinement with 2-cell halo
//   - Trilinear spatial + temporal midpoint (t^n, t^{n+1/2}) Coarse->Fine explosion
//     with exact Chapman-Enskog f_neq rescaling (tau_f / (2*tau_c))
//   - Volumetric 2x2x2 Fine->Coarse coalescence with f_neq rescaling (2*tau_c / tau_f)
//   - Exact D3Q19 Central-Moment Cumulant collision (Geier et al. 2015 / De Rosis 2017)
//   - Race-free Pull-Bouzidi (2001) + Mei et al. (2002) curved momentum exchange on finest level
// ---------------------------------------------------------------------------

namespace hfoam_amr {

static constexpr int Q = 19;
enum CellType : uint8_t { FLUID = 0, SOLID = 1, INLET = 2, OUTLET = 3, OBSTACLE = 4, SLIP = 5 };
static constexpr uint8_t FAST_INTERIOR_BIT = 0x80;

static constexpr int CX[Q]  = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
static constexpr int CY[Q]  = {0, 0, 0, 1,-1, 0, 0, 1, 1,-1,-1, 0, 0, 0, 0, 1,-1, 1,-1};
static constexpr int CZ[Q]  = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1, 1,-1,-1, 1, 1,-1,-1};
static constexpr float W[Q] = {
    1.0f/3.0f,
    1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f,
    1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f,
    1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f
};

__device__ static constexpr int kCX[Q]  = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
__device__ static constexpr int kCY[Q]  = {0, 0, 0, 1,-1, 0, 0, 1, 1,-1,-1, 0, 0, 0, 0, 1,-1, 1,-1};
__device__ static constexpr int kCZ[Q]  = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1, 1,-1,-1, 1, 1,-1,-1};
__device__ static constexpr int kOPP[Q] = {0, 2, 1, 4, 3, 6, 5,10, 9, 8, 7,14,13,12,11,18,17,16,15};
__device__ static constexpr float kW[Q] = {
    1.0f/3.0f,
    1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f,
    1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f,
    1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f
};

__device__ __forceinline__ float feq_q(int q, float r, float vx, float vy, float vz) {
    const float cu = kCX[q] * vx + kCY[q] * vy + kCZ[q] * vz;
    const float u2 = vx * vx + vy * vy + vz * vz;
    return kW[q] * r * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * u2);
}

__device__ __forceinline__ float compute_qw(float phi_f, float phi_s) {
    const float denom = phi_f - phi_s;
    float q = (denom > 1e-6f) ? (phi_f / denom) : 0.5f;
    return fminf(fmaxf(q, 0.01f), 0.99f);
}

// Exact D3Q19 Central-Moment Cumulant Collision (Geier et al. 2015 / De Rosis 2017)
__device__ __forceinline__ void collide_cumulant_d3q19(
    float loc[Q], float r, float vx, float vy, float vz, float tau0, float cs2_factor, float wall_dist
) {
    const float mx = r * vx, my = r * vy, mz = r * vz;
    const float mxx = (loc[1]+loc[2]) + (loc[7]+loc[8]+loc[9]+loc[10]) + (loc[11]+loc[12]+loc[13]+loc[14]);
    const float myy = (loc[3]+loc[4]) + (loc[7]+loc[8]+loc[9]+loc[10]) + (loc[15]+loc[16]+loc[17]+loc[18]);
    const float mzz = (loc[5]+loc[6]) + (loc[11]+loc[12]+loc[13]+loc[14]) + (loc[15]+loc[16]+loc[17]+loc[18]);
    const float mxy = (loc[7]-loc[8]) - (loc[9]-loc[10]);
    const float mxz = (loc[11]-loc[12]) - (loc[13]-loc[14]);
    const float myz = (loc[15]-loc[16]) - (loc[17]-loc[18]);

    const float vx2 = vx*vx, vy2 = vy*vy, vz2 = vz*vz;
    const float kxx = mxx - r*vx2, kyy = myy - r*vy2, kzz = mzz - r*vz2;
    const float kxy = mxy - r*vx*vy, kxz = mxz - r*vx*vz, kyz = myz - r*vy*vz;

    const float inv_r = (r > 1e-6f) ? (1.0f / r) : 1.0f;
    const float tr_eq = (kxx + kyy + kzz) * (1.0f / 3.0f);
    const float sxx = kxx - tr_eq, syy = kyy - tr_eq, szz = kzz - tr_eq;

    float tau = tau0;
    if (cs2_factor > 0.0f) {
        float cs2_eff = cs2_factor;
        if (wall_dist > 0.0f && wall_dist < 8.0f) {
            float vd = fmaxf(0.5f, 1.0f - expf(-wall_dist * 0.5f));
            cs2_eff *= vd * vd;
        }
        const float qmag = sqrtf(sxx*sxx + syy*syy + szz*szz + 2.0f*(kxy*kxy + kxz*kxz + kyz*kyz));
        tau = 0.5f * (tau0 + sqrtf(tau0 * tau0 + cs2_eff * qmag * inv_r));
    }
    const float omega1 = 1.0f / fmaxf(tau, 0.50002f);
    const float omega_b = 1.0f;
    const float om1 = 1.0f - omega1;

    const float tr_s = (1.0f - omega_b) * (kxx + kyy + kzz) + omega_b * r;
    const float kxx_s = tr_s * (1.0f / 3.0f) + om1 * sxx;
    const float kyy_s = tr_s * (1.0f / 3.0f) + om1 * syy;
    const float kzz_s = tr_s * (1.0f / 3.0f) + om1 * szz;
    const float kxy_s = om1 * kxy, kxz_s = om1 * kxz, kyz_s = om1 * kyz;

    // 3rd & 4th order cumulants relaxed to equilibrium (Galilean-invariant high-Re stability)
    const float kxxyy_s = kxx_s * kyy_s * inv_r + 2.0f * kxy_s * kxy_s * inv_r;
    const float kxxzz_s = kxx_s * kzz_s * inv_r + 2.0f * kxz_s * kxz_s * inv_r;
    const float kyyzz_s = kyy_s * kzz_s * inv_r + 2.0f * kyz_s * kyz_s * inv_r;

    const float mxx_s = kxx_s + r*vx2, myy_s = kyy_s + r*vy2, mzz_s = kzz_s + r*vz2;
    const float mxy_s = kxy_s + r*vx*vy, mxz_s = kxz_s + r*vx*vz, myz_s = kyz_s + r*vy*vz;

    const float mxxy_s = 2.0f*vx*kxy_s + vy*kxx_s + r*vx2*vy;
    const float mxxz_s = 2.0f*vx*kxz_s + vz*kxx_s + r*vx2*vz;
    const float mxyy_s = 2.0f*vy*kxy_s + vx*kyy_s + r*vx*vy2;
    const float myyz_s = 2.0f*vy*kyz_s + vz*kyy_s + r*vy2*vz;
    const float mxzz_s = 2.0f*vz*kxz_s + vx*kzz_s + r*vx*vz2;
    const float myzz_s = 2.0f*vz*kyz_s + vy*kzz_s + r*vy*vz2;

    const float mxxyy_s = kxxyy_s + vx2*kyy_s + vy2*kxx_s + 4.0f*vx*vy*kxy_s + r*vx2*vy2;
    const float mxxzz_s = kxxzz_s + vx2*kzz_s + vz2*kxx_s + 4.0f*vx*vz*kxz_s + r*vx2*vz2;
    const float myyzz_s = kyyzz_s + vy2*kzz_s + vz2*kyy_s + 4.0f*vy*vz*kyz_s + r*vy2*vz2;

    loc[7]  = 0.25f * (mxxyy_s + mxyy_s + mxxy_s + mxy_s);
    loc[8]  = 0.25f * (mxxyy_s - mxyy_s + mxxy_s - mxy_s);
    loc[9]  = 0.25f * (mxxyy_s + mxyy_s - mxxy_s - mxy_s);
    loc[10] = 0.25f * (mxxyy_s - mxyy_s - mxxy_s + mxy_s);

    loc[11] = 0.25f * (mxxzz_s + mxzz_s + mxxz_s + mxz_s);
    loc[12] = 0.25f * (mxxzz_s - mxzz_s + mxxz_s - mxz_s);
    loc[13] = 0.25f * (mxxzz_s + mxzz_s - mxxz_s - mxz_s);
    loc[14] = 0.25f * (mxxzz_s - mxzz_s - mxxz_s + mxz_s);

    loc[15] = 0.25f * (myyzz_s + myzz_s + myyz_s + myz_s);
    loc[16] = 0.25f * (myyzz_s - myzz_s + myyz_s - myz_s);
    loc[17] = 0.25f * (myyzz_s + myzz_s - myyz_s - myz_s);
    loc[18] = 0.25f * (myyzz_s - myzz_s - myyz_s + myz_s);

    const float sx = mxx_s - mxxyy_s - mxxzz_s, dx_m = mx - mxyy_s - mxzz_s;
    const float sy = myy_s - mxxyy_s - myyzz_s, dy_m = my - mxxy_s - myzz_s;
    const float sz_m = mzz_s - mxxzz_s - myyzz_s, dz_m = mz - mxxz_s - myyz_s;
    loc[1] = 0.5f * (sx + dx_m);   loc[2] = 0.5f * (sx - dx_m);
    loc[3] = 0.5f * (sy + dy_m);   loc[4] = 0.5f * (sy - dy_m);
    loc[5] = 0.5f * (sz_m + dz_m); loc[6] = 0.5f * (sz_m - dz_m);
    loc[0] = r - (sx + sy + sz_m + mxxyy_s + mxxzz_s + myyzz_s);
}

// ---------------------------------------------------------------------------
// Pull-Scheme Cumulant + Bouzidi (2001) + Mei et al. (2002) Level Step Kernel
template <bool HAS_SDF, bool ACCUM_FORCE>
__global__ __launch_bounds__(256)
void lbm_level_step_kernel(
    const float* __restrict__ f_in,
    float* __restrict__ f_out,
    const uint8_t* __restrict__ flags,
    const float* __restrict__ sdf,
    double* __restrict__ force_xyz,
    int nx, int ny, int nz, size_t n,
    float tau0, float u_in, float cs2_factor,
    int is_coarsest
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint8_t raw_fl = __ldg(flags + idx);
    const uint8_t fl = raw_fl & 0x7F;
    if (fl == SOLID || fl == OBSTACLE) return;

    const ptrdiff_t sz = static_cast<ptrdiff_t>(nx) * ny;
    float loc[Q];
    loc[0] = __ldg(f_in + idx);

    if (raw_fl & FAST_INTERIOR_BIT) {
        #pragma unroll
        for (int q = 1; q < Q; ++q) {
            const ptrdiff_t off = kCX[q] + static_cast<ptrdiff_t>(kCY[q]) * nx + static_cast<ptrdiff_t>(kCZ[q]) * sz;
            loc[q] = __ldg(f_in + static_cast<size_t>(q) * n + static_cast<size_t>(static_cast<ptrdiff_t>(idx) - off));
        }
    } else {
        const int i = static_cast<int>(idx % nx);
        const size_t rem = idx / nx;
        const int j = static_cast<int>(rem % ny);
        const int k = static_cast<int>(rem / ny);
        const float phi_f = HAS_SDF ? __ldg(sdf + idx) : 1.0f;
        float dfx = 0.0f, dfy = 0.0f, dfz = 0.0f;

        #pragma unroll
        for (int q = 1; q < Q; ++q) {
            const int oq = kOPP[q];
            const int si = i - kCX[q], sj = j - kCY[q], sk = k - kCZ[q];
            if (si >= 0 && si < nx && sj >= 0 && sj < ny && sk >= 0 && sk < nz) {
                const size_t sidx = (static_cast<size_t>(sk) * ny + sj) * nx + si;
                const uint8_t sfl = __ldg(flags + sidx) & 0x7F;
                if (sfl == SOLID || sfl == OBSTACLE) {
                    const float f_out_wall = __ldg(f_in + static_cast<size_t>(oq) * n + idx);
                    float f_ref = f_out_wall;
                    if constexpr (HAS_SDF) {
                        if (sfl == OBSTACLE) {
                            const float qw = compute_qw(phi_f, __ldg(sdf + sidx));
                            if (qw < 0.5f) {
                                const int fi = i + kCX[q], fj = j + kCY[q], fk = k + kCZ[q];
                                if (fi >= 0 && fi < nx && fj >= 0 && fj < ny && fk >= 0 && fk < nz) {
                                    const size_t fidx = (static_cast<size_t>(fk) * ny + fj) * nx + fi;
                                    const uint8_t ffl = __ldg(flags + fidx) & 0x7F;
                                    if (ffl != SOLID && ffl != OBSTACLE) {
                                        const float f_ff = __ldg(f_in + static_cast<size_t>(oq) * n + fidx);
                                        f_ref = 2.0f * qw * f_out_wall + (1.0f - 2.0f * qw) * f_ff;
                                    }
                                }
                            } else {
                                const float f_away = __ldg(f_in + static_cast<size_t>(q) * n + idx);
                                const float inv_2q = 0.5f / qw;
                                f_ref = inv_2q * f_out_wall + (1.0f - inv_2q) * f_away;
                            }
                            if constexpr (ACCUM_FORCE) {
                                const float p = f_out_wall + f_ref;
                                dfx -= p * static_cast<float>(kCX[q]);
                                dfy -= p * static_cast<float>(kCY[q]);
                                dfz -= p * static_cast<float>(kCZ[q]);
                            }
                        }
                    }
                    loc[q] = f_ref;
                } else {
                    loc[q] = __ldg(f_in + static_cast<size_t>(q) * n + sidx);
                }
            } else if (is_coarsest && si >= nx && i > 0) {
                loc[q] = __ldg(f_in + static_cast<size_t>(q) * n + (idx - 1));
            } else if (is_coarsest && si < 0) {
                loc[q] = feq_q(q, 1.0f, u_in, 0.0f, 0.0f);
            } else if (fl == SLIP) {
                int rcx = kCX[q], rcy = kCY[q], rcz = kCZ[q];
                if (sj < 0 || sj >= ny) rcy = -rcy;
                if (sk < 0 || sk >= nz) rcz = -rcz;
                int qs = oq;
                const int q0 = (q <= 6) ? 1 : 7, q1 = (q <= 6) ? 7 : 19;
                #pragma unroll
                for (int kk = q0; kk < q1; ++kk) {
                    if (kCX[kk] == rcx && kCY[kk] == rcy && kCZ[kk] == rcz) { qs = kk; break; }
                }
                loc[q] = __ldg(f_in + static_cast<size_t>(qs) * n + idx);
            } else {
                loc[q] = __ldg(f_in + static_cast<size_t>(q) * n + idx);
            }
        }
        if constexpr (ACCUM_FORCE) {
            if (dfx != 0.0f || dfy != 0.0f || dfz != 0.0f) {
                atomicAdd(force_xyz + 0, static_cast<double>(dfx));
                atomicAdd(force_xyz + 1, static_cast<double>(dfy));
                atomicAdd(force_xyz + 2, static_cast<double>(dfz));
            }
        }
    }

    float r = loc[0]+loc[1]+loc[2]+loc[3]+loc[4]+loc[5]+loc[6]
            + loc[7]+loc[8]+loc[9]+loc[10]+loc[11]+loc[12]+loc[13]+loc[14]
            + loc[15]+loc[16]+loc[17]+loc[18];
    float vx = (loc[1]-loc[2]) + (loc[7]-loc[8]) + (loc[9]-loc[10]) + (loc[11]-loc[12]) + (loc[13]-loc[14]);
    float vy = (loc[3]-loc[4]) + (loc[7]+loc[8]) - (loc[9]+loc[10]) + (loc[15]-loc[16]) + (loc[17]-loc[18]);
    float vz = (loc[5]-loc[6]) + (loc[11]+loc[12]) - (loc[13]+loc[14]) + (loc[15]+loc[16]) - (loc[17]+loc[18]);
    const float inv_r = (r > 1e-6f) ? (1.0f / r) : 1.0f;
    vx *= inv_r; vy *= inv_r; vz *= inv_r;

    if (fl == INLET) {
        const float r_in = (loc[0]+loc[3]+loc[4]+loc[5]+loc[6]+loc[15]+loc[16]+loc[17]+loc[18]
                          + 2.0f*(loc[2]+loc[8]+loc[10]+loc[12]+loc[14])) / (1.0f - u_in);
        r = fminf(fmaxf(r_in, 0.85f), 1.15f);
        vx = u_in; vy = 0.0f; vz = 0.0f;
        #pragma unroll
        for (int q = 0; q < Q; ++q) loc[q] = feq_q(q, r, vx, vy, vz);
    } else {
        if (fl == OUTLET) {
            r = 1.0f;
        } else if (fl == SLIP) {
            const size_t rem = idx / nx;
            const int j = static_cast<int>(rem % ny);
            const int k = static_cast<int>(rem / ny);
            if (is_coarsest && (j == 0 || j == ny - 1)) vy = 0.0f;
            if (k == 0 || (is_coarsest && k == nz - 1)) vz = 0.0f;
        }
        const float wd = HAS_SDF ? __ldg(sdf + idx) : -1.0f;
        collide_cumulant_d3q19(loc, r, vx, vy, vz, tau0, cs2_factor, wd);
    }

    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        f_out[static_cast<size_t>(q) * n + idx] = loc[q];
    }
}

// ---------------------------------------------------------------------------
// AMR Coupling Kernel 1: Coarse -> Fine Explosion (2-cell outer halo of Fine Grid)
__global__ __launch_bounds__(256)
void amr_explode_c2f_kernel(
    const float* __restrict__ fc_old,
    const float* __restrict__ fc_new,
    float* __restrict__ ff_dst,
    const uint8_t* __restrict__ ff_flags,
    int ncx, int ncy, int ncz, size_t nc,
    int nfx, int nfy, int nfz, size_t nf,
    int ox, int oy, int oz,
    float alpha_t, float scale_c2f
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= nf) return;

    const int i = static_cast<int>(idx % nfx);
    const size_t rem = idx / nfx;
    const int j = static_cast<int>(rem % nfy);
    const int k = static_cast<int>(rem / nfy);

    const bool on_halo = (i < 2 || i >= nfx - 2 || j < 2 || j >= nfy - 2
                          || (oz > 0 && k < 2) || k >= nfz - 2);
    if (!on_halo) return;

    const uint8_t fl = __ldg(ff_flags + idx) & 0x7F;
    if (fl == SOLID || fl == OBSTACLE) return;

    const float xc = static_cast<float>(ox) + 0.5f * static_cast<float>(i) - 0.25f;
    const float yc = static_cast<float>(oy) + 0.5f * static_cast<float>(j) - 0.25f;
    const float zc = static_cast<float>(oz) + 0.5f * static_cast<float>(k) - 0.25f;

    const int ix0 = max(0, min(ncx - 2, static_cast<int>(floorf(xc))));
    const int iy0 = max(0, min(ncy - 2, static_cast<int>(floorf(yc))));
    const int iz0 = max(0, min(ncz - 2, static_cast<int>(floorf(zc))));
    const float tx = fminf(fmaxf(xc - ix0, 0.0f), 1.0f);
    const float ty = fminf(fmaxf(yc - iy0, 0.0f), 1.0f);
    const float tz = fminf(fmaxf(zc - iz0, 0.0f), 1.0f);

    const float w000 = (1.0f - tx) * (1.0f - ty) * (1.0f - tz);
    const float w100 = tx * (1.0f - ty) * (1.0f - tz);
    const float w010 = (1.0f - tx) * ty * (1.0f - tz);
    const float w110 = tx * ty * (1.0f - tz);
    const float w001 = (1.0f - tx) * (1.0f - ty) * tz;
    const float w101 = tx * (1.0f - ty) * tz;
    const float w011 = (1.0f - tx) * ty * tz;
    const float w111 = tx * ty * tz;

    const size_t c000 = (static_cast<size_t>(iz0) * ncy + iy0) * ncx + ix0;
    const size_t c100 = c000 + 1;
    const size_t c010 = c000 + ncx;
    const size_t c110 = c010 + 1;
    const size_t szc = static_cast<size_t>(ncx) * ncy;
    const size_t c001 = c000 + szc;
    const size_t c101 = c100 + szc;
    const size_t c011 = c010 + szc;
    const size_t c111 = c110 + szc;

    float f_interp[Q];
    const float one_m_at = 1.0f - alpha_t;
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        const size_t qoff = static_cast<size_t>(q) * nc;
        auto sample_c = [&](size_t cid) -> float {
            const float v0 = __ldg(fc_old + qoff + cid);
            if (alpha_t == 0.0f) return v0;
            return one_m_at * v0 + alpha_t * __ldg(fc_new + qoff + cid);
        };
        f_interp[q] = w000 * sample_c(c000) + w100 * sample_c(c100)
                    + w010 * sample_c(c010) + w110 * sample_c(c110)
                    + w001 * sample_c(c001) + w101 * sample_c(c101)
                    + w011 * sample_c(c011) + w111 * sample_c(c111);
    }

    float r = 0.0f, vx = 0.0f, vy = 0.0f, vz = 0.0f;
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        r += f_interp[q];
        vx += kCX[q] * f_interp[q];
        vy += kCY[q] * f_interp[q];
        vz += kCZ[q] * f_interp[q];
    }
    const float inv_r = (r > 1e-6f) ? (1.0f / r) : 1.0f;
    vx *= inv_r; vy *= inv_r; vz *= inv_r;

    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        const float feq = feq_q(q, r, vx, vy, vz);
        ff_dst[static_cast<size_t>(q) * nf + idx] = feq + scale_c2f * (f_interp[q] - feq);
    }
}

// ---------------------------------------------------------------------------
// AMR Coupling Kernel 2: Fine -> Coarse Coalescence (2x2x2 Volumetric Average)
__global__ __launch_bounds__(256)
void amr_coalesce_f2c_kernel(
    const float* __restrict__ ff_src,
    const uint8_t* __restrict__ ff_flags,
    float* __restrict__ fc_dst,
    int ncx, int ncy, int ncz, size_t nc,
    int nfx, int nfy, int nfz, size_t nf,
    int ox, int oy, int oz,
    float scale_f2c
) {
    const int nbx = nfx / 2 - 2;
    const int nby = nfy / 2 - 2;
    const int k_start = (oz == 0) ? 0 : 1;
    const int nbz = nfz / 2 - 1 - k_start;
    const size_t total = static_cast<size_t>(nbx) * nby * nbz;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const int li = static_cast<int>(tid % nbx) + 1;
    const size_t rem = tid / nbx;
    const int lj = static_cast<int>(rem % nby) + 1;
    const int lk = static_cast<int>(rem / nby) + k_start;

    const int I = ox + li, J = oy + lj, K = oz + lk;
    const size_t cidx = (static_cast<size_t>(K) * ncy + J) * ncx + I;

    const int fi0 = 2 * li, fj0 = 2 * lj, fk0 = 2 * lk;
    float favg[Q];
    #pragma unroll
    for (int q = 0; q < Q; ++q) favg[q] = 0.0f;

    int cnt = 0;
    for (int dk = 0; dk < 2; ++dk) {
        for (int dj = 0; dj < 2; ++dj) {
            for (int di = 0; di < 2; ++di) {
                const size_t fidx = (static_cast<size_t>(fk0 + dk) * nfy + (fj0 + dj)) * nfx + (fi0 + di);
                const uint8_t ffl = __ldg(ff_flags + fidx) & 0x7F;
                if (ffl == SOLID || ffl == OBSTACLE) continue;
                ++cnt;
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    favg[q] += __ldg(ff_src + static_cast<size_t>(q) * nf + fidx);
                }
            }
        }
    }
    if (cnt == 0) return;
    const float inv_cnt = 1.0f / static_cast<float>(cnt);
    float r = 0.0f, vx = 0.0f, vy = 0.0f, vz = 0.0f;
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        favg[q] *= inv_cnt;
        r += favg[q];
        vx += kCX[q] * favg[q];
        vy += kCY[q] * favg[q];
        vz += kCZ[q] * favg[q];
    }
    const float inv_r = (r > 1e-6f) ? (1.0f / r) : 1.0f;
    vx *= inv_r; vy *= inv_r; vz *= inv_r;

    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        const float feq = feq_q(q, r, vx, vy, vz);
        fc_dst[static_cast<size_t>(q) * nc + cidx] = feq + scale_f2c * (favg[q] - feq);
    }
}

// ---------------------------------------------------------------------------
// Analytical Signed Distance Functions (physical meters, >0 fluid, <=0 solid)
inline float sdf_sphere(float x, float y, float z, float cx, float cy, float cz, float R) {
    float dx = x - cx, dy = y - cy, dz = z - cz;
    return std::sqrt(dx*dx + dy*dy + dz*dz) - R;
}

inline float sdf_ahmed(float x, float y, float z, float slant_deg) {
    const float L = 1.044f, W = 0.389f, H = 0.288f, g = 0.050f, R = 0.100f;
    const float slant_len = 0.222f;
    const float phi = slant_deg * 3.14159265358979f / 180.0f;
    const float cphi = std::cos(phi), sphi = std::sin(phi);
    const float x_sl = L - slant_len * cphi;
    const float z_top = g + H;

    float dx = std::max(-x, x - L);
    float dy = std::abs(y) - 0.5f * W;
    float dz = std::max(g - z, z - z_top);
    float d_box;
    if (dx > 0.0f || dy > 0.0f || dz > 0.0f) {
        float px = std::max(dx, 0.0f), py = std::max(dy, 0.0f), pz = std::max(dz, 0.0f);
        d_box = std::sqrt(px*px + py*py + pz*pz);
    } else {
        d_box = std::max(dx, std::max(dy, dz));
    }

    if (x < R) {
        float fx = std::max(R - x, 0.0f);
        float fy = std::max(std::abs(y) - (0.5f * W - R), 0.0f);
        float fz = std::max(std::max((g + R) - z, z - (z_top - R)), 0.0f);
        if (fy > 0.0f || fz > 0.0f) {
            float d_fillet = std::sqrt(fx*fx + fy*fy + fz*fz) - R;
            d_box = std::max(d_box, d_fillet);
        }
    }

    float d_slant = (x - x_sl) * sphi + (z - z_top) * cphi;
    return std::max(d_box, d_slant);
}

struct AmrLevel {
    int nx = 0, ny = 0, nz = 0;
    size_t n = 0;
    int ox = 0, oy = 0, oz = 0;
    float x0 = 0.0f, y0 = 0.0f, z0 = 0.0f;
    float dx = 1.0f;
    float nu_lu = 0.01f;
    float tau0 = 0.53f;
    float cs2_factor = 0.0f;
    float *f1 = nullptr, *f2 = nullptr;
    uint8_t *dflags = nullptr;
    float *dsdf = nullptr;
};

struct Config {
    std::string scene = "sphere";
    int levels = 2;
    int coarse_steps = 4000;
    int force_avg_steps = 500;
    float u_in = 0.06f;
    float re = 100.0f;
    float cs_les = 0.0f;
};

Config parse_args(int argc, char** argv) {
    Config c;
    auto need = [&](int& i) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + argv[i]);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--scene") c.scene = need(i);
        else if (k == "--levels") c.levels = std::stoi(need(i));
        else if (k == "--steps") c.coarse_steps = std::stoi(need(i));
        else if (k == "--force_avg") c.force_avg_steps = std::stoi(need(i));
        else if (k == "--u_in") c.u_in = std::stof(need(i));
        else if (k == "--re") c.re = std::stof(need(i));
        else if (k == "--les") c.cs_les = std::stof(need(i));
        else throw std::invalid_argument("unknown option: " + k);
    }
    return c;
}

} // namespace hfoam_amr

int main(int argc, char** argv) {
    using namespace hfoam_amr;
    try {
        Config cfg = parse_args(argc, argv);
        std::vector<AmrLevel> lvls(cfg.levels);

        double L_ref_phys = 1.0;
        double A_ref_phys = 1.0;
        float sphere_cx = 1.8f, sphere_cy = 2.0f, sphere_cz = 2.0f, sphere_R = 0.25f;
        float slant_deg = 25.0f;

        if (cfg.scene == "sphere") {
            L_ref_phys = 0.5;
            A_ref_phys = 3.141592653589793 * 0.25 * 0.25;
            lvls[0].nx = 120; lvls[0].ny = 80; lvls[0].nz = 80;
            lvls[0].dx = 0.05f; lvls[0].x0 = 0.0f; lvls[0].y0 = 0.0f; lvls[0].z0 = 0.0f;
            if (cfg.levels >= 2) {
                lvls[1].ox = 16; lvls[1].oy = 20; lvls[1].oz = 20;
                lvls[1].nx = 120; lvls[1].ny = 80; lvls[1].nz = 80;
            }
            if (cfg.levels >= 3) {
                lvls[2].ox = 16; lvls[2].oy = 16; lvls[2].oz = 16;
                lvls[2].nx = 128; lvls[2].ny = 96; lvls[2].nz = 96;
            }
        } else if (cfg.scene == "ahmed25" || cfg.scene == "ahmed35") {
            slant_deg = (cfg.scene == "ahmed25") ? 25.0f : 35.0f;
            L_ref_phys = 1.044;
            A_ref_phys = 0.389 * 0.288;

            // Low-blockage wind tunnel: 8.0m x 3.2m x 2.0m (blockage = 1.75%)
            lvls[0].nx = 200; lvls[0].ny = 80; lvls[0].nz = 50;
            lvls[0].dx = 0.04f; lvls[0].x0 = -2.0f; lvls[0].y0 = -1.6f; lvls[0].z0 = 0.0f;

            if (cfg.levels >= 2) {
                lvls[1].ox = 30; lvls[1].oy = 20; lvls[1].oz = 0;
                lvls[1].nx = 220; lvls[1].ny = 80; lvls[1].nz = 50;
            }
            if (cfg.levels >= 3) {
                lvls[2].ox = 25; lvls[2].oy = 17; lvls[2].oz = 0;
                lvls[2].nx = 240; lvls[2].ny = 92; lvls[2].nz = 64;
            }
            if (cfg.levels >= 4) {
                lvls[3].ox = 15; lvls[3].oy = 14; lvls[3].oz = 0;
                lvls[3].nx = 320; lvls[3].ny = 128; lvls[3].nz = 88;
            }
        } else {
            throw std::invalid_argument("unknown scene: " + cfg.scene);
        }

        const float nu_l0 = static_cast<float>((cfg.u_in * (L_ref_phys / lvls[0].dx)) / cfg.re);
        size_t total_cells = 0;
        size_t total_vram = 0;

        for (int l = 0; l < cfg.levels; ++l) {
            if (l > 0) {
                lvls[l].dx = lvls[l - 1].dx * 0.5f;
                lvls[l].x0 = lvls[l - 1].x0 + lvls[l].ox * lvls[l - 1].dx;
                lvls[l].y0 = lvls[l - 1].y0 + lvls[l].oy * lvls[l - 1].dx;
                lvls[l].z0 = lvls[l - 1].z0 + lvls[l].oz * lvls[l - 1].dx;
            }
            lvls[l].n = static_cast<size_t>(lvls[l].nx) * lvls[l].ny * lvls[l].nz;
            lvls[l].nu_lu = nu_l0 * static_cast<float>(1 << l);
            lvls[l].tau0 = 3.0f * lvls[l].nu_lu + 0.5f;
            lvls[l].cs2_factor = 18.0f * cfg.cs_les * cfg.cs_les;
            total_cells += lvls[l].n;

            std::vector<uint8_t> hflags(lvls[l].n, FLUID);
            std::vector<float> hsdf;
            const bool is_finest = (l == cfg.levels - 1);
            if (is_finest) hsdf.resize(lvls[l].n, 1.0f);

            for (int k = 0; k < lvls[l].nz; ++k) {
                float zc = lvls[l].z0 + (k + 0.5f) * lvls[l].dx;
                for (int j = 0; j < lvls[l].ny; ++j) {
                    float yc = lvls[l].y0 + (j + 0.5f) * lvls[l].dx;
                    for (int i = 0; i < lvls[l].nx; ++i) {
                        float xc = lvls[l].x0 + (i + 0.5f) * lvls[l].dx;
                        size_t idx = (static_cast<size_t>(k) * lvls[l].ny + j) * lvls[l].nx + i;
                        if (l == 0) {
                            if (i == 0) hflags[idx] = INLET;
                            else if (i == lvls[l].nx - 1) hflags[idx] = OUTLET;
                            else if (j == 0 || j == lvls[l].ny - 1 || k == 0 || k == lvls[l].nz - 1) hflags[idx] = SLIP;
                        } else if (lvls[l].oz == 0 && k == 0) {
                            hflags[idx] = SLIP;
                        }
                        if (is_finest) {
                            float d_phys = (cfg.scene == "sphere")
                                ? sdf_sphere(xc, yc, zc, sphere_cx, sphere_cy, sphere_cz, sphere_R)
                                : sdf_ahmed(xc, yc, zc, slant_deg);
                            float d_lu = d_phys / lvls[l].dx;
                            hsdf[idx] = d_lu;
                            if (d_lu <= 0.0f) hflags[idx] = OBSTACLE;
                        }
                    }
                }
            }

            std::vector<uint8_t> hflags_fast = hflags;
            for (int k = 1; k + 1 < lvls[l].nz; ++k) {
                for (int j = 1; j + 1 < lvls[l].ny; ++j) {
                    for (int i = 1; i + 1 < lvls[l].nx; ++i) {
                        size_t idx = (static_cast<size_t>(k) * lvls[l].ny + j) * lvls[l].nx + i;
                        if (hflags[idx] != FLUID) continue;
                        bool all_fl = true;
                        for (int q = 1; q < Q; ++q) {
                            size_t nid = (static_cast<size_t>(k + CZ[q]) * lvls[l].ny + (j + CY[q])) * lvls[l].nx + (i + CX[q]);
                            if (hflags[nid] == SOLID || hflags[nid] == OBSTACLE) { all_fl = false; break; }
                        }
                        if (all_fl) hflags_fast[idx] |= FAST_INTERIOR_BIT;
                    }
                }
            }

            std::vector<float> hf(static_cast<size_t>(Q) * lvls[l].n);
            for (int q = 0; q < Q; ++q) {
                float cu = CX[q] * cfg.u_in;
                float feq = W[q] * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * cfg.u_in * cfg.u_in);
                std::fill(hf.begin() + static_cast<size_t>(q) * lvls[l].n,
                          hf.begin() + static_cast<size_t>(q + 1) * lvls[l].n, feq);
            }

            size_t fbytes = static_cast<size_t>(Q) * lvls[l].n * sizeof(float);
            cudaMalloc(&lvls[l].f1, fbytes);
            cudaMalloc(&lvls[l].f2, fbytes);
            cudaMalloc(&lvls[l].dflags, lvls[l].n);
            cudaMemcpy(lvls[l].f1, hf.data(), fbytes, cudaMemcpyHostToDevice);
            cudaMemcpy(lvls[l].f2, hf.data(), fbytes, cudaMemcpyHostToDevice);
            cudaMemcpy(lvls[l].dflags, hflags_fast.data(), lvls[l].n, cudaMemcpyHostToDevice);
            total_vram += 2 * fbytes + lvls[l].n;
            if (is_finest) {
                cudaMalloc(&lvls[l].dsdf, lvls[l].n * sizeof(float));
                cudaMemcpy(lvls[l].dsdf, hsdf.data(), lvls[l].n * sizeof(float), cudaMemcpyHostToDevice);
                total_vram += lvls[l].n * sizeof(float);
            }
        }

        double* dforce = nullptr;
        cudaMalloc(&dforce, 3 * sizeof(double));
        cudaMemset(dforce, 0, 3 * sizeof(double));

        const int threads = 256;
        int force_samples = 0;
        const int force_start = std::max(0, cfg.coarse_steps - cfg.force_avg_steps);

        auto step_single = [&](int l, bool accum_force) {
            AmrLevel& L = lvls[l];
            int blocks = static_cast<int>((L.n + threads - 1) / threads);
            bool is_finest = (l == cfg.levels - 1);
            int is_coarsest = (l == 0) ? 1 : 0;
            if (is_finest) {
                if (accum_force) {
                    ++force_samples;
                    lbm_level_step_kernel<true, true><<<blocks, threads>>>(
                        L.f1, L.f2, L.dflags, L.dsdf, dforce, L.nx, L.ny, L.nz, L.n, L.tau0, cfg.u_in, L.cs2_factor, is_coarsest);
                } else {
                    lbm_level_step_kernel<true, false><<<blocks, threads>>>(
                        L.f1, L.f2, L.dflags, L.dsdf, dforce, L.nx, L.ny, L.nz, L.n, L.tau0, cfg.u_in, L.cs2_factor, is_coarsest);
                }
            } else {
                lbm_level_step_kernel<false, false><<<blocks, threads>>>(
                    L.f1, L.f2, L.dflags, nullptr, nullptr, L.nx, L.ny, L.nz, L.n, L.tau0, cfg.u_in, L.cs2_factor, is_coarsest);
            }
        };

        auto advance_level = [&](auto&& self, int l, bool accum_force) -> void {
            if (l == cfg.levels - 1) {
                step_single(l, accum_force);
                std::swap(lvls[l].f1, lvls[l].f2);
                return;
            }
            AmrLevel& C = lvls[l];
            AmrLevel& F = lvls[l + 1];
            const int f_blocks = static_cast<int>((F.n + threads - 1) / threads);
            const float scale_c2f = F.tau0 / (2.0f * C.tau0);
            const float scale_f2c = (C.tau0 < 0.505f) ? 1.0f : ((2.0f * C.tau0) / F.tau0);

            amr_explode_c2f_kernel<<<f_blocks, threads>>>(
                C.f1, C.f1, F.f1, F.dflags, C.nx, C.ny, C.nz, C.n, F.nx, F.ny, F.nz, F.n,
                F.ox, F.oy, F.oz, 0.0f, scale_c2f);

            self(self, l + 1, accum_force);

            step_single(l, false);

            amr_explode_c2f_kernel<<<f_blocks, threads>>>(
                C.f1, C.f2, F.f1, F.dflags, C.nx, C.ny, C.nz, C.n, F.nx, F.ny, F.nz, F.n,
                F.ox, F.oy, F.oz, 0.5f, scale_c2f);

            self(self, l + 1, accum_force);

            const int nbx = F.nx / 2 - 2;
            const int nby = F.ny / 2 - 2;
            const int k_start = (F.oz == 0) ? 0 : 1;
            const int nbz = F.nz / 2 - 1 - k_start;
            const int c_blocks = static_cast<int>((static_cast<size_t>(nbx) * nby * nbz + threads - 1) / threads);
            amr_coalesce_f2c_kernel<<<c_blocks, threads>>>(
                F.f1, F.dflags, C.f2, C.nx, C.ny, C.nz, C.n, F.nx, F.ny, F.nz, F.n,
                F.ox, F.oy, F.oz, scale_f2c);

            std::swap(C.f1, C.f2);
        };

        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < cfg.coarse_steps; ++s) {
            bool accum = (s >= force_start);
            advance_level(advance_level, 0, accum);
        }
        cudaDeviceSynchronize();
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        double fxyz[3] = {0.0, 0.0, 0.0};
        cudaMemcpy(fxyz, dforce, 3 * sizeof(double), cudaMemcpyDeviceToHost);
        if (force_samples > 0) {
            fxyz[0] /= force_samples; fxyz[1] /= force_samples; fxyz[2] /= force_samples;
        }
        const AmrLevel& fin = lvls.back();
        double ref_area_lu = A_ref_phys / (fin.dx * fin.dx);
        double q_dyn = 0.5 * cfg.u_in * cfg.u_in * ref_area_lu;
        double cd = fxyz[0] / q_dyn;
        double cl = fxyz[2] / q_dyn;

        double total_updates = 0.0;
        for (int l = 0; l < cfg.levels; ++l) {
            total_updates += static_cast<double>(lvls[l].n) * static_cast<double>(cfg.coarse_steps) * static_cast<double>(1 << l);
        }
        double eff_mlups = total_updates / wall_s / 1e6;

        std::cout << std::fixed << std::setprecision(4)
                  << "scene=" << cfg.scene << " levels=" << cfg.levels
                  << " dx_min=" << fin.dx << "m L_fin=" << (L_ref_phys / fin.dx)
                  << " total_cells=" << total_cells << " vram=" << (total_vram / (1024.0 * 1024.0)) << "MB"
                  << " wall=" << wall_s << "s eff_MLUPS=" << eff_mlups
                  << " Cd=" << cd << " Cl=" << cl << "\n";

        cudaFree(dforce);
        for (auto& L : lvls) {
            cudaFree(L.f1); cudaFree(L.f2); cudaFree(L.dflags);
            if (L.dsdf) cudaFree(L.dsdf);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
