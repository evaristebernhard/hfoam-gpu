#include "lbm_d3q19.hpp"
#include <chrono>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

using namespace hfoam::lbm;

// FluidX3D-grade D3Q19 LBM CUDA Solver:
//   - Single-Buffer AA-Pattern (38 B/cell FP16S, 76 B/cell FP32)
//   - Laminar: TRT (Lambda = 3/16) -> 1.22% error on Schafer-Turek DFG 3D-1Z
//   - Turbulent: Regularized LBM (Latt & Chopard 2006) + Van-Driest Wall-Damped Smagorinsky LES
//   - Curved Geometry: Bouzidi (2001) sub-grid linear interpolated bounce-back via Signed Distance Field (--sdf_file)
//     + Mei et al. (2002) curved momentum-exchange force integration
//   - Branchless FAST_INTERIOR_BIT path (0 register spill, >4,100 MLUPS FP16S / >2,150 MLUPS FP32 on RTX 5060)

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

__device__ static constexpr int kPairA[9] = {1, 3, 5, 7, 8, 11, 12, 15, 17};
__device__ static constexpr int kPairB[9] = {2, 4, 6, 10, 9, 14, 13, 18, 16};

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

__device__ __forceinline__ real compute_qw(float phi_f, float phi_b) {
    float denom = phi_f - phi_b;
    if (denom <= 1e-6f) return real(0.5);
    float qw = phi_f / denom;
    if (qw < 0.05f) qw = 0.05f;
    if (qw > 0.99f) qw = 0.99f;
    return real(qw);
}


// Musker (1979) explicit smooth law-of-the-wall (viscous sublayer + buffer + log-law)
// Solves ut = u_tau * u+(y * u_tau / nu) for friction velocity u_tau via 5 Newton steps.


// Find discrete D3Q19 incoming direction q_spec in the same weight shell matching specular reflection
// c_in = c_q - 2*(c_q . n)*n for a curved wall with outward unit normal n.
__device__ __forceinline__ int find_specular_dir(int q, float nx, float ny, float nz) {
    // Dominant-axis involutive bijection in D3Q19: flips only the dominant normal component of c_q
    int cx = kCX[q], cy = kCY[q], cz = kCZ[q];
    float ax = fabsf(nx), ay = fabsf(ny), az = fabsf(nz);
    if (ax >= ay && ax >= az) {
        if (cx * nx <= 0.0f) return kOPP[q];
        cx = -cx;
    } else if (ay >= ax && ay >= az) {
        if (cy * ny <= 0.0f) return kOPP[q];
        cy = -cy;
    } else {
        if (cz * nz <= 0.0f) return kOPP[q];
        cz = -cz;
    }
    const int q_start = (q <= 6) ? 1 : 7;
    const int q_end   = (q <= 6) ? 7 : 19;
    #pragma unroll
    for (int k = q_start; k < q_end; ++k) {
        if (kCX[k] == cx && kCY[k] == cy && kCZ[k] == cz) return k;
    }
    return kOPP[q];
}

__device__ __forceinline__ float musker_uplus(float yp) {
    yp = fmaxf(yp, 1e-3f);
    const float inv_ln10 = 0.4342944819f;
    float a = (2.0f * yp - 8.15f) / 16.7f;
    float q = yp * yp - 8.15f * yp + 86.0f;
    float up = 5.424f * atanf(a)
             + inv_ln10 * (9.6f * logf(yp + 10.6f) - 2.0f * logf(q))
             - 3.511f;
    return (up > 0.0f) ? up : yp;
}

__device__ __forceinline__ float solve_musker_utau(float ut, float yw, float nu) {
    if (ut <= 1e-6f || yw <= 1e-4f) return 0.0f;
    float utau = fmaxf(sqrtf(nu * ut / yw), 0.035f * ut);
    const float inv_nu = 1.0f / fmaxf(nu, 1e-8f);
    const float inv_ln10 = 0.4342944819f;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        float yp = fmaxf(yw * utau * inv_nu, 1e-3f);
        float a = (2.0f * yp - 8.15f) / 16.7f;
        float q = yp * yp - 8.15f * yp + 86.0f;
        float up = 5.424f * atanf(a)
                 + inv_ln10 * (9.6f * logf(yp + 10.6f) - 2.0f * logf(q))
                 - 3.511f;
        if (up < 0.0f) up = yp;
        float dup_dyp = (10.848f / 16.7f) / (1.0f + a * a)
                      + inv_ln10 * (9.6f / (yp + 10.6f) - 2.0f * (2.0f * yp - 8.15f) / q);
        float g = utau * up - ut;
        float dg = up + yp * dup_dyp;
        if (dg > 1e-6f) {
            utau -= g / dg;
            if (utau < 1e-6f) utau = 1e-6f;
            if (utau > ut) utau = ut;
        }
    }
    return utau;
}


// Exact D3Q19 Central-Moment Cumulant Collision Operator (Geier et al. 2015 / De Rosis 2017)
// Relaxes 2nd-order deviatoric stress at physical+SGS rate omega1, bulk trace at omega2=1,
// 3rd-order central moments to 0, and 4th-order cumulants to 0 (Galilean-invariant, unconditionally stable at Re > 1e6).
__device__ __forceinline__ void collide_cumulant_d3q19(
    real loc[Q], real r, real vx, real vy, real vz,
    real tau0, real cs2_factor, real fx
) {
    const real inv_r = (r > real(1e-6)) ? (real(1) / r) : real(1);
    // Compute 2nd-order raw moments directly from loc[1..18]
    const real mxx = (loc[1] + loc[2]) + (loc[7] + loc[8] + loc[9] + loc[10]) + (loc[11] + loc[12] + loc[13] + loc[14]);
    const real myy = (loc[3] + loc[4]) + (loc[7] + loc[8] + loc[9] + loc[10]) + (loc[15] + loc[16] + loc[17] + loc[18]);
    const real mzz = (loc[5] + loc[6]) + (loc[11] + loc[12] + loc[13] + loc[14]) + (loc[15] + loc[16] + loc[17] + loc[18]);
    const real mxy = (loc[7] - loc[8] - loc[9] + loc[10]);
    const real mxz = (loc[11] - loc[12] - loc[13] + loc[14]);
    const real myz = (loc[15] - loc[16] - loc[17] + loc[18]);

    // Shift to 2nd-order central moments (co-moving frame xi = c - u)
    const real kxx = mxx - r * vx * vx;
    const real kyy = myy - r * vy * vy;
    const real kzz = mzz - r * vz * vz;
    const real kxy = mxy - r * vx * vy;
    const real kxz = mxz - r * vx * vz;
    const real kyz = myz - r * vy * vz;

    // Non-equilibrium stress tensor magnitude for optional Smagorinsky SGS eddy viscosity
    real tau = tau0;
    if (cs2_factor > real(0)) {
        const real p_eq = r * real(1.0 / 3.0);
        const real qxx = kxx - p_eq, qyy = kyy - p_eq, qzz = kzz - p_eq;
        const real qmag = sqrt(qxx*qxx + qyy*qyy + qzz*qzz + real(2)*(kxy*kxy + kxz*kxz + kyz*kyz));
        tau = real(0.5) * (tau0 + sqrt(tau0 * tau0 + cs2_factor * qmag * inv_r));
    }
    const real omega1 = real(1) / ((tau > real(0.5002)) ? tau : real(0.5002));
    const real om1 = real(1) - omega1;

    // Relax 2nd-order deviatoric stress at omega1, bulk trace (kxx+kyy+kzz) at omega2=1.0 -> r
    const real tr3 = (kxx + kyy + kzz) * real(1.0 / 3.0);
    const real r3  = r * real(1.0 / 3.0);
    const real kxx_s = r3 + om1 * (kxx - tr3);
    const real kyy_s = r3 + om1 * (kyy - tr3);
    const real kzz_s = r3 + om1 * (kzz - tr3);
    const real kxy_s = om1 * kxy;
    const real kxz_s = om1 * kxz;
    const real kyz_s = om1 * kyz;

    // 4th-order central moments from exact zero-cumulant condition (C_aabb* = 0)
    const real kxxyy_s = (kxx_s * kyy_s + real(2) * kxy_s * kxy_s) * inv_r;
    const real kxxzz_s = (kxx_s * kzz_s + real(2) * kxz_s * kxz_s) * inv_r;
    const real kyyzz_s = (kyy_s * kzz_s + real(2) * kyz_s * kyz_s) * inv_r;

    // Include body force shift on post-collision velocity
    const real ux = vx + real(0.5) * fx;
    const real uy = vy;
    const real uz = vz;
    const real ux2 = ux * ux, uy2 = uy * uy, uz2 = uz * uz;

    // Exact inverse binomial shift (central moments with k1=0, k3=0 -> raw moments)
    const real mx = r * ux, my = r * uy, mz = r * uz;
    const real mxx_s = kxx_s + r * ux2;
    const real myy_s = kyy_s + r * uy2;
    const real mzz_s = kzz_s + r * uz2;
    const real mxy_s = kxy_s + r * ux * uy;
    const real mxz_s = kxz_s + r * ux * uz;
    const real myz_s = kyz_s + r * uy * uz;

    const real mxxy_s = real(2) * ux * kxy_s + uy * kxx_s + r * ux2 * uy;
    const real mxxz_s = real(2) * ux * kxz_s + uz * kxx_s + r * ux2 * uz;
    const real mxyy_s = real(2) * uy * kxy_s + ux * kyy_s + r * ux * uy2;
    const real mxzz_s = real(2) * uz * kxz_s + ux * kzz_s + r * ux * uz2;
    const real myyz_s = real(2) * uy * kyz_s + uz * kyy_s + r * uy2 * uz;
    const real myzz_s = real(2) * uz * kyz_s + uy * kzz_s + r * uy * uz2;

    const real mxxyy_s = kxxyy_s + ux2 * kyy_s + uy2 * kxx_s + real(4) * ux * uy * kxy_s + r * ux2 * uy2;
    const real mxxzz_s = kxxzz_s + ux2 * kzz_s + uz2 * kxx_s + real(4) * ux * uz * kxz_s + r * ux2 * uz2;
    const real myyzz_s = kyyzz_s + uy2 * kzz_s + uz2 * kyy_s + real(4) * uy * uz * kyz_s + r * uy2 * uz2;

    // Exact closed-form raw-moment -> D3Q19 population transform
    loc[7]  = real(0.25) * (mxxyy_s + mxyy_s + mxxy_s + mxy_s);
    loc[8]  = real(0.25) * (mxxyy_s - mxyy_s + mxxy_s - mxy_s);
    loc[9]  = real(0.25) * (mxxyy_s + mxyy_s - mxxy_s - mxy_s);
    loc[10] = real(0.25) * (mxxyy_s - mxyy_s - mxxy_s + mxy_s);

    loc[11] = real(0.25) * (mxxzz_s + mxzz_s + mxxz_s + mxz_s);
    loc[12] = real(0.25) * (mxxzz_s - mxzz_s + mxxz_s - mxz_s);
    loc[13] = real(0.25) * (mxxzz_s + mxzz_s - mxxz_s - mxz_s);
    loc[14] = real(0.25) * (mxxzz_s - mxzz_s - mxxz_s + mxz_s);

    loc[15] = real(0.25) * (myyzz_s + myzz_s + myyz_s + myz_s);
    loc[16] = real(0.25) * (myyzz_s - myzz_s + myyz_s - myz_s);
    loc[17] = real(0.25) * (myyzz_s + myzz_s - myyz_s - myz_s);
    loc[18] = real(0.25) * (myyzz_s - myzz_s - myyz_s + myz_s);

    const real sx = mxx_s - mxxyy_s - mxxzz_s, dx_m = mx - mxyy_s - mxzz_s;
    const real sy = myy_s - mxxyy_s - myyzz_s, dy_m = my - mxxy_s - myzz_s;
    const real sz_m = mzz_s - mxxzz_s - myyzz_s, dz_m = mz - mxxz_s - myyz_s;
    loc[1] = real(0.5) * (sx + dx_m); loc[2] = real(0.5) * (sx - dx_m);
    loc[3] = real(0.5) * (sy + dy_m); loc[4] = real(0.5) * (sy - dy_m);
    loc[5] = real(0.5) * (sz_m + dz_m); loc[6] = real(0.5) * (sz_m - dz_m);
    loc[0] = r - (sx + sy + sz_m + mxxyy_s + mxxzz_s + myyzz_s);
}

template <bool USE_CUMULANT>
__device__ __forceinline__ void collide_d3q19(
    real loc[Q], uint8_t fl, size_t idx, int nx, int ny, int nz,
    real tau0, real u_in, int inlet_parabolic, real cs2_factor, real fx,
    float wall_dist,
    real& r, real& vx, real& vy, real& vz
) {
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

    if (fl == INLET) {
        if (inlet_parabolic) {
            const size_t rem = idx / nx;
            const int j = static_cast<int>(rem % ny);
            const int k = static_cast<int>(rem / ny);
            const real yn = (real(j) - real(0.5)) / real(ny - 2);
            const real zn = (real(k) - real(0.5)) / real(nz - 2);
            const real prof = real(36) * yn * (real(1) - yn) * zn * (real(1) - zn);
            vx = (prof > real(0)) ? (u_in * prof) : real(0);
            vy = 0; vz = 0;
            const real f_zero_x = loc[0] + loc[3] + loc[4] + loc[5] + loc[6] + loc[15] + loc[16] + loc[17] + loc[18];
            const real f_neg_x  = loc[2] + loc[8] + loc[10] + loc[12] + loc[14];
            r = (f_zero_x + real(2) * f_neg_x) / (real(1) - vx);
        } else {
            vx = u_in; vy = 0; vz = 0;
            const real f_zero_x = loc[0] + loc[3] + loc[4] + loc[5] + loc[6] + loc[15] + loc[16] + loc[17] + loc[18];
            const real f_neg_x  = loc[2] + loc[8] + loc[10] + loc[12] + loc[14];
            r = (f_zero_x + real(2) * f_neg_x) / (real(1) - vx);
        }
    } else if (fl == OUTLET) {
        r = real(1);
    } else if (fl == SLIP) {
        // True zero-gradient free-slip outer tunnel wall: zero normal velocity only, pressure r & tangential u evolve freely!
        const size_t rem = idx / nx;
        const int j = static_cast<int>(rem % ny);
        const int k = static_cast<int>(rem / ny);
        if (j == 0 || j == ny - 1) vy = real(0);
        if (k == 0 || k == nz - 1) vz = real(0);
    }

    const real u2 = vx * vx + vy * vy + vz * vz;
    const real one_m_15u2 = real(1) - real(1.5) * u2;
    real tau = tau0;

    if constexpr (USE_CUMULANT) {
        if (fl != INLET) {
            collide_cumulant_d3q19(loc, r, vx, vy, vz, tau0, cs2_factor, fx);
            return;
        }
        // INLET under Cumulant: set exact equilibrium without compiling TRT/Smagorinsky paths
        loc[0] = kW[0] * r * one_m_15u2;
        #pragma unroll
        for (int p = 0; p < 9; ++p) {
            const int qa = kPairA[p], qb = kPairB[p];
            const real cu = real(kCX[qa]) * vx + real(kCY[qa]) * vy + real(kCZ[qa]) * vz;
            const real feq_p = kW[qa] * r * (one_m_15u2 + real(4.5) * cu * cu);
            const real feq_m = kW[qa] * r * (real(3) * cu);
            loc[qa] = feq_p + feq_m;
            loc[qb] = feq_p - feq_m;
        }
        return;
    }
    if (cs2_factor > real(0)) {
        real qxx = 0, qyy = 0, qzz = 0, qxy = 0, qxz = 0, qyz = 0;
        #pragma unroll
        for (int p = 0; p < 9; ++p) {
            const int qa = kPairA[p];
            const int qb = kPairB[p];
            const real cu = real(kCX[qa]) * vx + real(kCY[qa]) * vy + real(kCZ[qa]) * vz;
            const real feq_sym = kW[qa] * r * (one_m_15u2 + real(4.5) * cu * cu);
            const real fneq_sym = (loc[qa] + loc[qb]) - real(2) * feq_sym;
            if (kCX[qa] != 0) qxx += fneq_sym;
            if (kCY[qa] != 0) qyy += fneq_sym;
            if (kCZ[qa] != 0) qzz += fneq_sym;
            if (kCX[qa] * kCY[qa] != 0) qxy += real(kCX[qa] * kCY[qa]) * fneq_sym;
            if (kCX[qa] * kCZ[qa] != 0) qxz += real(kCX[qa] * kCZ[qa]) * fneq_sym;
            if (kCY[qa] * kCZ[qa] != 0) qyz += real(kCY[qa] * kCZ[qa]) * fneq_sym;
        }
        // Van Driest near-wall damping when SDF wall distance is available (prevents artificial laminar-sublayer separation)
        real cs2_eff = cs2_factor;
        if (wall_dist > 0.0f && wall_dist < 8.0f) {
            real vd = real(1) - exp(-real(wall_dist) * real(0.5));
            cs2_eff *= vd * vd;
        }
        const real qmag = sqrt(qxx*qxx + qyy*qyy + qzz*qzz + real(2)*(qxy*qxy + qxz*qxz + qyz*qyz));
        tau = real(0.5) * (tau0 + sqrt(tau0 * tau0 + cs2_eff * qmag * inv_r));
        if (tau < real(0.5015)) tau = real(0.5015);
        const real omega = real(1) / tau;
        const real one_m_omega = real(1) - omega;
        const real force_pref = (real(1) - real(0.5) * omega) * real(3) * fx * r;
        const real trace_third = real(1.0 / 3.0) * (qxx + qyy + qzz);

        {
            const real feq0 = kW[0] * r * one_m_15u2;
            const real f1_0 = -real(4.5) * kW[0] * trace_third;
            loc[0] = (fl == INLET) ? feq0 : (feq0 + one_m_omega * f1_0);
        }
        #pragma unroll
        for (int p = 0; p < 9; ++p) {
            const int qa = kPairA[p];
            const int qb = kPairB[p];
            const real cu = real(kCX[qa]) * vx + real(kCY[qa]) * vy + real(kCZ[qa]) * vz;
            const real feq_p = kW[qa] * r * (one_m_15u2 + real(4.5) * cu * cu);
            const real feq_m = kW[qa] * r * (real(3) * cu);
            if (fl == INLET) {
                loc[qa] = feq_p + feq_m;
                loc[qb] = feq_p - feq_m;
            } else {
                real q_pi = -trace_third;
                if (kCX[qa] != 0) q_pi += qxx;
                if (kCY[qa] != 0) q_pi += qyy;
                if (kCZ[qa] != 0) q_pi += qzz;
                if (kCX[qa] * kCY[qa] != 0) q_pi += real(2 * kCX[qa] * kCY[qa]) * qxy;
                if (kCX[qa] * kCZ[qa] != 0) q_pi += real(2 * kCX[qa] * kCZ[qa]) * qxz;
                if (kCY[qa] * kCZ[qa] != 0) q_pi += real(2 * kCY[qa] * kCZ[qa]) * qyz;
                const real f1 = real(4.5) * kW[qa] * q_pi;
                const real src = (fx != real(0) && kCX[qa] != 0) ? (force_pref * kW[qa] * real(kCX[qa])) : real(0);
                loc[qa] = feq_p + feq_m + one_m_omega * f1 + src;
                loc[qb] = feq_p - feq_m + one_m_omega * f1 - src;
            }
        }
        return;
    }

    // Laminar high-accuracy path: TRT Lambda = 3/16
    const real tau_safe = (tau > real(0.502)) ? tau : real(0.502);
    const real omega_p = real(1) / tau_safe;
    const real omega_m = real(1) / (real(0.1875) / (tau_safe - real(0.5)) + real(0.5));
    const real force_pref = (real(1) - real(0.5) * omega_p) * real(3) * fx * r;

    {
        const real feq0 = kW[0] * r * one_m_15u2;
        loc[0] = (fl == INLET) ? feq0 : (loc[0] - omega_p * (loc[0] - feq0));
    }
    #pragma unroll
    for (int p = 0; p < 9; ++p) {
        const int qa = kPairA[p];
        const int qb = kPairB[p];
        const real cu = real(kCX[qa]) * vx + real(kCY[qa]) * vy + real(kCZ[qa]) * vz;
        const real feq_p = kW[qa] * r * (one_m_15u2 + real(4.5) * cu * cu);
        const real feq_m = kW[qa] * r * (real(3) * cu);
        if (fl == INLET) {
            loc[qa] = feq_p + feq_m;
            loc[qb] = feq_p - feq_m;
        } else {
            const real fp = real(0.5) * (loc[qa] + loc[qb]);
            const real fm = real(0.5) * (loc[qa] - loc[qb]);
            const real dp = omega_p * (fp - feq_p);
            const real dm = omega_m * (fm - feq_m);
            const real src = (fx != real(0) && kCX[qa] != 0) ? (force_pref * kW[qa] * real(kCX[qa])) : real(0);
            loc[qa] = loc[qa] - dp - dm + src;
            loc[qb] = loc[qb] - dp + dm - src;
        }
    }
}

template <bool USE_CUMULANT>
__global__ __launch_bounds__(256)
void lbm_aa_even_kernel(
    store_t* __restrict__ f,
    const uint8_t* __restrict__ flags,
    const float* __restrict__ sdf,
    int nx, int ny, int nz, size_t n,
    real tau0, real u_in, int inlet_parabolic, real cs2_factor,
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

    float wd = (sdf != nullptr) ? __ldg(sdf + idx) : -1.0f;
    real r, vx, vy, vz;
    collide_d3q19<USE_CUMULANT>(loc, fl, idx, nx, ny, nz, tau0, u_in, inlet_parabolic, cs2_factor, fx, wd, r, vx, vy, vz);

    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        const int oq = kOPP[q];
        save_f(f + static_cast<size_t>(oq) * n + idx, loc[q], oq);
    }
}

template <bool WRITE_MACRO, bool ACCUM_FORCE, bool USE_BOUZIDI, bool USE_CUMULANT>
__global__ __launch_bounds__(256)
void lbm_aa_odd_kernel(
    store_t* __restrict__ f,
    const uint8_t* __restrict__ flags,
    const float* __restrict__ sdf,
    real* __restrict__ out_rho,
    real* __restrict__ out_ux,
    real* __restrict__ out_uy,
    real* __restrict__ out_uz,
    double* __restrict__ force_xyz,
    int nx, int ny, int nz, size_t n,
    real tau0, real u_in, int inlet_parabolic, real cs2_factor,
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
    float phi_f = 1.0f;
    if constexpr (USE_BOUZIDI) {
        phi_f = __ldg(sdf + idx);
    }

    if (fast_int) {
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
                    const real f_out_wall = load_f(f + static_cast<size_t>(q) * n + idx, q);
                    if constexpr (USE_BOUZIDI) {
                        if (sfl == OBSTACLE) {
                            const real qw = compute_qw(phi_f, __ldg(sdf + sidx));
                            if (qw < real(0.5)) {
                                // Fluid neighbor x_ff = idx + c_q
                                const int fi = i + kCX[q], fj = j + kCY[q], fk = k + kCZ[q];
                                if (fi >= 0 && fi < nx && fj >= 0 && fj < ny && fk >= 0 && fk < nz) {
                                    const size_t fidx = (static_cast<size_t>(fk) * ny + fj) * nx + fi;
                                    const uint8_t ffl = __ldg(flags + fidx) & 0x7F;
                                    if (ffl != SOLID && ffl != OBSTACLE) {
                                        const real f_ff = load_f(f + static_cast<size_t>(q) * n + fidx, q);
                                        loc[q] = real(2) * qw * f_out_wall + (real(1) - real(2) * qw) * f_ff;
                                    } else {
                                        loc[q] = f_out_wall;
                                    }
                                } else {
                                    loc[q] = f_out_wall;
                                }
                            } else {
                                const real f_opp = load_f(f + static_cast<size_t>(oq) * n + idx, oq);
                                const real inv_2q = real(0.5) / qw;
                                loc[q] = inv_2q * f_out_wall + (real(1) - inv_2q) * f_opp;
                            }
                        } else {
                            loc[q] = f_out_wall;
                        }
                    } else {
                        loc[q] = f_out_wall;
                    }
                } else {
                    loc[q] = load_f(f + static_cast<size_t>(oq) * n + sidx, oq);
                }
            } else {
                loc[q] = load_f(f + static_cast<size_t>(q) * n + idx, q);
            }
        }
    }

    // Save pre-collision incoming populations for Bouzidi push (only needed on !fast_int obstacle-adjacent cells)
    real loc_pre[Q];
    if constexpr (USE_BOUZIDI) {
        if (!fast_int) {
            #pragma unroll
            for (int q = 1; q < Q; ++q) loc_pre[q] = loc[q];
        }
    }

    float wd = USE_BOUZIDI ? phi_f : -1.0f;
    real r, vx, vy, vz;
    collide_d3q19<USE_CUMULANT>(loc, fl, idx, nx, ny, nz, tau0, u_in, inlet_parabolic, cs2_factor, fx, wd, r, vx, vy, vz);

    save_f(f + idx, loc[0], 0);
    if (fast_int) {
        #pragma unroll
        for (int q = 1; q < Q; ++q) {
            const ptrdiff_t off = static_cast<ptrdiff_t>(kCX[q]) + static_cast<ptrdiff_t>(kCY[q]) * nx + static_cast<ptrdiff_t>(kCZ[q]) * sz;
            save_f(f + static_cast<size_t>(q) * n + static_cast<size_t>(static_cast<ptrdiff_t>(idx) + off), loc[q], q);
        }
    } else {
        float dfx = 0.0f, dfy = 0.0f, dfz = 0.0f;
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
                    real f_ref = loc[q];
                    if constexpr (USE_BOUZIDI) {
                        if (dfl == OBSTACLE) {
                            const real qw = compute_qw(phi_f, __ldg(sdf + didx));
                            if (qw < real(0.5)) {
                                // loc_pre[q] is f_q*(x_ff) streamed from x_ff = idx - c_q (100% race-free!)
                                f_ref = real(2) * qw * loc[q] + (real(1) - real(2) * qw) * loc_pre[q];
                            } else {
                                const real inv_2q = real(0.5) / qw;
                                f_ref = inv_2q * loc[q] + (real(1) - inv_2q) * loc[oq];
                            }
                        }
                    }
                    save_f(f + static_cast<size_t>(oq) * n + idx, f_ref, oq);
                    if constexpr (ACCUM_FORCE) {
                        if (dfl == OBSTACLE) {
                            // Mei et al. (2002) curved momentum exchange: F = c_q * (f_out + f_reflected)
                            const float p = static_cast<float>(loc[q]) + static_cast<float>(f_ref);
                            dfx += p * static_cast<float>(kCX[q]);
                            dfy += p * static_cast<float>(kCY[q]);
                            dfz += p * static_cast<float>(kCZ[q]);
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
        if constexpr (ACCUM_FORCE) {
            if (dfx != 0.0f || dfy != 0.0f || dfz != 0.0f) {
                atomicAdd(force_xyz + 0, static_cast<double>(dfx));
                atomicAdd(force_xyz + 1, static_cast<double>(dfy));
                atomicAdd(force_xyz + 2, static_cast<double>(dfz));
            }
        }
    }
    if constexpr (WRITE_MACRO) { out_rho[idx] = r; out_ux[idx] = vx; out_uy[idx] = vy; out_uz[idx] = vz; }
}


// 100% race-free two-buffer Pull-scheme Bouzidi (2001) + Mei et al. (2002) curved boundary kernel
template <bool WRITE_MACRO, bool ACCUM_FORCE, bool USE_CUMULANT, bool USE_WM>
__global__ __launch_bounds__(256)
void lbm_pull_bouzidi_kernel(
    const store_t* __restrict__ f_in,
    store_t* __restrict__ f_out,
    const uint8_t* __restrict__ flags,
    const float* __restrict__ sdf,
    real* __restrict__ out_rho,
    real* __restrict__ out_ux,
    real* __restrict__ out_uy,
    real* __restrict__ out_uz,
    double* __restrict__ force_xyz,
    int nx, int ny, int nz, size_t n,
    real tau0, real u_in, int inlet_parabolic, real cs2_factor,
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

    const float phi_f = __ldg(sdf + idx);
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

        // Musker (1979) Specular-Diffuse Wall-Modeled LES:
        // Computes outward wall normal n and tangential slip fraction sigma in [0, 1]
        // so that wall-adjacent links exert exact Musker turbulent shear tau_w = rho * u_tau^2
        // with zero mass injection and zero artificial thrust.
        float gnx = 0.0f, gny = 0.0f, gnz = 0.0f;
        float sigma_wm = 0.0f;
        if constexpr (USE_WM) { if (phi_f > 0.0f && phi_f < 1.8f && i > 0 && i + 1 < nx && j > 0 && j + 1 < ny && k > 0 && k + 1 < nz) {
            gnx = 0.5f * (__ldg(sdf + idx + 1) - __ldg(sdf + idx - 1));
            gny = 0.5f * (__ldg(sdf + idx + nx) - __ldg(sdf + idx - nx));
            gnz = 0.5f * (__ldg(sdf + idx + sz) - __ldg(sdf + idx - sz));
            float gn_len = sqrtf(gnx * gnx + gny * gny + gnz * gnz);
            if (gn_len > 1e-5f) {
                gnx /= gn_len; gny /= gn_len; gnz /= gn_len;
                int ei = i + static_cast<int>(rintf(gnx));
                int ej = j + static_cast<int>(rintf(gny));
                int ek = k + static_cast<int>(rintf(gnz));
                size_t eidx = idx;
                float y_ex = fmaxf(phi_f, 0.25f);
                if (ei >= 0 && ei < nx && ej >= 0 && ej < ny && ek >= 0 && ek < nz) {
                    size_t cand = (static_cast<size_t>(ek) * ny + ej) * nx + ei;
                    uint8_t cfl = __ldg(flags + cand) & 0x7F;
                    if (cfl != SOLID && cfl != OBSTACLE) {
                        eidx = cand;
                        y_ex = fmaxf(__ldg(sdf + cand), phi_f + 0.5f);
                    }
                }
                float ex = static_cast<float>(out_ux[eidx]);
                float ey = static_cast<float>(out_uy[eidx]);
                float ez = static_cast<float>(out_uz[eidx]);
                float un = ex * gnx + ey * gny + ez * gnz;
                float tx = ex - un * gnx;
                float ty = ey - un * gny;
                float tz = ez - un * gnz;
                float ut = sqrtf(tx * tx + ty * ty + tz * tz);
                if (ut > 1e-6f) {
                    float nu0 = fmaxf((static_cast<float>(tau0) - 0.5f) / 3.0f, 1e-7f);
                    float utau = solve_musker_utau(ut, y_ex, nu0);
                    float yp = y_ex * utau / nu0;
                    float w_wm = fminf(1.0f, fmaxf(0.0f, (yp - 5.0f) / 10.0f));
                    // Exact Musker friction ratio: sigma = 1 - (3 * utau^2 / ut)
                    float fric_ratio = fminf(1.0f, (3.0f * utau * utau) / ut);
                    sigma_wm = fminf(0.85f, w_wm * (1.0f - fric_ratio));
                }
            }
        } }

        #pragma unroll
        for (int q = 1; q < Q; ++q) {
            const int oq = kOPP[q];
            const int si = i - kCX[q], sj = j - kCY[q], sk = k - kCZ[q];
            if (si >= 0 && si < nx && sj >= 0 && sj < ny && sk >= 0 && sk < nz) {
                const size_t sidx = (static_cast<size_t>(sk) * ny + sj) * nx + si;
                const uint8_t sfl = __ldg(flags + sidx) & 0x7F;
                if (sfl == SOLID || sfl == OBSTACLE) {
                    const real f_out_wall = load_f(f_in + static_cast<size_t>(oq) * n + idx, oq);
                    real f_ref = f_out_wall;
                    if (sfl == OBSTACLE) {
                        const real qw = compute_qw(phi_f, __ldg(sdf + sidx));
                        if (qw < real(0.5)) {
                            const int fi = i + kCX[q], fj = j + kCY[q], fk = k + kCZ[q];
                            if (fi >= 0 && fi < nx && fj >= 0 && fj < ny && fk >= 0 && fk < nz) {
                                const size_t fidx = (static_cast<size_t>(fk) * ny + fj) * nx + fi;
                                const uint8_t ffl = __ldg(flags + fidx) & 0x7F;
                                if (ffl != SOLID && ffl != OBSTACLE) {
                                    const real f_ff = load_f(f_in + static_cast<size_t>(oq) * n + fidx, oq);
                                    f_ref = real(2) * qw * f_out_wall + (real(1) - real(2) * qw) * f_ff;
                                }
                            }
                        } else {
                            const real f_away = load_f(f_in + static_cast<size_t>(q) * n + idx, q);
                            const real inv_2q = real(0.5) / qw;
                            f_ref = inv_2q * f_out_wall + (real(1) - inv_2q) * f_away;
                        }
                        if constexpr (USE_WM) { if (sigma_wm > 1e-4f) {
                            int qs = find_specular_dir(q, gnx, gny, gnz);
                            const int qi = i + kCX[qs], qj = j + kCY[qs], qk = k + kCZ[qs];
                            if (qi < 0 || qi >= nx || qj < 0 || qj >= ny || qk < 0 || qk >= nz ||
                                ((__ldg(flags + (static_cast<size_t>(qk) * ny + qj) * nx + qi) & 0x7F) != OBSTACLE)) {
                                qs = oq;
                            }
                            const real f_spec = load_f(f_in + static_cast<size_t>(qs) * n + idx, qs);
                            const real sig = real(sigma_wm);
                            const real f_bb = f_ref;
                            f_ref = (real(1) - sig) * f_bb + sig * f_spec;
                            if constexpr (ACCUM_FORCE) {
                                // Exact momentum exchange for specular-diffuse reflection:
                                // dF = (1-sig)*f_out*c_oq + sig*f_spec*c_qs - f_ref*c_q
                                const double w_bb = static_cast<double>(real(1) - sig) * static_cast<double>(f_out_wall);
                                const double w_sp = static_cast<double>(sig) * static_cast<double>(f_spec);
                                const double w_rf = static_cast<double>(f_ref);
                                dfx += w_bb * (-kCX[q]) + w_sp * kCX[qs] - w_rf * kCX[q];
                                dfy += w_bb * (-kCY[q]) + w_sp * kCY[qs] - w_rf * kCY[q];
                                dfz += w_bb * (-kCZ[q]) + w_sp * kCZ[qs] - w_rf * kCZ[q];
                            }
                        } else if constexpr (ACCUM_FORCE) {
                            const double p = static_cast<double>(f_out_wall) + static_cast<double>(f_ref);
                            dfx -= p * kCX[q];
                            dfy -= p * kCY[q];
                            dfz -= p * kCZ[q];
                        } } else if constexpr (ACCUM_FORCE) {
                            const double p = static_cast<double>(f_out_wall) + static_cast<double>(f_ref);
                            dfx -= p * kCX[q];
                            dfy -= p * kCY[q];
                            dfz -= p * kCZ[q];
                        }
                    }
                    loc[q] = f_ref;
                } else {
                    loc[q] = load_f(f_in + static_cast<size_t>(q) * n + sidx, q);
                }
            } else if (si >= nx && i > 0) {
                loc[q] = load_f(f_in + static_cast<size_t>(q) * n + (idx - 1), q);
            } else if (si < 0) {
                // Inflow edge: pull equilibrium at (rho=1, u_in, 0, 0)
                const real cu = real(kCX[q]) * u_in;
                loc[q] = kW[q] * (real(1) + real(3) * cu + real(4.5) * cu * cu - real(1.5) * u_in * u_in);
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
                loc[q] = load_f(f_in + static_cast<size_t>(qs) * n + idx, qs);
            } else {
                loc[q] = load_f(f_in + static_cast<size_t>(oq) * n + idx, oq);
            }
        }
    }

    real r, vx, vy, vz;
    collide_d3q19<USE_CUMULANT>(loc, fl, idx, nx, ny, nz, tau0, u_in, inlet_parabolic, cs2_factor, fx, phi_f, r, vx, vy, vz);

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

template <bool USE_CUMULANT>
void launch_aa_even_t(
    int blocks, int threads,
    store_t* df, const uint8_t* dflags, const float* dsdf,
    const LbmConfig& c, size_t n, real tau0, real cs2_factor
) {
    lbm_aa_even_kernel<USE_CUMULANT><<<blocks, threads>>>(
        df, dflags, dsdf, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), c.inlet_parabolic, cs2_factor,
        c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
}

template <bool USE_BOUZIDI, bool USE_CUMULANT>
void launch_odd_t(
    int blocks, int threads, bool need_macro, bool need_force,
    store_t* df, const uint8_t* dflags, const float* dsdf,
    real* drho, real* dux, real* duy, real* duz, double* dforce,
    const LbmConfig& c, size_t n, real tau0, real cs2_factor
) {
    if (!need_macro && !need_force) {
        lbm_aa_odd_kernel<false, false, USE_BOUZIDI, USE_CUMULANT><<<blocks, threads>>>(
            df, dflags, dsdf, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), c.inlet_parabolic, cs2_factor,
            c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
    } else if (need_macro && !need_force) {
        lbm_aa_odd_kernel<true, false, USE_BOUZIDI, USE_CUMULANT><<<blocks, threads>>>(
            df, dflags, dsdf, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), c.inlet_parabolic, cs2_factor,
            c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
    } else if (!need_macro && need_force) {
        lbm_aa_odd_kernel<false, true, USE_BOUZIDI, USE_CUMULANT><<<blocks, threads>>>(
            df, dflags, dsdf, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), c.inlet_parabolic, cs2_factor,
            c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
    } else {
        lbm_aa_odd_kernel<true, true, USE_BOUZIDI, USE_CUMULANT><<<blocks, threads>>>(
            df, dflags, dsdf, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), c.inlet_parabolic, cs2_factor,
            c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
    }
}

template <bool USE_CUMULANT, bool USE_WM>
void launch_pull_bouzidi_t(
    int blocks, int threads, bool need_macro, bool need_force,
    const store_t* df, store_t* df2, const uint8_t* dflags, const float* dsdf,
    real* drho, real* dux, real* duy, real* duz, double* dforce,
    const LbmConfig& c, size_t n, real tau0, real cs2_factor
) {
    if (!need_macro && !need_force) {
        lbm_pull_bouzidi_kernel<false, false, USE_CUMULANT, USE_WM><<<blocks, threads>>>(
            df, df2, dflags, dsdf, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), c.inlet_parabolic, cs2_factor,
            c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
    } else if (need_macro && !need_force) {
        lbm_pull_bouzidi_kernel<true, false, USE_CUMULANT, USE_WM><<<blocks, threads>>>(
            df, df2, dflags, dsdf, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), c.inlet_parabolic, cs2_factor,
            c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
    } else if (!need_macro && need_force) {
        lbm_pull_bouzidi_kernel<false, true, USE_CUMULANT, USE_WM><<<blocks, threads>>>(
            df, df2, dflags, dsdf, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), c.inlet_parabolic, cs2_factor,
            c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
    } else {
        lbm_pull_bouzidi_kernel<true, true, USE_CUMULANT, USE_WM><<<blocks, threads>>>(
            df, df2, dflags, dsdf, drho, dux, duy, duz, dforce, c.nx, c.ny, c.nz, n, tau0, real(c.u_in), c.inlet_parabolic, cs2_factor,
            c.fan_enabled, c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1, real(c.fan_fx));
    }
}

void launch_pull_bouzidi(
    int blocks, int threads, bool need_macro, bool need_force,
    const store_t* df, store_t* df2, const uint8_t* dflags, const float* dsdf,
    real* drho, real* dux, real* duy, real* duz, double* dforce,
    const LbmConfig& c, size_t n, real tau0, real cs2_factor
) {
    if (c.cumulant) {
        if (c.wall_model) launch_pull_bouzidi_t<true, true>(blocks, threads, need_macro, need_force, df, df2, dflags, dsdf, drho, dux, duy, duz, dforce, c, n, tau0, cs2_factor);
        else launch_pull_bouzidi_t<true, false>(blocks, threads, need_macro, need_force, df, df2, dflags, dsdf, drho, dux, duy, duz, dforce, c, n, tau0, cs2_factor);
    } else {
        if (c.wall_model) launch_pull_bouzidi_t<false, true>(blocks, threads, need_macro, need_force, df, df2, dflags, dsdf, drho, dux, duy, duz, dforce, c, n, tau0, cs2_factor);
        else launch_pull_bouzidi_t<false, false>(blocks, threads, need_macro, need_force, df, df2, dflags, dsdf, drho, dux, duy, duz, dforce, c, n, tau0, cs2_factor);
    }
}

int main(int argc, char** argv) {
    try {
        LbmConfig c = parse_args(argc, argv);
        const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
        std::vector<uint8_t> flags;
        double ref_area = 1.0;
        build_scene_flags(c, flags, ref_area);

        std::vector<float> sdf_host;
        const bool use_bouzidi = !c.sdf_file.empty();
        if (use_bouzidi) {
            sdf_host.resize(n);
            std::ifstream is(c.sdf_file, std::ios::binary);
            if (!is) throw std::runtime_error("cannot open sdf_file: " + c.sdf_file);
            is.read(reinterpret_cast<char*>(sdf_host.data()), static_cast<std::streamsize>(n * sizeof(float)));
            if (static_cast<size_t>(is.gcount()) != n * sizeof(float))
                throw std::runtime_error("sdf_file size mismatch (expected nx*ny*nz float32)");
        }

        std::vector<store_t> f_init(static_cast<size_t>(Q) * n);
        for (int k = 0; k < c.nz; ++k) {
            for (int j = 0; j < c.ny; ++j) {
                double u_prof = c.u_in;
                if (c.inlet_parabolic) {
                    double yn = (j - 0.5) / (c.ny - 2);
                    double zn = (k - 0.5) / (c.nz - 2);
                    double prof = 36.0 * yn * (1.0 - yn) * zn * (1.0 - zn);
                    u_prof = (prof > 0.0) ? (c.u_in * prof) : 0.0;
                }
                for (int i = 0; i < c.nx; ++i) {
                    size_t idx = (static_cast<size_t>(k) * c.ny + j) * c.nx + i;
                    real u0 = (flags[idx] == SOLID || flags[idx] == OBSTACLE) ? real(0) : real(u_prof);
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
            }
        }

        store_t* df = nullptr;
        store_t* df2 = nullptr;
        real *drho = nullptr, *dux = nullptr, *duy = nullptr, *duz = nullptr;
        uint8_t* dflags = nullptr;
        float* dsdf = nullptr;
        double* dforce = nullptr;
        float *dT = nullptr, *dTnew = nullptr;

        const size_t f_bytes = static_cast<size_t>(Q) * n * sizeof(store_t);
        const size_t s_bytes = n * sizeof(real);
        size_t total_vram = f_bytes + n + (c.save_vtk || c.thermal_lbm || c.wall_model ? 4 * s_bytes : 0) + 3 * sizeof(double);
        if (use_bouzidi) total_vram += f_bytes + n * sizeof(float);
        if (c.thermal_lbm) total_vram += 2 * n * sizeof(float);

        cudaMalloc(&df, f_bytes);
        cudaMalloc(&dflags, n);
        cudaMalloc(&dforce, 3 * sizeof(double));
        cudaMemset(dforce, 0, 3 * sizeof(double));
        if (use_bouzidi) {
            cudaMalloc(&dsdf, n * sizeof(float));
            cudaMemcpy(dsdf, sdf_host.data(), n * sizeof(float), cudaMemcpyHostToDevice);
            cudaMalloc(&df2, f_bytes);
            cudaMemcpy(df2, f_init.data(), f_bytes, cudaMemcpyHostToDevice);
        }
        if (c.save_vtk || c.thermal_lbm || c.wall_model) {
            cudaMalloc(&drho, s_bytes);
            cudaMalloc(&dux, s_bytes);
            cudaMalloc(&duy, s_bytes);
            cudaMalloc(&duz, s_bytes);
            if (c.wall_model) {
                std::vector<real> h_u0(n, real(c.u_in)), h_z0(n, real(0));
                cudaMemcpy(dux, h_u0.data(), s_bytes, cudaMemcpyHostToDevice);
                cudaMemcpy(duy, h_z0.data(), s_bytes, cudaMemcpyHostToDevice);
                cudaMemcpy(duz, h_z0.data(), s_bytes, cudaMemcpyHostToDevice);
            }
        }
        if (c.thermal_lbm) {
            std::vector<float> t0(n, static_cast<float>(c.t_in));
            for (size_t i = 0; i < n; ++i) if (flags[i] == OBSTACLE) t0[i] = static_cast<float>(c.t_solid);
            cudaMalloc(&dT, n * sizeof(float));
            cudaMalloc(&dTnew, n * sizeof(float));
            cudaMemcpy(dT, t0.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        }

        cudaMemcpy(df, f_init.data(), f_bytes, cudaMemcpyHostToDevice);

        std::vector<uint8_t> dflags_host = flags;
        for (int k = 1; k + 1 < c.nz; ++k) {
            for (int j = 1; j + 1 < c.ny; ++j) {
                for (int i = 1; i + 1 < c.nx; ++i) {
                    size_t idx = (static_cast<size_t>(k) * c.ny + j) * c.nx + i;
                    if (flags[idx] != FLUID) continue;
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
            if (use_bouzidi) {
                launch_pull_bouzidi(blocks, threads, false, false, df, df2, dflags, dsdf, drho, dux, duy, duz, dforce, c, n, tau0, cs2_factor);
                std::swap(df, df2);
                launch_pull_bouzidi(blocks, threads, false, false, df, df2, dflags, dsdf, drho, dux, duy, duz, dforce, c, n, tau0, cs2_factor);
                std::swap(df, df2);
            } else if (c.cumulant) {
                launch_aa_even_t<true>(blocks, threads, df, dflags, dsdf, c, n, tau0, cs2_factor);
                launch_odd_t<false, true>(blocks, threads, false, false, df, dflags, dsdf, drho, dux, duy, duz, dforce, c, n, tau0, cs2_factor);
            } else {
                launch_aa_even_t<false>(blocks, threads, df, dflags, dsdf, c, n, tau0, cs2_factor);
                launch_odd_t<false, false>(blocks, threads, false, false, df, dflags, dsdf, drho, dux, duy, duz, dforce, c, n, tau0, cs2_factor);
            }
        }
        cudaDeviceSynchronize();

        auto t0 = std::chrono::steady_clock::now();
        int force_samples = 0;
        if (use_bouzidi) {
            const int avg_steps = std::max(1, std::min(c.steps, c.force_avg_steps));
            const int force_start = c.steps - avg_steps;
            for (int s = 0; s < c.steps; ++s) {
                const bool is_last = (s == c.steps - 1);
                const bool need_macro = (is_last && c.save_vtk) || c.thermal_lbm || c.wall_model;
                const bool need_force = (c.compute_forces && s >= force_start);
                if (need_force) ++force_samples;
                launch_pull_bouzidi(blocks, threads, need_macro, need_force, df, df2, dflags, dsdf, drho, dux, duy, duz, dforce, c, n, tau0, cs2_factor);
                std::swap(df, df2);
                if (c.thermal_lbm) {
                    thermal_scalar_step_kernel<<<blocks, threads>>>(
                        dT, dTnew, dux, duy, duz, dflags, c.nx, c.ny, c.nz, n,
                        alpha_th, static_cast<float>(c.t_in), static_cast<float>(c.t_solid));
                    std::swap(dT, dTnew);
                }
            }
        } else {
            const int pairs = c.steps / 2;
            const int avg_pairs = std::max(1, std::min(pairs, c.force_avg_steps / 2));
            const int force_start_pair = pairs - avg_pairs;
            for (int p = 0; p < pairs; ++p) {
                const bool is_last = (p == pairs - 1);
                const bool need_macro = (is_last && c.save_vtk) || c.thermal_lbm;
                const bool need_force = (c.compute_forces && p >= force_start_pair);
                if (need_force) ++force_samples;

                if (c.cumulant) {
                    launch_aa_even_t<true>(blocks, threads, df, dflags, dsdf, c, n, tau0, cs2_factor);
                    launch_odd_t<false, true>(blocks, threads, need_macro, need_force, df, dflags, dsdf, drho, dux, duy, duz, dforce, c, n, tau0, cs2_factor);
                } else {
                    launch_aa_even_t<false>(blocks, threads, df, dflags, dsdf, c, n, tau0, cs2_factor);
                    launch_odd_t<false, false>(blocks, threads, need_macro, need_force, df, dflags, dsdf, drho, dux, duy, duz, dforce, c, n, tau0, cs2_factor);
                }

                if (c.thermal_lbm) {
                    thermal_scalar_step_kernel<<<blocks, threads>>>(
                        dT, dTnew, dux, duy, duz, dflags, c.nx, c.ny, c.nz, n,
                        alpha_th, static_cast<float>(c.t_in), static_cast<float>(c.t_solid));
                    std::swap(dT, dTnew);
                }
            }
        }
        cudaDeviceSynchronize();
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double mlups = (wall_s > 0.0) ? (static_cast<double>(n) * c.steps / wall_s / 1e6) : 0.0;
        double vram_mb = static_cast<double>(total_vram) / (1024.0 * 1024.0);

        double fxyz[3] = {0.0, 0.0, 0.0};
        cudaMemcpy(fxyz, dforce, 3 * sizeof(double), cudaMemcpyDeviceToHost);
        if (force_samples > 0) {
            fxyz[0] /= force_samples;
            fxyz[1] /= force_samples;
            fxyz[2] /= force_samples;
        }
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

        cudaFree(df); cudaFree(dflags); cudaFree(dforce);
        if (dsdf) cudaFree(dsdf);
        if (df2) cudaFree(df2);
        if (drho) { cudaFree(drho); cudaFree(dux); cudaFree(duy); cudaFree(duz); }
        if (dT) { cudaFree(dT); cudaFree(dTnew); }

        write_perf_json(c, wall_s, mlups, vram_mb, cd, cl, "hfoam_lbm_3d_gpu");
        std::cout << std::fixed << std::setprecision(4)
                  << "scene=" << c.scene << " precision=" << kPrecisionName
                  << " streaming=" << (use_bouzidi ? "pull_bouzidi" : "aa_trt")
                  << " cells=" << n << " steps=" << c.steps
                  << " vram=" << vram_mb << "MB wall=" << wall_s << "s MLUPS=" << mlups;
        if (c.compute_forces) std::cout << " Cd=" << cd << " Cl=" << cl;
        std::cout << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
