#include "lbm_d3q19.hpp"
#include <chrono>
#include <cuda_runtime.h>

using namespace hfoam::lbm;

// Pull-scheme + 1D warp-coalesced (256 threads/block along X) + __ldg read-only cache
// Every global write f_next[q * n + idx] is 100% coalesced across all 32 warp lanes.

__constant__ int d_CX[Q]  = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
__constant__ int d_CY[Q]  = {0, 0, 0, 1,-1, 0, 0, 1, 1,-1,-1, 0, 0, 0, 0, 1,-1, 1,-1};
__constant__ int d_CZ[Q]  = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1, 1,-1,-1, 1, 1,-1,-1};
__constant__ int d_OPP[Q] = {0, 2, 1, 4, 3, 6, 5,10, 9, 8, 7,14,13,12,11,18,17,16,15};
__constant__ real d_W[Q]  = {
    real(1.0/3.0),
    real(1.0/18.0), real(1.0/18.0), real(1.0/18.0), real(1.0/18.0), real(1.0/18.0), real(1.0/18.0),
    real(1.0/36.0), real(1.0/36.0), real(1.0/36.0), real(1.0/36.0), real(1.0/36.0), real(1.0/36.0),
    real(1.0/36.0), real(1.0/36.0), real(1.0/36.0), real(1.0/36.0), real(1.0/36.0), real(1.0/36.0)
};

__global__ __launch_bounds__(256)
void lbm_pull_collide_kernel(
    const real* __restrict__ f_in,
    real* __restrict__ f_out,
    const uint8_t* __restrict__ flags,
    real* __restrict__ out_rho,
    real* __restrict__ out_ux,
    real* __restrict__ out_uy,
    real* __restrict__ out_uz,
    int nx, int ny, int nz, size_t n,
    real tau0, real u_in, real cs2_factor, int write_macro
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const int i = static_cast<int>(idx % nx);
    const size_t rem = idx / nx;
    const int j = static_cast<int>(rem % ny);
    const int k = static_cast<int>(rem / ny);
    const uint8_t fl = __ldg(flags + idx);

    if (fl == SOLID) {
        if (write_macro) { out_rho[idx] = real(1); out_ux[idx] = 0; out_uy[idx] = 0; out_uz[idx] = 0; }
        return;
    }

    // 1. Pull streaming from upstream neighbors (half-way bounce-back on SOLID neighbors)
    real loc[Q];
    real r = 0, vx = 0, vy = 0, vz = 0;
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        int si = i - d_CX[q];
        int sj = j - d_CY[q];
        int sk = k - d_CZ[q];
        real fq;
        if (si >= 0 && si < nx && sj >= 0 && sj < ny && sk >= 0 && sk < nz) {
            size_t sidx = (static_cast<size_t>(sk) * ny + sj) * nx + si;
            if (__ldg(flags + sidx) == SOLID) {
                fq = __ldg(f_in + static_cast<size_t>(d_OPP[q]) * n + idx);
            } else {
                fq = __ldg(f_in + static_cast<size_t>(q) * n + sidx);
            }
        } else {
            fq = __ldg(f_in + static_cast<size_t>(d_OPP[q]) * n + idx);
        }
        loc[q] = fq;
        r += fq;
        vx += real(d_CX[q]) * fq;
        vy += real(d_CY[q]) * fq;
        vz += real(d_CZ[q]) * fq;
    }

    real inv_r = (r > real(1e-6)) ? (real(1) / r) : real(1);
    vx *= inv_r; vy *= inv_r; vz *= inv_r;

    if (fl == INLET) { r = real(1); vx = u_in; vy = 0; vz = 0; }
    else if (fl == OUTLET) { r = real(1); }

    const real u2 = vx * vx + vy * vy + vz * vz;
    real tau = tau0;
    if (cs2_factor > real(0)) {
        real qxx = 0, qyy = 0, qzz = 0, qxy = 0, qxz = 0, qyz = 0;
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
            real cu = real(d_CX[q]) * vx + real(d_CY[q]) * vy + real(d_CZ[q]) * vz;
            real feq = d_W[q] * r * (real(1) + real(3) * cu + real(4.5) * cu * cu - real(1.5) * u2);
            real fneq = loc[q] - feq;
            qxx += real(d_CX[q] * d_CX[q]) * fneq;
            qyy += real(d_CY[q] * d_CY[q]) * fneq;
            qzz += real(d_CZ[q] * d_CZ[q]) * fneq;
            qxy += real(d_CX[q] * d_CY[q]) * fneq;
            qxz += real(d_CX[q] * d_CZ[q]) * fneq;
            qyz += real(d_CY[q] * d_CZ[q]) * fneq;
        }
        real qmag = sqrt(qxx*qxx + qyy*qyy + qzz*qzz + real(2)*(qxy*qxy + qxz*qxz + qyz*qyz));
        tau = real(0.5) * (tau0 + sqrt(tau0 * tau0 + cs2_factor * qmag * inv_r));
    }
    const real inv_tau = real(1) / tau;

    // 2. Collide and perform 100% warp-coalesced writes to f_out[q * n + idx]
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        real cu = real(d_CX[q]) * vx + real(d_CY[q]) * vy + real(d_CZ[q]) * vz;
        real feq = d_W[q] * r * (real(1) + real(3) * cu + real(4.5) * cu * cu - real(1.5) * u2);
        f_out[static_cast<size_t>(q) * n + idx] = (fl == INLET) ? feq : (loc[q] - inv_tau * (loc[q] - feq));
    }

    if (write_macro) { out_rho[idx] = r; out_ux[idx] = vx; out_uy[idx] = vy; out_uz[idx] = vz; }
}

int main(int argc, char** argv) {
    try {
        LbmConfig c = parse_args(argc, argv);
        const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
        std::vector<uint8_t> flags;
        build_scene_flags(c, flags);

        std::vector<real> f_init(static_cast<size_t>(Q) * n);
        for (size_t idx = 0; idx < n; ++idx) {
            real u0 = (flags[idx] == SOLID) ? real(0) : real(c.u_in);
            real u2 = u0 * u0;
            for (int q = 0; q < Q; ++q) {
                real cu = real(CX[q]) * u0;
                f_init[static_cast<size_t>(q) * n + idx] = real(W[q]) * (real(1) + real(3) * cu + real(4.5) * cu * cu - real(1.5) * u2);
            }
        }

        real *df = nullptr, *df_next = nullptr;
        real *drho = nullptr, *dux = nullptr, *duy = nullptr, *duz = nullptr;
        uint8_t *dflags = nullptr;
        const size_t f_bytes = static_cast<size_t>(Q) * n * sizeof(real);
        const size_t s_bytes = n * sizeof(real);
        cudaMalloc(&df, f_bytes);
        cudaMalloc(&df_next, f_bytes);
        cudaMalloc(&dflags, n);
        cudaMalloc(&drho, s_bytes);
        cudaMalloc(&dux, s_bytes);
        cudaMalloc(&duy, s_bytes);
        cudaMalloc(&duz, s_bytes);

        cudaMemcpy(df, f_init.data(), f_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dflags, flags.data(), n, cudaMemcpyHostToDevice);

        const int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);
        const real tau0 = real(3.0 * c.nu + 0.5);
        const real cs2_factor = real(18.0 * c.cs_les * c.cs_les);

        // Warmup 5 steps before timing
        for (int w = 0; w < 5; ++w) {
            lbm_pull_collide_kernel<<<blocks, threads>>>(
                df, df_next, dflags, drho, dux, duy, duz,
                c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor, 0);
            std::swap(df, df_next);
        }
        cudaDeviceSynchronize();

        auto t0 = std::chrono::steady_clock::now();
        for (int step = 0; step < c.steps; ++step) {
            lbm_pull_collide_kernel<<<blocks, threads>>>(
                df, df_next, dflags, drho, dux, duy, duz,
                c.nx, c.ny, c.nz, n, tau0, real(c.u_in), cs2_factor,
                (step == c.steps - 1 && c.save_vtk) ? 1 : 0);
            std::swap(df, df_next);
        }
        cudaDeviceSynchronize();
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double mlups = (wall_s > 0.0) ? (static_cast<double>(n) * c.steps / wall_s / 1e6) : 0.0;

        if (c.save_vtk) {
            std::vector<real> rho(n), ux(n), uy(n), uz(n);
            cudaMemcpy(rho.data(), drho, s_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(ux.data(), dux, s_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(uy.data(), duy, s_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(uz.data(), duz, s_bytes, cudaMemcpyDeviceToHost);
            write_vtk(c, rho, ux, uy, uz, flags, c.out_prefix + ".vtk");
        }

        cudaFree(df); cudaFree(df_next); cudaFree(dflags);
        cudaFree(drho); cudaFree(dux); cudaFree(duy); cudaFree(duz);

        write_perf_json(c, wall_s, mlups, "hfoam_lbm_3d_gpu");
        std::cout << "scene=" << c.scene << " precision=" << kPrecisionName
                  << " cells=" << n << " steps=" << c.steps
                  << " wall=" << wall_s << "s MLUPS=" << mlups << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
