#include "thermal_3d.hpp"
#include <chrono>
#include <cuda_runtime.h>

using namespace hfoam::thermal;

struct DevBc {
    int type;
    double value;
    double t_inf;
};

__device__ __forceinline__ double harmonic_k_dev(double k1, double k2) {
    return (k1 + k2 > 0.0) ? (2.0 * k1 * k2 / (k1 + k2)) : 0.0;
}

__device__ __forceinline__ void add_bc_dev(DevBc bc, double area, double g_half, double& diag, double& rhs) {
    if (bc.type == 1) {
        diag += 2.0 * g_half;
        rhs += 2.0 * g_half * bc.value;
    } else if (bc.type == 2) {
        rhs += bc.value * area;
    } else if (bc.type == 3) {
        double coeff = 1.0 / (1.0 / (2.0 * g_half) + 1.0 / (bc.value * area));
        diag += coeff;
        rhs += coeff * bc.t_inf;
    }
}

__global__ void thermal_rb_sor_kernel(
    double* __restrict__ T,
    const double* __restrict__ k_field,
    const double* __restrict__ qvol,
    int nx, int ny, int nz,
    double dx, double dy, double dz,
    double omega, int color,
    DevBc bc0, DevBc bc1, DevBc bc2, DevBc bc3, DevBc bc4, DevBc bc5
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    if (((i + j + k) & 1) != color) return;

    const size_t stride_z = static_cast<size_t>(nx) * ny;
    const size_t idx = static_cast<size_t>(k) * stride_z + static_cast<size_t>(j) * nx + i;
    const double kc = k_field[idx];
    const double dV = dx * dy * dz;
    double diag = 0.0, rhs = qvol[idx] * dV;

    if (i > 0) { double g = harmonic_k_dev(kc, k_field[idx - 1]) * (dy * dz) / dx; diag += g; rhs += g * T[idx - 1]; }
    else add_bc_dev(bc0, dy * dz, kc * (dy * dz) / dx, diag, rhs);
    if (i + 1 < nx) { double g = harmonic_k_dev(kc, k_field[idx + 1]) * (dy * dz) / dx; diag += g; rhs += g * T[idx + 1]; }
    else add_bc_dev(bc1, dy * dz, kc * (dy * dz) / dx, diag, rhs);

    if (j > 0) { double g = harmonic_k_dev(kc, k_field[idx - nx]) * (dx * dz) / dy; diag += g; rhs += g * T[idx - nx]; }
    else add_bc_dev(bc2, dx * dz, kc * (dx * dz) / dy, diag, rhs);
    if (j + 1 < ny) { double g = harmonic_k_dev(kc, k_field[idx + nx]) * (dx * dz) / dy; diag += g; rhs += g * T[idx + nx]; }
    else add_bc_dev(bc3, dx * dz, kc * (dx * dz) / dy, diag, rhs);

    if (k > 0) { double g = harmonic_k_dev(kc, k_field[idx - stride_z]) * (dx * dy) / dz; diag += g; rhs += g * T[idx - stride_z]; }
    else add_bc_dev(bc4, dx * dy, kc * (dx * dy) / dz, diag, rhs);
    if (k + 1 < nz) { double g = harmonic_k_dev(kc, k_field[idx + stride_z]) * (dx * dy) / dz; diag += g; rhs += g * T[idx + stride_z]; }
    else add_bc_dev(bc5, dx * dy, kc * (dx * dy) / dz, diag, rhs);

    double gs = rhs / diag;
    T[idx] = (1.0 - omega) * T[idx] + omega * gs;
}

__global__ void thermal_transient_kernel(
    const double* __restrict__ T,
    double* __restrict__ Tnew,
    const double* __restrict__ k_field,
    const double* __restrict__ rhocp,
    const double* __restrict__ qvol,
    int nx, int ny, int nz,
    double dx, double dy, double dz, double dt,
    DevBc bc0, DevBc bc1, DevBc bc2, DevBc bc3, DevBc bc4, DevBc bc5
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    const size_t stride_z = static_cast<size_t>(nx) * ny;
    const size_t idx = static_cast<size_t>(k) * stride_z + static_cast<size_t>(j) * nx + i;
    const double kc = k_field[idx];
    const double dV = dx * dy * dz;
    const double cap = rhocp[idx] * dV / dt;
    double diag = cap, rhs = cap * T[idx] + qvol[idx] * dV;

    if (i > 0) { double g = harmonic_k_dev(kc, k_field[idx - 1]) * (dy * dz) / dx; diag += g; rhs += g * T[idx - 1]; }
    else add_bc_dev(bc0, dy * dz, kc * (dy * dz) / dx, diag, rhs);
    if (i + 1 < nx) { double g = harmonic_k_dev(kc, k_field[idx + 1]) * (dy * dz) / dx; diag += g; rhs += g * T[idx + 1]; }
    else add_bc_dev(bc1, dy * dz, kc * (dy * dz) / dx, diag, rhs);

    if (j > 0) { double g = harmonic_k_dev(kc, k_field[idx - nx]) * (dx * dz) / dy; diag += g; rhs += g * T[idx - nx]; }
    else add_bc_dev(bc2, dx * dz, kc * (dx * dz) / dy, diag, rhs);
    if (j + 1 < ny) { double g = harmonic_k_dev(kc, k_field[idx + nx]) * (dx * dz) / dy; diag += g; rhs += g * T[idx + nx]; }
    else add_bc_dev(bc3, dx * dz, kc * (dx * dz) / dy, diag, rhs);

    if (k > 0) { double g = harmonic_k_dev(kc, k_field[idx - stride_z]) * (dx * dy) / dz; diag += g; rhs += g * T[idx - stride_z]; }
    else add_bc_dev(bc4, dx * dy, kc * (dx * dy) / dz, diag, rhs);
    if (k + 1 < nz) { double g = harmonic_k_dev(kc, k_field[idx + stride_z]) * (dx * dy) / dz; diag += g; rhs += g * T[idx + stride_z]; }
    else add_bc_dev(bc5, dx * dy, kc * (dx * dy) / dz, diag, rhs);

    Tnew[idx] = rhs / diag;
}

int main(int argc, char** argv) {
    try {
        ThermalConfig c = parse_args(argc, argv);
        const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
        const size_t bytes = n * sizeof(double);
        const double dx = c.lx / c.nx, dy = c.ly / c.ny, dz = c.lz / c.nz;

        std::vector<double> T(n, c.t_init), qvol, k_field, rhocp;
        build_heat_source(c, qvol);
        build_material_fields(c, k_field, rhocp);

        double *dT = nullptr, *dTnew = nullptr, *dQ = nullptr, *dK = nullptr, *dRC = nullptr;
        cudaMalloc(&dT, bytes);
        cudaMalloc(&dTnew, bytes);
        cudaMalloc(&dQ, bytes);
        cudaMalloc(&dK, bytes);
        cudaMalloc(&dRC, bytes);
        cudaMemcpy(dT, T.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dQ, qvol.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dK, k_field.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dRC, rhocp.data(), bytes, cudaMemcpyHostToDevice);

        DevBc dbc[6];
        for (int f = 0; f < 6; ++f) dbc[f] = {static_cast<int>(c.bc[f].type), c.bc[f].value, c.bc[f].t_inf};

        dim3 block(8, 8, 4);
        dim3 grid((c.nx + 7) / 8, (c.ny + 7) / 8, (c.nz + 3) / 4);

        auto t0 = std::chrono::steady_clock::now();
        int total_iters = c.max_iters;
        if (c.transient) {
            total_iters = std::max(1, static_cast<int>(std::ceil(c.tend / c.dt)));
            for (int step = 0; step < total_iters; ++step) {
                thermal_transient_kernel<<<grid, block>>>(
                    dT, dTnew, dK, dRC, dQ, c.nx, c.ny, c.nz, dx, dy, dz, c.dt,
                    dbc[0], dbc[1], dbc[2], dbc[3], dbc[4], dbc[5]);
                std::swap(dT, dTnew);
            }
        } else {
            for (int iter = 0; iter < c.max_iters; ++iter) {
                thermal_rb_sor_kernel<<<grid, block>>>(
                    dT, dK, dQ, c.nx, c.ny, c.nz, dx, dy, dz, c.omega, 0,
                    dbc[0], dbc[1], dbc[2], dbc[3], dbc[4], dbc[5]);
                thermal_rb_sor_kernel<<<grid, block>>>(
                    dT, dK, dQ, c.nx, c.ny, c.nz, dx, dy, dz, c.omega, 1,
                    dbc[0], dbc[1], dbc[2], dbc[3], dbc[4], dbc[5]);
            }
        }
        cudaDeviceSynchronize();
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        cudaMemcpy(T.data(), dT, bytes, cudaMemcpyDeviceToHost);
        cudaFree(dT); cudaFree(dTnew); cudaFree(dQ); cudaFree(dK); cudaFree(dRC);

        ThermalResult r;
        r.iters = total_iters;
        r.t_min = *std::min_element(T.begin(), T.end());
        r.t_max = *std::max_element(T.begin(), T.end());
        double sum = 0.0;
        for (double v : T) sum += v;
        r.t_mean = sum / static_cast<double>(n);
        r.total_power_w = c.power_w;
        double t_ref = (c.bc[5].type == BcType::Convection) ? c.bc[5].t_inf : c.t_init;
        r.r_theta_k_per_w = (c.power_w > 0) ? (r.t_max - t_ref) / c.power_w : 0.0;
        r.wall_s = wall_s;
        r.mcups = (wall_s > 0) ? (static_cast<double>(n) * r.iters / wall_s / 1e6) : 0.0;

        write_vtk(c, T, k_field, c.out_prefix + ".vtk");
        write_perf_json(c, r, "hfoam_thermal_3d_gpu");

        std::cout << std::fixed << std::setprecision(4)
                  << "mode=" << (c.transient ? "transient" : "steady_sor")
                  << " cells=" << n << " iters=" << r.iters
                  << " Tmin=" << r.t_min << "K Tmax=" << r.t_max << "K Tmean=" << r.t_mean << "K"
                  << " R_theta=" << r.r_theta_k_per_w << "K/W"
                  << " wall=" << r.wall_s << "s MCUPS=" << r.mcups << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
