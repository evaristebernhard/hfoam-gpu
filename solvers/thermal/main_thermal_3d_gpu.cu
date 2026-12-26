#include "thermal_3d.hpp"
#include <chrono>
#include <cuda_runtime.h>

using namespace hfoam::thermal;

struct DevBc {
    int type;
    double value;
    double t_inf;
};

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

__global__ void thermal_jacobi_kernel(
    const double* __restrict__ T,
    double* __restrict__ Tnew,
    const double* __restrict__ qvol,
    int nx, int ny, int nz,
    double dx, double dy, double dz,
    double gx, double gy, double gz,
    DevBc bc0, DevBc bc1, DevBc bc2, DevBc bc3, DevBc bc4, DevBc bc5
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    const size_t stride_z = static_cast<size_t>(nx) * ny;
    const size_t idx = static_cast<size_t>(k) * stride_z + static_cast<size_t>(j) * nx + i;
    const double dV = dx * dy * dz;
    double diag = 0.0;
    double rhs = qvol[idx] * dV;

    if (i > 0) { diag += gx; rhs += gx * T[idx - 1]; }
    else add_bc_dev(bc0, dy * dz, gx, diag, rhs);
    if (i + 1 < nx) { diag += gx; rhs += gx * T[idx + 1]; }
    else add_bc_dev(bc1, dy * dz, gx, diag, rhs);

    if (j > 0) { diag += gy; rhs += gy * T[idx - nx]; }
    else add_bc_dev(bc2, dx * dz, gy, diag, rhs);
    if (j + 1 < ny) { diag += gy; rhs += gy * T[idx + nx]; }
    else add_bc_dev(bc3, dx * dz, gy, diag, rhs);

    if (k > 0) { diag += gz; rhs += gz * T[idx - stride_z]; }
    else add_bc_dev(bc4, dx * dy, gz, diag, rhs);
    if (k + 1 < nz) { diag += gz; rhs += gz * T[idx + stride_z]; }
    else add_bc_dev(bc5, dx * dy, gz, diag, rhs);

    Tnew[idx] = rhs / diag;
}

int main(int argc, char** argv) {
    try {
        ThermalConfig c = parse_args(argc, argv);
        const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
        const size_t bytes = n * sizeof(double);
        const double dx = c.lx / c.nx, dy = c.ly / c.ny, dz = c.lz / c.nz;
        const double gx = c.mat.k * (dy * dz) / dx;
        const double gy = c.mat.k * (dx * dz) / dy;
        const double gz = c.mat.k * (dx * dy) / dz;

        std::vector<double> T(n, c.t_init), qvol;
        build_heat_source(c, qvol);

        double *dT = nullptr, *dTnew = nullptr, *dQ = nullptr;
        cudaMalloc(&dT, bytes);
        cudaMalloc(&dTnew, bytes);
        cudaMalloc(&dQ, bytes);
        cudaMemcpy(dT, T.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dQ, qvol.data(), bytes, cudaMemcpyHostToDevice);

        DevBc dbc[6];
        for (int f = 0; f < 6; ++f) dbc[f] = {static_cast<int>(c.bc[f].type), c.bc[f].value, c.bc[f].t_inf};

        dim3 block(8, 8, 4);
        dim3 grid((c.nx + 7) / 8, (c.ny + 7) / 8, (c.nz + 3) / 4);

        auto t0 = std::chrono::steady_clock::now();
        for (int iter = 1; iter <= c.max_iters; ++iter) {
            thermal_jacobi_kernel<<<grid, block>>>(
                dT, dTnew, dQ, c.nx, c.ny, c.nz, dx, dy, dz, gx, gy, gz,
                dbc[0], dbc[1], dbc[2], dbc[3], dbc[4], dbc[5]);
            std::swap(dT, dTnew);
        }
        cudaDeviceSynchronize();
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        cudaMemcpy(T.data(), dT, bytes, cudaMemcpyDeviceToHost);
        cudaFree(dT); cudaFree(dTnew); cudaFree(dQ);

        ThermalResult r;
        r.iters = c.max_iters;
        r.residual = 0.0;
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

        write_vtk(c, T, c.out_prefix + ".vtk");
        write_perf_json(c, r, "hfoam_thermal_3d_gpu");

        std::cout << std::fixed << std::setprecision(4)
                  << "material=" << c.mat.name << " cells=" << n << " iters=" << r.iters
                  << " Tmin=" << r.t_min << "K Tmax=" << r.t_max << "K Tmean=" << r.t_mean << "K"
                  << " R_theta=" << r.r_theta_k_per_w << "K/W"
                  << " wall=" << r.wall_s << "s MCUPS=" << r.mcups << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
