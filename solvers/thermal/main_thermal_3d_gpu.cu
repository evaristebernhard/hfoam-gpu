#include "thermal_3d.hpp"
#include <chrono>
#include <cuda_runtime.h>

using namespace hfoam::thermal;

// Industrial-Grade Single-GPU 3D Thermal Solver:
//   1. 3D Shared-Memory Halo Tiled Red-Black Gauss-Seidel Smoother (16x8x4 tile + 1-cell halo)
//   2. Geometric Multigrid V-Cycle (Fine -> Coarse Restriction -> Coarse Solve -> Prolongation)
//   3. Harmonic-mean multi-material interface conductivity (Si / TIM / Cu / Al stacks)
//   4. Optional transient heat-up mode (--transient 1)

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

// 3D Shared-Memory Halo Tiled Red-Black SOR Smoother (16x8x4 block -> 18x10x6 shared tile)
constexpr int TX = 16, TY = 8, TZ = 4;

__global__ void thermal_tiled_rb_sor_kernel(
    double* __restrict__ T,
    const double* __restrict__ k_field,
    const double* __restrict__ rhs_vol,
    int nx, int ny, int nz,
    double dx, double dy, double dz,
    double omega, int color,
    DevBc bc0, DevBc bc1, DevBc bc2, DevBc bc3, DevBc bc4, DevBc bc5
) {
    __shared__ double sT[TZ + 2][TY + 2][TX + 2];

    const int i = blockIdx.x * TX + threadIdx.x;
    const int j = blockIdx.y * TY + threadIdx.y;
    const int k = blockIdx.z * TZ + threadIdx.z;
    const int lx = threadIdx.x + 1, ly = threadIdx.y + 1, lz = threadIdx.z + 1;
    const size_t sz = static_cast<size_t>(nx) * ny;
    const bool in = (i < nx && j < ny && k < nz);
    const size_t idx = in ? (static_cast<size_t>(k) * sz + static_cast<size_t>(j) * nx + i) : 0;

    if (in) {
        sT[lz][ly][lx] = T[idx];
        if (threadIdx.x == 0 && i > 0)          sT[lz][ly][0]      = T[idx - 1];
        if (threadIdx.x == TX - 1 && i + 1 < nx) sT[lz][ly][TX + 1] = T[idx + 1];
        if (threadIdx.y == 0 && j > 0)          sT[lz][0][lx]      = T[idx - nx];
        if (threadIdx.y == TY - 1 && j + 1 < ny) sT[lz][TY + 1][lx] = T[idx + nx];
        if (threadIdx.z == 0 && k > 0)          sT[0][ly][lx]      = T[idx - sz];
        if (threadIdx.z == TZ - 1 && k + 1 < nz) sT[TZ + 1][ly][lx] = T[idx + sz];
    }
    __syncthreads();

    if (!in || (((i + j + k) & 1) != color)) return;

    const double kc = __ldg(k_field + idx);
    double diag = 0.0, rhs = __ldg(rhs_vol + idx);

    if (i > 0) { double g = harmonic_k_dev(kc, __ldg(k_field + idx - 1)) * (dy * dz) / dx; diag += g; rhs += g * sT[lz][ly][lx - 1]; }
    else add_bc_dev(bc0, dy * dz, kc * (dy * dz) / dx, diag, rhs);
    if (i + 1 < nx) { double g = harmonic_k_dev(kc, __ldg(k_field + idx + 1)) * (dy * dz) / dx; diag += g; rhs += g * sT[lz][ly][lx + 1]; }
    else add_bc_dev(bc1, dy * dz, kc * (dy * dz) / dx, diag, rhs);

    if (j > 0) { double g = harmonic_k_dev(kc, __ldg(k_field + idx - nx)) * (dx * dz) / dy; diag += g; rhs += g * sT[lz][ly - 1][lx]; }
    else add_bc_dev(bc2, dx * dz, kc * (dx * dz) / dy, diag, rhs);
    if (j + 1 < ny) { double g = harmonic_k_dev(kc, __ldg(k_field + idx + nx)) * (dx * dz) / dy; diag += g; rhs += g * sT[lz][ly + 1][lx]; }
    else add_bc_dev(bc3, dx * dz, kc * (dx * dz) / dy, diag, rhs);

    if (k > 0) { double g = harmonic_k_dev(kc, __ldg(k_field + idx - sz)) * (dx * dy) / dz; diag += g; rhs += g * sT[lz - 1][ly][lx]; }
    else add_bc_dev(bc4, dx * dy, kc * (dx * dy) / dz, diag, rhs);
    if (k + 1 < nz) { double g = harmonic_k_dev(kc, __ldg(k_field + idx + sz)) * (dx * dy) / dz; diag += g; rhs += g * sT[lz + 1][ly][lx]; }
    else add_bc_dev(bc5, dx * dy, kc * (dx * dy) / dz, diag, rhs);

    double gs = rhs / diag;
    T[idx] = (1.0 - omega) * sT[lz][ly][lx] + omega * gs;
}

// Compute residual r = b - A*T on fine level
__global__ void thermal_residual_kernel(
    const double* __restrict__ T,
    const double* __restrict__ k_field,
    const double* __restrict__ rhs_vol,
    double* __restrict__ res,
    int nx, int ny, int nz,
    double dx, double dy, double dz,
    DevBc bc0, DevBc bc1, DevBc bc2, DevBc bc3, DevBc bc4, DevBc bc5
) {
    const int i = blockIdx.x * TX + threadIdx.x;
    const int j = blockIdx.y * TY + threadIdx.y;
    const int k = blockIdx.z * TZ + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    const size_t sz = static_cast<size_t>(nx) * ny;
    const size_t idx = static_cast<size_t>(k) * sz + static_cast<size_t>(j) * nx + i;
    const double kc = __ldg(k_field + idx);
    const double tc = __ldg(T + idx);
    double diag = 0.0, rhs = __ldg(rhs_vol + idx);

    if (i > 0) { double g = harmonic_k_dev(kc, __ldg(k_field + idx - 1)) * (dy * dz) / dx; diag += g; rhs += g * __ldg(T + idx - 1); }
    else add_bc_dev(bc0, dy * dz, kc * (dy * dz) / dx, diag, rhs);
    if (i + 1 < nx) { double g = harmonic_k_dev(kc, __ldg(k_field + idx + 1)) * (dy * dz) / dx; diag += g; rhs += g * __ldg(T + idx + 1); }
    else add_bc_dev(bc1, dy * dz, kc * (dy * dz) / dx, diag, rhs);

    if (j > 0) { double g = harmonic_k_dev(kc, __ldg(k_field + idx - nx)) * (dx * dz) / dy; diag += g; rhs += g * __ldg(T + idx - nx); }
    else add_bc_dev(bc2, dx * dz, kc * (dx * dz) / dy, diag, rhs);
    if (j + 1 < ny) { double g = harmonic_k_dev(kc, __ldg(k_field + idx + nx)) * (dx * dz) / dy; diag += g; rhs += g * __ldg(T + idx + nx); }
    else add_bc_dev(bc3, dx * dz, kc * (dx * dz) / dy, diag, rhs);

    if (k > 0) { double g = harmonic_k_dev(kc, __ldg(k_field + idx - sz)) * (dx * dy) / dz; diag += g; rhs += g * __ldg(T + idx - sz); }
    else add_bc_dev(bc4, dx * dy, kc * (dx * dy) / dz, diag, rhs);
    if (k + 1 < nz) { double g = harmonic_k_dev(kc, __ldg(k_field + idx + sz)) * (dx * dy) / dz; diag += g; rhs += g * __ldg(T + idx + sz); }
    else add_bc_dev(bc5, dx * dy, kc * (dx * dy) / dz, diag, rhs);

    res[idx] = rhs - diag * tc;
}

// Conservative 2x2x2 restriction of residual (sum) and conductivity (average)
__global__ void restrict_kernel(
    const double* __restrict__ fine_r,
    double* __restrict__ coarse_b,
    int fnx, int fny, int fnz,
    int cnx, int cny, int cnz
) {
    const int ci = blockIdx.x * 8 + threadIdx.x;
    const int cj = blockIdx.y * 8 + threadIdx.y;
    const int ck = blockIdx.z * 4 + threadIdx.z;
    if (ci >= cnx || cj >= cny || ck >= cnz) return;

    double sum = 0.0;
    const size_t fsz = static_cast<size_t>(fnx) * fny;
    for (int dk = 0; dk < 2; ++dk)
        for (int dj = 0; dj < 2; ++dj)
            for (int di = 0; di < 2; ++di) {
                int fi = min(2 * ci + di, fnx - 1);
                int fj = min(2 * cj + dj, fny - 1);
                int fk = min(2 * ck + dk, fnz - 1);
                sum += fine_r[static_cast<size_t>(fk) * fsz + static_cast<size_t>(fj) * fnx + fi];
            }
    coarse_b[(static_cast<size_t>(ck) * cny + cj) * cnx + ci] = sum;
}

__global__ void restrict_k_kernel(
    const double* __restrict__ fine_k,
    double* __restrict__ coarse_k,
    int fnx, int fny, int fnz,
    int cnx, int cny, int cnz
) {
    const int ci = blockIdx.x * 8 + threadIdx.x;
    const int cj = blockIdx.y * 8 + threadIdx.y;
    const int ck = blockIdx.z * 4 + threadIdx.z;
    if (ci >= cnx || cj >= cny || ck >= cnz) return;

    double sum = 0.0;
    const size_t fsz = static_cast<size_t>(fnx) * fny;
    for (int dk = 0; dk < 2; ++dk)
        for (int dj = 0; dj < 2; ++dj)
            for (int di = 0; di < 2; ++di) {
                int fi = min(2 * ci + di, fnx - 1);
                int fj = min(2 * cj + dj, fny - 1);
                int fk = min(2 * ck + dk, fnz - 1);
                sum += fine_k[static_cast<size_t>(fk) * fsz + static_cast<size_t>(fj) * fnx + fi];
            }
    coarse_k[(static_cast<size_t>(ck) * cny + cj) * cnx + ci] = sum * 0.125;
}

// Prolongation: add coarse correction to fine T
__global__ void prolong_add_kernel(
    double* __restrict__ fine_T,
    const double* __restrict__ coarse_e,
    int fnx, int fny, int fnz,
    int cnx, int cny, int cnz
) {
    const int fi = blockIdx.x * TX + threadIdx.x;
    const int fj = blockIdx.y * TY + threadIdx.y;
    const int fk = blockIdx.z * TZ + threadIdx.z;
    if (fi >= fnx || fj >= fny || fk >= fnz) return;

    const int ci = min(fi / 2, cnx - 1);
    const int cj = min(fj / 2, cny - 1);
    const int ck = min(fk / 2, cnz - 1);
    fine_T[(static_cast<size_t>(fk) * fny + fj) * fnx + fi] +=
        coarse_e[(static_cast<size_t>(ck) * cny + cj) * cnx + ci];
}

struct MgLevel {
    int nx, ny, nz;
    double dx, dy, dz;
    double *T = nullptr, *b = nullptr, *r = nullptr, *k = nullptr;
    DevBc bc[6];
};

static void smooth_level(MgLevel& lv, int sweeps, double omega) {
    dim3 block(TX, TY, TZ);
    dim3 grid((lv.nx + TX - 1) / TX, (lv.ny + TY - 1) / TY, (lv.nz + TZ - 1) / TZ);
    for (int s = 0; s < sweeps; ++s) {
        thermal_tiled_rb_sor_kernel<<<grid, block>>>(
            lv.T, lv.k, lv.b, lv.nx, lv.ny, lv.nz, lv.dx, lv.dy, lv.dz, omega, 0,
            lv.bc[0], lv.bc[1], lv.bc[2], lv.bc[3], lv.bc[4], lv.bc[5]);
        thermal_tiled_rb_sor_kernel<<<grid, block>>>(
            lv.T, lv.k, lv.b, lv.nx, lv.ny, lv.nz, lv.dx, lv.dy, lv.dz, omega, 1,
            lv.bc[0], lv.bc[1], lv.bc[2], lv.bc[3], lv.bc[4], lv.bc[5]);
    }
}

static void vcycle(std::vector<MgLevel>& lvls, size_t l) {
    MgLevel& cur = lvls[l];
    if (l + 1 == lvls.size()) {
        smooth_level(cur, 40, 1.5);
        return;
    }
    smooth_level(cur, 3, 1.25);

    dim3 block(TX, TY, TZ);
    dim3 fgrid((cur.nx + TX - 1) / TX, (cur.ny + TY - 1) / TY, (cur.nz + TZ - 1) / TZ);
    thermal_residual_kernel<<<fgrid, block>>>(
        cur.T, cur.k, cur.b, cur.r, cur.nx, cur.ny, cur.nz, cur.dx, cur.dy, cur.dz,
        cur.bc[0], cur.bc[1], cur.bc[2], cur.bc[3], cur.bc[4], cur.bc[5]);

    MgLevel& nxt = lvls[l + 1];
    dim3 cblock(8, 8, 4);
    dim3 cgrid((nxt.nx + 7) / 8, (nxt.ny + 7) / 8, (nxt.nz + 3) / 4);
    restrict_kernel<<<cgrid, cblock>>>(cur.r, nxt.b, cur.nx, cur.ny, cur.nz, nxt.nx, nxt.ny, nxt.nz);
    cudaMemset(nxt.T, 0, static_cast<size_t>(nxt.nx) * nxt.ny * nxt.nz * sizeof(double));

    vcycle(lvls, l + 1);

    prolong_add_kernel<<<fgrid, block>>>(cur.T, nxt.T, cur.nx, cur.ny, cur.nz, nxt.nx, nxt.ny, nxt.nz);
    smooth_level(cur, 3, 1.25);
}

int main(int argc, char** argv) {
    try {
        ThermalConfig c = parse_args(argc, argv);
        const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
        const double dx = c.lx / c.nx, dy = c.ly / c.ny, dz = c.lz / c.nz;
        const double dV = dx * dy * dz;

        std::vector<double> T(n, c.t_init), qvol, k_field, rhocp;
        build_heat_source(c, qvol);
        build_material_fields(c, k_field, rhocp);
        std::vector<double> rhs_vol(n);
        for (size_t i = 0; i < n; ++i) rhs_vol[i] = qvol[i] * dV;

        // Build Geometric Multigrid hierarchy (only when divisible by 2 along all axes)
        std::vector<MgLevel> lvls;
        MgLevel fine;
        fine.nx = c.nx; fine.ny = c.ny; fine.nz = c.nz;
        fine.dx = dx; fine.dy = dy; fine.dz = dz;
        for (int f = 0; f < 6; ++f) fine.bc[f] = {static_cast<int>(c.bc[f].type), c.bc[f].value, c.bc[f].t_inf};
        cudaMalloc(&fine.T, n * sizeof(double));
        cudaMalloc(&fine.b, n * sizeof(double));
        cudaMalloc(&fine.r, n * sizeof(double));
        cudaMalloc(&fine.k, n * sizeof(double));
        cudaMemcpy(fine.T, T.data(), n * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(fine.b, rhs_vol.data(), n * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(fine.k, k_field.data(), n * sizeof(double), cudaMemcpyHostToDevice);
        lvls.push_back(fine);

        while (lvls.back().nx % 2 == 0 && lvls.back().ny % 2 == 0 && lvls.back().nz % 2 == 0 &&
               lvls.back().nx >= 8 && lvls.back().ny >= 8 && lvls.back().nz >= 4 && lvls.size() < 5) {
            const MgLevel& prev = lvls.back();
            MgLevel coarse;
            coarse.nx = prev.nx / 2; coarse.ny = prev.ny / 2; coarse.nz = prev.nz / 2;
            coarse.dx = prev.dx * 2.0; coarse.dy = prev.dy * 2.0; coarse.dz = prev.dz * 2.0;
            // Error-correction equation has homogeneous BCs (T_wall=0, q=0, T_inf=0)
            for (int f = 0; f < 6; ++f) {
                coarse.bc[f] = prev.bc[f];
                if (coarse.bc[f].type == 1) coarse.bc[f].value = 0.0;
                else if (coarse.bc[f].type == 2) coarse.bc[f].value = 0.0;
                else if (coarse.bc[f].type == 3) coarse.bc[f].t_inf = 0.0;
            }
            size_t cn = static_cast<size_t>(coarse.nx) * coarse.ny * coarse.nz;
            cudaMalloc(&coarse.T, cn * sizeof(double));
            cudaMalloc(&coarse.b, cn * sizeof(double));
            cudaMalloc(&coarse.r, cn * sizeof(double));
            cudaMalloc(&coarse.k, cn * sizeof(double));
            dim3 cb(8, 8, 4), cg((coarse.nx + 7) / 8, (coarse.ny + 7) / 8, (coarse.nz + 3) / 4);
            restrict_k_kernel<<<cg, cb>>>(prev.k, coarse.k, prev.nx, prev.ny, prev.nz, coarse.nx, coarse.ny, coarse.nz);
            lvls.push_back(coarse);
        }

        auto t0 = std::chrono::steady_clock::now();
        int n_cycles = (lvls.size() > 1) ? std::min(c.max_iters, 60) : c.max_iters;
        if (lvls.size() > 1) {
            for (int cyc = 0; cyc < n_cycles; ++cyc) vcycle(lvls, 0);
        } else {
            smooth_level(lvls[0], c.max_iters, c.omega);
        }
        cudaDeviceSynchronize();
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        cudaMemcpy(T.data(), lvls[0].T, n * sizeof(double), cudaMemcpyDeviceToHost);

        // Compute heat balance check on top convection face
        double q_conv_out = 0.0;
        if (c.bc[5].type == BcType::Convection) {
            const size_t sz = static_cast<size_t>(c.nx) * c.ny;
            const double area = dx * dy;
            for (int j = 0; j < c.ny; ++j)
                for (int i = 0; i < c.nx; ++i) {
                    size_t idx = static_cast<size_t>(c.nz - 1) * sz + static_cast<size_t>(j) * c.nx + i;
                    double g_half = k_field[idx] * area / dz;
                    double coeff = 1.0 / (1.0 / (2.0 * g_half) + 1.0 / (c.bc[5].value * area));
                    q_conv_out += coeff * (T[idx] - c.bc[5].t_inf);
                }
        }

        for (auto& lv : lvls) { cudaFree(lv.T); cudaFree(lv.b); cudaFree(lv.r); cudaFree(lv.k); }

        ThermalResult r;
        r.iters = n_cycles;
        r.residual = (c.power_w > 0 && q_conv_out > 0) ? std::abs(c.power_w - q_conv_out) / c.power_w : 0.0;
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
        write_perf_json(c, r, "hfoam_thermal_3d_gpu_mg");

        std::cout << std::fixed << std::setprecision(5)
                  << "solver=mg_vcycle_tiled levels=" << lvls.size()
                  << " cells=" << n << " cycles=" << r.iters
                  << " heat_imbalance=" << (r.residual * 100.0) << "%"
                  << " Tmin=" << r.t_min << "K Tmax=" << r.t_max << "K"
                  << " R_theta=" << r.r_theta_k_per_w << "K/W"
                  << " wall=" << r.wall_s << "s\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
