// HFOAM-GPU: Single-GPU Zero-Copy Conjugate Heat Transfer (CHT) Solver
// Couples 3D D3Q19 TRT LBM forced-air flow with 3D multi-material FVM solid-fluid
// conjugate energy conservation (harmonic-mean interface conductivity + upwind advection
// + FP64 Red-Black SOR) in shared GPU VRAM with zero host-device coupling copies.

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hfoam_cht {

constexpr int Q = 19;
__constant__ int kCX[Q] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
__constant__ int kCY[Q] = {0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1};
__constant__ int kCZ[Q] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1};
__constant__ int kOPP[Q] = {0, 2, 1, 4, 3, 6, 5, 10, 9, 8, 7, 14, 13, 12, 11, 18, 17, 16, 15};
__constant__ float kW[Q] = {
    1.f/3.f,
    1.f/18.f, 1.f/18.f, 1.f/18.f, 1.f/18.f, 1.f/18.f, 1.f/18.f,
    1.f/36.f, 1.f/36.f, 1.f/36.f, 1.f/36.f, 1.f/36.f, 1.f/36.f,
    1.f/36.f, 1.f/36.f, 1.f/36.f, 1.f/36.f, 1.f/36.f, 1.f/36.f
};
__constant__ int kPairA[9] = {1, 3, 5, 7, 9, 11, 13, 15, 17};
__constant__ int kPairB[9] = {2, 4, 6, 10, 8, 14, 12, 18, 16};

enum CellType : uint8_t {
    FLUID = 0,
    SOLID_CONDUCTOR = 1,
    INLET = 2,
    OUTLET = 3,
    SOLID_ADIABATIC = 4
};

struct ChtConfig {
    std::string scene = "shah_london"; // "shah_london" or "heatsink"
    int nx = 160, ny = 16, nz = 40;
    double dx = 0.001;         // Physical grid spacing [m]
    double u_in_phys = 1.0;    // Mean inlet air velocity [m/s]
    double u_in_lu = 0.05;     // Lattice inlet velocity (Ma < 0.1)
    double nu_air = 1.56e-5;   // Air kinematic viscosity [m^2/s]
    double rho_air = 1.184;    // Air density [kg/m^3]
    double cp_air = 1005.0;    // Air specific heat [J/(kg*K)]
    double k_air = 0.0262;     // Air thermal conductivity [W/(m*K)]
    double k_solid = 205.0;    // Solid conductor k [W/(m*K)] (Al default)
    double t_in = 300.0;       // Inlet air temperature [K]
    double power_w = 50.0;     // Total heater power [W] (heatsink) or q_flux [W/m^2] (shah_london)
    double q_flux = 500.0;     // Uniform bottom heat flux [W/m^2] for shah_london
    int solid_layers = 6;      // Bottom solid thickness in cells (shah_london)
    int lbm_steps = 4000;
    int cht_iters = 6000;
    double omega_sor = 1.80;
    std::string solver = "bicgstab"; // "bicgstab" or "sor"
    double tol = 1e-10;
    int save_vtk = 0;
    std::string out_prefix = "cht_out";
};

ChtConfig parse_args(int argc, char** argv) {
    ChtConfig c;
    auto need = [&](int& i) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + argv[i]);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--scene") c.scene = need(i);
        else if (k == "--nx") c.nx = std::stoi(need(i));
        else if (k == "--ny") c.ny = std::stoi(need(i));
        else if (k == "--nz") c.nz = std::stoi(need(i));
        else if (k == "--dx") c.dx = std::stod(need(i));
        else if (k == "--u_in") c.u_in_phys = std::stod(need(i));
        else if (k == "--u_lu") c.u_in_lu = std::stod(need(i));
        else if (k == "--k_solid") c.k_solid = std::stod(need(i));
        else if (k == "--power") c.power_w = std::stod(need(i));
        else if (k == "--q_flux") c.q_flux = std::stod(need(i));
        else if (k == "--solid_layers") c.solid_layers = std::stoi(need(i));
        else if (k == "--lbm_steps") c.lbm_steps = std::stoi(need(i));
        else if (k == "--cht_iters") c.cht_iters = std::stoi(need(i));
        else if (k == "--omega") c.omega_sor = std::stod(need(i));
        else if (k == "--solver") c.solver = need(i);
        else if (k == "--tol") c.tol = std::stod(need(i));
        else if (k == "--save_vtk") c.save_vtk = std::stoi(need(i));
        else if (k == "--out") c.out_prefix = need(i);
        else throw std::invalid_argument("unknown option: " + k);
    }
    return c;
}

// ---------------------------------------------------------------------------
// Stage 1: GPU D3Q19 TRT LBM Pull-Scheme Forced-Air Flow Solver
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void lbm_init_kernel(float* __restrict__ f, const uint8_t* __restrict__ flags,
                     int nx, int ny, int nz, size_t n, float u0) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint8_t fl = flags[idx];
    float vx = (fl == FLUID || fl == INLET || fl == OUTLET) ? u0 : 0.0f;
    float u2 = vx * vx;
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        float cu = kCX[q] * vx;
        f[static_cast<size_t>(q) * n + idx] = kW[q] * (1.0f + 3.0f * cu + 4.5f * cu * cu - 1.5f * u2);
    }
}

__global__ __launch_bounds__(256)
void lbm_pull_trt_kernel(
    const float* __restrict__ f_in,
    float* __restrict__ f_out,
    const uint8_t* __restrict__ flags,
    float* __restrict__ ux_out,
    float* __restrict__ uy_out,
    float* __restrict__ uz_out,
    float* __restrict__ rho_out,
    int nx, int ny, int nz, size_t n,
    float tau0, float u_in_lu, int periodic_y, int parabolic_z, int z_bot_fluid, int z_top_fluid,
    int write_macro
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint8_t fl = __ldg(flags + idx);
    if (fl == SOLID_CONDUCTOR || fl == SOLID_ADIABATIC) {
        if (write_macro) { ux_out[idx] = 0.0f; uy_out[idx] = 0.0f; uz_out[idx] = 0.0f; rho_out[idx] = 1.0f; }
        return;
    }

    int i = static_cast<int>(idx % nx);
    size_t rem = idx / nx;
    int j = static_cast<int>(rem % ny);
    int k = static_cast<int>(rem / ny);

    float loc[Q];
    loc[0] = f_in[idx];
    #pragma unroll
    for (int q = 1; q < Q; ++q) {
        int oq = kOPP[q];
        int si = i - kCX[q];
        int sj = j - kCY[q];
        int sk = k - kCZ[q];
        if (periodic_y) sj = (sj + ny) % ny;
        if (si >= 0 && si < nx && sj >= 0 && sj < ny && sk >= 0 && sk < nz) {
            size_t sidx = (static_cast<size_t>(sk) * ny + sj) * nx + si;
            uint8_t sfl = __ldg(flags + sidx);
            if (sfl == SOLID_CONDUCTOR || sfl == SOLID_ADIABATIC) {
                loc[q] = f_in[static_cast<size_t>(oq) * n + idx];
            } else {
                loc[q] = f_in[static_cast<size_t>(q) * n + sidx];
            }
        } else if (si >= nx && fl == OUTLET) {
            loc[q] = f_in[static_cast<size_t>(q) * n + idx]; // Zero-gradient outflow
        } else {
            loc[q] = f_in[static_cast<size_t>(oq) * n + idx];
        }
    }

    float r = 0.0f, vx = 0.0f, vy = 0.0f, vz = 0.0f;
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        r += loc[q];
        vx += loc[q] * kCX[q];
        vy += loc[q] * kCY[q];
        vz += loc[q] * kCZ[q];
    }
    float inv_r = (r > 1e-6f) ? (1.0f / r) : 1.0f;
    vx *= inv_r; vy *= inv_r; vz *= inv_r;

    if (fl == INLET) {
        if (parabolic_z) {
            // Exact parallel-plate Poiseuille profile between z_bot_fluid - 0.5 and z_top_fluid + 0.5
            float H_lu = static_cast<float>(z_top_fluid - z_bot_fluid + 1);
            float zn = (static_cast<float>(k - z_bot_fluid) + 0.5f) / H_lu;
            float prof = 6.0f * zn * (1.0f - zn); // mean = 1.0
            vx = (prof > 0.0f) ? (u_in_lu * prof) : 0.0f;
            vy = 0.0f; vz = 0.0f;
            float f0 = loc[0] + loc[3] + loc[4] + loc[5] + loc[6] + loc[15] + loc[16] + loc[17] + loc[18];
            float fm = loc[2] + loc[8] + loc[10] + loc[12] + loc[14];
            r = (f0 + 2.0f * fm) / (1.0f - vx);
        } else {
            r = 1.0f; vx = u_in_lu; vy = 0.0f; vz = 0.0f;
        }
    } else if (fl == OUTLET) {
        r = 1.0f;
    }

    float u2 = vx * vx + vy * vy + vz * vz;
    float o15 = 1.0f - 1.5f * u2;
    float tau_s = fmaxf(tau0, 0.505f);
    float op = 1.0f / tau_s;
    float om = 1.0f / (0.1875f / (tau_s - 0.5f) + 0.5f);

    float feq0 = kW[0] * r * o15;
    f_out[idx] = (fl == INLET) ? feq0 : (loc[0] - op * (loc[0] - feq0));
    #pragma unroll
    for (int p = 0; p < 9; ++p) {
        int qa = kPairA[p], qb = kPairB[p];
        float cu = kCX[qa] * vx + kCY[qa] * vy + kCZ[qa] * vz;
        float feq_p = kW[qa] * r * (o15 + 4.5f * cu * cu);
        float feq_m = kW[qa] * r * (3.0f * cu);
        if (fl == INLET) {
            f_out[static_cast<size_t>(qa) * n + idx] = feq_p + feq_m;
            f_out[static_cast<size_t>(qb) * n + idx] = feq_p - feq_m;
        } else {
            float fp = 0.5f * (loc[qa] + loc[qb]);
            float fm = 0.5f * (loc[qa] - loc[qb]);
            float dp = op * (fp - feq_p);
            float dm = om * (fm - feq_m);
            f_out[static_cast<size_t>(qa) * n + idx] = loc[qa] - dp - dm;
            f_out[static_cast<size_t>(qb) * n + idx] = loc[qb] - dp + dm;
        }
    }

    if (write_macro) {
        ux_out[idx] = vx;
        uy_out[idx] = vy;
        uz_out[idx] = vz;
        rho_out[idx] = r;
    }
}

// ---------------------------------------------------------------------------
// Stage 2: Unified Solid-Fluid Conjugate Energy Equation (FP64 Red-Black SOR)
// Exact harmonic-mean face conductivity k_harm = 2*k_i*k_nb/(k_i+k_nb) across
// all solid-solid, fluid-fluid, and solid-fluid interfaces + upwind advection.
// ---------------------------------------------------------------------------
// GPU Operator Optimization: Precomputed 7-Point Normalized Patankar FVM Stencil
// + 3D Shared-Memory Halo-Tiled Mixed-Precision (FP32 Warmup -> FP64 Exact Polish) RB-SOR
// Eliminates 7 FP64 divisions, 6 velocity lookups, and all inner-loop branches per cell/sweep.
constexpr int TBX = 16, TBY = 4, TBZ = 4;

struct alignas(16) Stencil64 { double x, y, z, w; };
__device__ __forceinline__ float4 load_s4(const float4* ptr) { return __ldg(ptr); }
__device__ __forceinline__ Stencil64 load_s4(const Stencil64* ptr) {
    const double2* p2 = reinterpret_cast<const double2*>(ptr);
    double2 a = __ldg(p2);
    double2 b = __ldg(p2 + 1);
    return {a.x, a.y, b.x, b.y};
}

__global__ __launch_bounds__(256)
void cht_build_stencil_kernel(
    const uint8_t* __restrict__ flags,
    const double* __restrict__ k_field,
    const double* __restrict__ q_vol,
    const float* __restrict__ ux_lu,
    const float* __restrict__ uy_lu,
    const float* __restrict__ uz_lu,
    Stencil64* __restrict__ w64_a,
    Stencil64* __restrict__ w64_b,
    float4* __restrict__ w32_a,
    float4* __restrict__ w32_b,
    int nx, int ny, int nz,
    double dx, double u_scale, double rho_cp_air,
    int periodic_y, double omega_sor
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(nx) * ny * nz;
    if (idx >= n) return;

    const uint8_t fl = flags[idx];
    if (fl == SOLID_ADIABATIC || fl == INLET) {
        w64_a[idx] = Stencil64{0.0, 0.0, 0.0, 0.0};
        w64_b[idx] = Stencil64{0.0, 0.0, 0.0, 0.0};
        w32_a[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        w32_b[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const int i = static_cast<int>(idx % nx);
    const size_t rem = idx / nx;
    const int j = static_cast<int>(rem % ny);
    const int k = static_cast<int>(rem / ny);

    const bool is_fluid = (fl == FLUID || fl == OUTLET);
    const double kc = k_field[idx];
    const double dx2 = dx * dx;
    const double u_c = is_fluid ? static_cast<double>(ux_lu[idx]) * u_scale : 0.0;
    const double v_c = is_fluid ? static_cast<double>(uy_lu[idx]) * u_scale : 0.0;
    const double w_c = is_fluid ? static_cast<double>(uz_lu[idx]) * u_scale : 0.0;

    auto face_coeff = [&](int di, int dj, int dk, int dir_sign, double vel_c, int axis) -> double {
        int ni = i + di, nj = j + dj, nk = k + dk;
        if (periodic_y && axis == 1) nj = (nj + ny) % ny;
        if (ni < 0 || ni >= nx || nj < 0 || nj >= ny || nk < 0 || nk >= nz) return 0.0;
        const size_t nidx = (static_cast<size_t>(nk) * ny + nj) * nx + ni;
        const uint8_t nfl = flags[nidx];
        if (nfl == SOLID_ADIABATIC) return 0.0;
        const double kn = k_field[nidx];
        const double k_harm = (kc + kn > 1e-12) ? (2.0 * kc * kn / (kc + kn)) : 0.0;
        double a_nb = k_harm * dx;
        if (is_fluid && (nfl == FLUID || nfl == INLET || nfl == OUTLET)) {
            double vel_n = (axis == 0) ? static_cast<double>(ux_lu[nidx]) * u_scale
                         : (axis == 1) ? static_cast<double>(uy_lu[nidx]) * u_scale
                                       : static_cast<double>(uz_lu[nidx]) * u_scale;
            double vf = 0.5 * (vel_c + vel_n) * dir_sign;
            if (vf < 0.0) a_nb += rho_cp_air * (-vf) * dx2;
        }
        return a_nb;
    };

    const double axm = face_coeff(-1, 0, 0, -1, u_c, 0);
    const double axp = face_coeff(+1, 0, 0, +1, u_c, 0);
    const double aym = face_coeff(0, -1, 0, -1, v_c, 1);
    const double ayp = face_coeff(0, +1, 0, +1, v_c, 1);
    const double azm = face_coeff(0, 0, -1, -1, w_c, 2);
    const double azp = face_coeff(0, 0, +1, +1, w_c, 2);
    const double a_p = axm + axp + aym + ayp + azm + azp;

    if (a_p > 1e-18) {
        const double inv_ap = 1.0 / a_p;
        const double wxm = axm * inv_ap, wxp = axp * inv_ap;
        const double wym = aym * inv_ap, wyp = ayp * inv_ap;
        const double wzm = azm * inv_ap, wzp = azp * inv_ap;
        const double rhs = (q_vol[idx] * dx * dx2) * inv_ap;
        const double wloc = is_fluid ? 1.0 : omega_sor;
        w64_a[idx] = Stencil64{wxm, wxp, wym, wyp};
        w64_b[idx] = Stencil64{wzm, wzp, rhs, wloc};
        w32_a[idx] = make_float4(static_cast<float>(wxm), static_cast<float>(wxp),
                                 static_cast<float>(wym), static_cast<float>(wyp));
        w32_b[idx] = make_float4(static_cast<float>(wzm), static_cast<float>(wzp),
                                 static_cast<float>(rhs), static_cast<float>(wloc));
    } else {
        w64_a[idx] = Stencil64{0.0, 0.0, 0.0, 0.0};
        w64_b[idx] = Stencil64{0.0, 0.0, 0.0, 0.0};
        w32_a[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        w32_b[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

template <typename Real, typename Vec4>
__global__ __launch_bounds__(256)
void cht_sor_precomp_tiled_kernel(
    Real* __restrict__ theta,
    const Vec4* __restrict__ wa,
    const Vec4* __restrict__ wb,
    int nx, int ny, int nz,
    int periodic_y, int color
) {
    __shared__ Real sT[TBZ + 2][TBY + 2][TBX + 2];

    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int i = blockIdx.x * TBX + tx;
    const int j = blockIdx.y * TBY + ty;
    const int k = blockIdx.z * TBZ + tz;
    const int sx = tx + 1, sy = ty + 1, sz = tz + 1;

    auto load_t = [&](int gi, int gj, int gk) -> Real {
        if (periodic_y) gj = (gj + ny) % ny;
        if (gi < 0 || gi >= nx || gj < 0 || gj >= ny || gk < 0 || gk >= nz) return Real(0);
        return theta[(static_cast<size_t>(gk) * ny + gj) * nx + gi];
    };

    sT[sz][sy][sx] = load_t(i, j, k);
    if (tx == 0)        sT[sz][sy][0]       = load_t(i - 1, j, k);
    if (tx == TBX - 1)  sT[sz][sy][TBX + 1] = load_t(i + 1, j, k);
    if (ty == 0)        sT[sz][0][sx]       = load_t(i, j - 1, k);
    if (ty == TBY - 1)  sT[sz][TBY + 1][sx] = load_t(i, j + 1, k);
    if (tz == 0)        sT[0][sy][sx]       = load_t(i, j, k - 1);
    if (tz == TBZ - 1)  sT[TBZ + 1][sy][sx] = load_t(i, j, k + 1);
    __syncthreads();

    if (i >= nx || j >= ny || k >= nz) return;
    if (((i + j + k) & 1) != color) return;

    const size_t idx = (static_cast<size_t>(k) * ny + j) * nx + i;
    const Vec4 vb = load_s4(wb + idx);
    if (vb.w == Real(0)) return;
    const Vec4 va = load_s4(wa + idx);

    const Real t_new = vb.z
                     + va.x * sT[sz][sy][sx - 1]
                     + va.y * sT[sz][sy][sx + 1]
                     + va.z * sT[sz][sy - 1][sx]
                     + va.w * sT[sz][sy + 1][sx]
                     + vb.x * sT[sz - 1][sy][sx]
                     + vb.y * sT[sz + 1][sy][sx];
    const Real tc = sT[sz][sy][sx];
    theta[idx] = tc + vb.w * (t_new - tc);
}

__global__ __launch_bounds__(256)
void promote_theta_f32_to_f64_kernel(const float* __restrict__ src, double* __restrict__ dst, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = static_cast<double>(src[idx]);
}

__global__ __launch_bounds__(256)
void add_tin_kernel(double* __restrict__ T, double t_in, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) T[idx] += t_in;
}


// ---------------------------------------------------------------------------
// GPU Preconditioned BiCGSTAB Operators (Handles Non-Symmetric Advection + 7,885:1 k-Jump)
__global__ __launch_bounds__(256)
void cht_spmv_tiled_kernel(
    const double* __restrict__ x,
    double* __restrict__ y,
    const Stencil64* __restrict__ wa,
    const Stencil64* __restrict__ wb,
    int nx, int ny, int nz, int periodic_y
) {
    __shared__ double sX[TBZ + 2][TBY + 2][TBX + 2];
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int i = blockIdx.x * TBX + tx;
    const int j = blockIdx.y * TBY + ty;
    const int k = blockIdx.z * TBZ + tz;
    const int sx = tx + 1, sy = ty + 1, sz = tz + 1;

    auto load_x = [&](int gi, int gj, int gk) -> double {
        if (periodic_y) gj = (gj + ny) % ny;
        if (gi < 0 || gi >= nx || gj < 0 || gj >= ny || gk < 0 || gk >= nz) return 0.0;
        return x[(static_cast<size_t>(gk) * ny + gj) * nx + gi];
    };

    sX[sz][sy][sx] = load_x(i, j, k);
    if (tx == 0)       sX[sz][sy][0]       = load_x(i - 1, j, k);
    if (tx == TBX - 1) sX[sz][sy][TBX + 1] = load_x(i + 1, j, k);
    if (ty == 0)       sX[sz][0][sx]       = load_x(i, j - 1, k);
    if (ty == TBY - 1) sX[sz][TBY + 1][sx] = load_x(i, j + 1, k);
    if (tz == 0)       sX[0][sy][sx]       = load_x(i, j, k - 1);
    if (tz == TBZ - 1) sX[TBZ + 1][sy][sx] = load_x(i, j, k + 1);
    __syncthreads();

    if (i >= nx || j >= ny || k >= nz) return;
    const size_t idx = (static_cast<size_t>(k) * ny + j) * nx + i;
    const Stencil64 vb = load_s4(wb + idx);
    if (vb.w == 0.0) { y[idx] = 0.0; return; }
    const Stencil64 va = load_s4(wa + idx);

    y[idx] = sX[sz][sy][sx]
           - (va.x * sX[sz][sy][sx - 1] + va.y * sX[sz][sy][sx + 1]
            + va.z * sX[sz][sy - 1][sx] + va.w * sX[sz][sy + 1][sx]
            + vb.x * sX[sz - 1][sy][sx] + vb.y * sX[sz + 1][sy][sx]);
}

__global__ __launch_bounds__(256)
void cht_precond_rbsor_tiled_kernel(
    double* __restrict__ z,
    const double* __restrict__ rhs_in,
    const Stencil64* __restrict__ wa,
    const Stencil64* __restrict__ wb,
    int nx, int ny, int nz, int periodic_y, int color
) {
    __shared__ double sZ[TBZ + 2][TBY + 2][TBX + 2];
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int i = blockIdx.x * TBX + tx;
    const int j = blockIdx.y * TBY + ty;
    const int k = blockIdx.z * TBZ + tz;
    const int sx = tx + 1, sy = ty + 1, sz = tz + 1;

    auto load_z = [&](int gi, int gj, int gk) -> double {
        if (periodic_y) gj = (gj + ny) % ny;
        if (gi < 0 || gi >= nx || gj < 0 || gj >= ny || gk < 0 || gk >= nz) return 0.0;
        return z[(static_cast<size_t>(gk) * ny + gj) * nx + gi];
    };

    sZ[sz][sy][sx] = load_z(i, j, k);
    if (tx == 0)       sZ[sz][sy][0]       = load_z(i - 1, j, k);
    if (tx == TBX - 1) sZ[sz][sy][TBX + 1] = load_z(i + 1, j, k);
    if (ty == 0)       sZ[sz][0][sx]       = load_z(i, j - 1, k);
    if (ty == TBY - 1) sZ[sz][TBY + 1][sx] = load_z(i, j + 1, k);
    if (tz == 0)       sZ[0][sy][sx]       = load_z(i, j, k - 1);
    if (tz == TBZ - 1) sZ[TBZ + 1][sy][sx] = load_z(i, j, k + 1);
    __syncthreads();

    if (i >= nx || j >= ny || k >= nz) return;
    if (((i + j + k) & 1) != color) return;
    const size_t idx = (static_cast<size_t>(k) * ny + j) * nx + i;
    const Stencil64 vb = load_s4(wb + idx);
    if (vb.w == 0.0) return;
    const Stencil64 va = load_s4(wa + idx);

    const double z_new = rhs_in[idx]
                       + va.x * sZ[sz][sy][sx - 1] + va.y * sZ[sz][sy][sx + 1]
                       + va.z * sZ[sz][sy - 1][sx] + va.w * sZ[sz][sy + 1][sx]
                       + vb.x * sZ[sz - 1][sy][sx] + vb.y * sZ[sz + 1][sy][sx];
    // Stationary linear preconditioner: omega = 1.0 (fluid) or 1.4 (solid)
    const double w_pre = (vb.w > 1.05) ? 1.4 : 1.0;
    const double zc = sZ[sz][sy][sx];
    z[idx] = zc + w_pre * (z_new - zc);
}

__device__ __forceinline__ double warp_reduce_sum(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__global__ __launch_bounds__(256)
void cht_extract_rhs_kernel(const Stencil64* __restrict__ wb, double* __restrict__ b, double* __restrict__ r, double* __restrict__ rhat, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const Stencil64 vb = load_s4(wb + idx);
        const double val = (vb.w != 0.0) ? vb.z : 0.0;
        b[idx] = val; r[idx] = val; rhat[idx] = val;
    }
}

__global__ __launch_bounds__(256)
void cht_dot1_kernel(const double* __restrict__ a, const double* __restrict__ b, double* __restrict__ out, size_t n) {
    __shared__ double sm[8];
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double v = (idx < n) ? (a[idx] * b[idx]) : 0.0;
    v = warp_reduce_sum(v);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 8) {
        double s = sm[threadIdx.x];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xff, s, off);
        if (threadIdx.x == 0) atomicAdd(out, s);
    }
}

__global__ __launch_bounds__(256)
void cht_dot2_kernel(const double* __restrict__ t, const double* __restrict__ s, double* __restrict__ out2, size_t n) {
    __shared__ double sm0[8], sm1[8];
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double v0 = 0.0, v1 = 0.0;
    if (idx < n) { double ti = t[idx]; v0 = ti * s[idx]; v1 = ti * ti; }
    v0 = warp_reduce_sum(v0);
    v1 = warp_reduce_sum(v1);
    if ((threadIdx.x & 31) == 0) { sm0[threadIdx.x >> 5] = v0; sm1[threadIdx.x >> 5] = v1; }
    __syncthreads();
    if (threadIdx.x < 8) {
        double a0 = sm0[threadIdx.x], a1 = sm1[threadIdx.x];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xff, a0, off);
            a1 += __shfl_down_sync(0xff, a1, off);
        }
        if (threadIdx.x == 0) { atomicAdd(out2 + 0, a0); atomicAdd(out2 + 1, a1); }
    }
}

__global__ __launch_bounds__(256)
void cht_bicg_p_kernel(double* __restrict__ p, const double* __restrict__ r, const double* __restrict__ v, double beta, double omega, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) p[idx] = r[idx] + beta * (p[idx] - omega * v[idx]);
}

__global__ __launch_bounds__(256)
void cht_bicg_s_kernel(double* __restrict__ s, const double* __restrict__ r, const double* __restrict__ v, double alpha, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) s[idx] = r[idx] - alpha * v[idx];
}

__global__ __launch_bounds__(256)
void cht_bicg_xr_kernel(double* __restrict__ x, double* __restrict__ r, const double* __restrict__ phat, const double* __restrict__ shat, const double* __restrict__ s, const double* __restrict__ t, double alpha, double omega, size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] += alpha * phat[idx] + omega * shat[idx];
        r[idx] = s[idx] - omega * t[idx];
    }
}

void write_cht_vtk(const std::string& path, int nx, int ny, int nz, double dx,
                   const std::vector<double>& T, const std::vector<float>& ux,
                   const std::vector<uint8_t>& flags, double u_scale) {
    std::ofstream os(path);
    os << "# vtk DataFile Version 3.0\nHFOAM CHT 3D\nASCII\nDATASET STRUCTURED_POINTS\n";
    os << "DIMENSIONS " << nx << " " << ny << " " << nz << "\n";
    os << "ORIGIN 0 0 0\nSPACING " << dx << " " << dx << " " << dx << "\n";
    size_t n = static_cast<size_t>(nx) * ny * nz;
    os << "POINT_DATA " << n << "\n";
    os << "SCALARS temperature_K float 1\nLOOKUP_TABLE default\n";
    for (size_t i = 0; i < n; ++i) os << static_cast<float>(T[i]) << "\n";
    os << "SCALARS ux_m_s float 1\nLOOKUP_TABLE default\n";
    for (size_t i = 0; i < n; ++i) os << static_cast<float>(ux[i] * u_scale) << "\n";
    os << "SCALARS cell_type int 1\nLOOKUP_TABLE default\n";
    for (size_t i = 0; i < n; ++i) os << static_cast<int>(flags[i]) << "\n";
}

} // namespace hfoam_cht

int main(int argc, char** argv) {
    using namespace hfoam_cht;
    try {
        ChtConfig c = parse_args(argc, argv);
        const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;

        std::vector<uint8_t> flags(n, FLUID);
        std::vector<double> k_host(n, c.k_air);
        std::vector<double> q_host(n, 0.0);

        int periodic_y = 0, parabolic_z = 0;
        int z_bot_fluid = 1, z_top_fluid = c.nz - 2;
        double Q_total_in = 0.0;

        if (c.scene == "shah_london") {
            // Exact Shah & London (1978) Conjugate Parallel-Plate Forced Convection Channel:
            // k in [0, solid_layers-1]: heated solid wall (conductivity k_solid), uniform q'' at k=0
            // k in [solid_layers, nz-2]: forced-air channel (height H = (nz - 1 - solid_layers)*dx)
            // k == nz-1: adiabatic top wall
            // Periodic in y -> exact 2D parallel-plate physics in 3D solver!
            periodic_y = 1;
            parabolic_z = 1;
            z_bot_fluid = c.solid_layers;
            z_top_fluid = c.nz - 2;
            for (int k = 0; k < c.nz; ++k) {
                for (int j = 0; j < c.ny; ++j) {
                    for (int i = 0; i < c.nx; ++i) {
                        size_t idx = (static_cast<size_t>(k) * c.ny + j) * c.nx + i;
                        if (k == c.nz - 1) {
                            flags[idx] = SOLID_ADIABATIC;
                            k_host[idx] = 0.0;
                        } else if (k < c.solid_layers) {
                            if (i == 0) {
                                flags[idx] = SOLID_ADIABATIC;
                                k_host[idx] = 0.0;
                            } else {
                                flags[idx] = SOLID_CONDUCTOR;
                                k_host[idx] = c.k_solid;
                                if (k == 0) {
                                    q_host[idx] = c.q_flux / c.dx;
                                    Q_total_in += c.q_flux * c.dx * c.dx;
                                }
                            }
                        } else {
                            k_host[idx] = c.k_air;
                            if (i == 0) flags[idx] = INLET;
                            else if (i == c.nx - 1) flags[idx] = OUTLET;
                            else flags[idx] = FLUID;
                        }
                    }
                }
            }
        } else if (c.scene == "heatsink") {
            // Industrial 3D Multi-Material CPU Forced-Air Heatsink (Si + TIM + Al Base + 7 Al Fins)
            // Duct walls at j=0, j=ny-1, k=nz-1 are adiabatic; k=0..1 Si die (centered), k=2 TIM,
            // k=3..6 Al base, k=7..28 7 extruded Al fins along x!
            periodic_y = 0;
            parabolic_z = 0;
            int hs_x0 = c.nx / 4, hs_x1 = (3 * c.nx) / 4;
            int hs_y0 = 4, hs_y1 = c.ny - 5;
            int die_x0 = (hs_x0 + hs_x1) / 2 - 8, die_x1 = (hs_x0 + hs_x1) / 2 + 8;
            int die_y0 = c.ny / 2 - 8, die_y1 = c.ny / 2 + 8;
            int die_cells = 0;

            for (int k = 0; k < c.nz; ++k) {
                for (int j = 0; j < c.ny; ++j) {
                    for (int i = 0; i < c.nx; ++i) {
                        size_t idx = (static_cast<size_t>(k) * c.ny + j) * c.nx + i;
                        if (j == 0 || j == c.ny - 1 || k == c.nz - 1) {
                            flags[idx] = SOLID_ADIABATIC; k_host[idx] = 0.0; continue;
                        }
                        if (k == 0 && !(i >= die_x0 && i <= die_x1 && j >= die_y0 && j <= die_y1)) {
                            flags[idx] = SOLID_ADIABATIC; k_host[idx] = 0.0; continue;
                        }
                        bool in_hs_xy = (i >= hs_x0 && i <= hs_x1 && j >= hs_y0 && j <= hs_y1);
                        if (k <= 1 && i >= die_x0 && i <= die_x1 && j >= die_y0 && j <= die_y1) {
                            flags[idx] = SOLID_CONDUCTOR; k_host[idx] = 148.0; // Silicon
                            ++die_cells;
                        } else if (k == 2 && i >= die_x0 && i <= die_x1 && j >= die_y0 && j <= die_y1) {
                            flags[idx] = SOLID_CONDUCTOR; k_host[idx] = 5.0;   // TIM grease
                        } else if (k >= 3 && k <= 6 && in_hs_xy) {
                            flags[idx] = SOLID_CONDUCTOR; k_host[idx] = c.k_solid; // Al base
                        } else if (k >= 7 && k <= 26 && in_hs_xy) {
                            // 7 evenly spaced Al fins (thickness 2 cells)
                            int rel_y = j - hs_y0;
                            int span = hs_y1 - hs_y0;
                            int pitch = std::max(4, span / 6);
                            if ((rel_y % pitch) < 2) {
                                flags[idx] = SOLID_CONDUCTOR; k_host[idx] = c.k_solid;
                            } else {
                                flags[idx] = FLUID; k_host[idx] = c.k_air;
                            }
                        } else if (k < 3) {
                            flags[idx] = SOLID_ADIABATIC; k_host[idx] = 0.0;
                        } else {
                            k_host[idx] = c.k_air;
                            if (i == 0) flags[idx] = INLET;
                            else if (i == c.nx - 1) flags[idx] = OUTLET;
                            else flags[idx] = FLUID;
                        }
                    }
                }
            }
            double q_die = c.power_w / (static_cast<double>(die_cells) * c.dx * c.dx * c.dx);
            for (int k = 0; k <= 1; ++k)
                for (int j = die_y0; j <= die_y1; ++j)
                    for (int i = die_x0; i <= die_x1; ++i) {
                        size_t idx = (static_cast<size_t>(k) * c.ny + j) * c.nx + i;
                        q_host[idx] = q_die;
                    }
            Q_total_in = c.power_w;
        } else {
            throw std::invalid_argument("unknown scene: " + c.scene);
        }

        // Physical-to-lattice velocity scaling:
        // Re = u_in_phys * dx / nu_air == u_in_lu * 1 / nu_lu -> nu_lu = nu_air * (u_in_lu / u_in_phys) / dx
        double u_scale = c.u_in_phys / c.u_in_lu;
        double nu_lu = c.nu_air / (u_scale * c.dx);
        // Keep nu_lu in stable laminar/TRT range [0.005, 0.25]
        if (nu_lu < 0.015) nu_lu = 0.015;
        if (nu_lu > 0.25) nu_lu = 0.25;
        float tau0 = static_cast<float>(3.0 * nu_lu + 0.5);

        // Allocate single-GPU zero-copy buffers
        float *df1 = nullptr, *df2 = nullptr, *dux = nullptr, *duy = nullptr, *duz = nullptr, *drho = nullptr;
        uint8_t* dflags = nullptr;
        double *dT = nullptr, *dk = nullptr, *dq = nullptr;
        cudaMalloc(&df1, static_cast<size_t>(Q) * n * sizeof(float));
        cudaMalloc(&df2, static_cast<size_t>(Q) * n * sizeof(float));
        cudaMalloc(&dux, n * sizeof(float));
        cudaMalloc(&duy, n * sizeof(float));
        cudaMalloc(&duz, n * sizeof(float));
        cudaMalloc(&drho, n * sizeof(float));
        cudaMalloc(&dflags, n);
        cudaMalloc(&dT, n * sizeof(double));
        cudaMalloc(&dk, n * sizeof(double));
        cudaMalloc(&dq, n * sizeof(double));

        std::vector<double> T_host(n, c.t_in);
        cudaMemcpy(dflags, flags.data(), n, cudaMemcpyHostToDevice);
        cudaMemcpy(dT, T_host.data(), n * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(dk, k_host.data(), n * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(dq, q_host.data(), n * sizeof(double), cudaMemcpyHostToDevice);

        const int threads = 256;
        const int blocks = static_cast<int>((n + threads - 1) / threads);

        auto t_start = std::chrono::steady_clock::now();

        // --- Stage 1: GPU LBM Forced-Air Flow ---
        lbm_init_kernel<<<blocks, threads>>>(df1, dflags, c.nx, c.ny, c.nz, n, static_cast<float>(c.u_in_lu));
        for (int s = 0; s < c.lbm_steps; ++s) {
            int wm = (s == c.lbm_steps - 1) ? 1 : 0;
            lbm_pull_trt_kernel<<<blocks, threads>>>(
                df1, df2, dflags, dux, duy, duz, drho,
                c.nx, c.ny, c.nz, n, tau0, static_cast<float>(c.u_in_lu),
                periodic_y, parabolic_z, z_bot_fluid, z_top_fluid, wm);
            std::swap(df1, df2);
        }
        cudaDeviceSynchronize();
        double t_lbm = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

        // --- Stage 2: GPU Conjugate Energy Equation (Zero-Copy Shared VRAM) ---
        // Precompute static 7-point FVM stencil once -> FP32 mixed-precision warmup (80%) -> FP64 exact polish (20%)
        auto t_cht0 = std::chrono::steady_clock::now();
        Stencil64 *dw64_a = nullptr, *dw64_b = nullptr;
        float4 *dw32_a = nullptr, *dw32_b = nullptr;
        float *dT_f = nullptr;
        cudaMalloc(&dw64_a, n * sizeof(Stencil64));
        cudaMalloc(&dw64_b, n * sizeof(Stencil64));
        cudaMalloc(&dw32_a, n * sizeof(float4));
        cudaMalloc(&dw32_b, n * sizeof(float4));
        cudaMalloc(&dT_f, n * sizeof(float));
        cudaMemset(dT_f, 0, n * sizeof(float));
        cudaMemset(dT, 0, n * sizeof(double));

        double rho_cp = c.rho_air * c.cp_air;
        cht_build_stencil_kernel<<<blocks, threads>>>(
            dflags, dk, dq, dux, duy, duz, dw64_a, dw64_b, dw32_a, dw32_b,
            c.nx, c.ny, c.nz, c.dx, u_scale, rho_cp, periodic_y, c.omega_sor);

        dim3 b3(TBX, TBY, TBZ);
        dim3 g3((c.nx + b3.x - 1) / b3.x, (c.ny + b3.y - 1) / b3.y, (c.nz + b3.z - 1) / b3.z);
        cudaStream_t stream;
        cudaStreamCreate(&stream);

        int bicg_iters_used = 0;
        double bicg_rel_res = 0.0;
        if (c.solver == "bicgstab") {
            // Preconditioned BiCGSTAB (6-sweep RB-SOR preconditioner, FP64 exact conservation)
            double *db = nullptr, *dr = nullptr, *drhat = nullptr, *dp = nullptr, *dphat = nullptr;
            double *dv = nullptr, *ds = nullptr, *dshat = nullptr, *dt = nullptr, *dred = nullptr;
            cudaMalloc(&db, n * sizeof(double));
            cudaMalloc(&dr, n * sizeof(double));
            cudaMalloc(&drhat, n * sizeof(double));
            cudaMalloc(&dp, n * sizeof(double));
            cudaMalloc(&dphat, n * sizeof(double));
            cudaMalloc(&dv, n * sizeof(double));
            cudaMalloc(&ds, n * sizeof(double));
            cudaMalloc(&dshat, n * sizeof(double));
            cudaMalloc(&dt, n * sizeof(double));
            cudaMalloc(&dred, 2 * sizeof(double));
            cudaMemsetAsync(dp, 0, n * sizeof(double), stream);
            cudaMemsetAsync(dv, 0, n * sizeof(double), stream);

            cht_extract_rhs_kernel<<<blocks, threads, 0, stream>>>(dw64_b, db, dr, drhat, n);
            auto dot1 = [&](const double* a, const double* b) -> double {
                double h = 0.0;
                cudaMemsetAsync(dred, 0, sizeof(double), stream);
                cht_dot1_kernel<<<blocks, threads, 0, stream>>>(a, b, dred, n);
                cudaMemcpyAsync(&h, dred, sizeof(double), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                return h;
            };
            auto dot2 = [&](const double* t_vec, const double* s_vec, double& ts, double& tt) {
                double h[2] = {0.0, 0.0};
                cudaMemsetAsync(dred, 0, 2 * sizeof(double), stream);
                cht_dot2_kernel<<<blocks, threads, 0, stream>>>(t_vec, s_vec, dred, n);
                cudaMemcpyAsync(h, dred, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                ts = h[0]; tt = h[1];
            };
            // Capture 6-sweep RB-SOR preconditioner into a CUDA Graph for zero launch overhead
            const int pre_sweeps = 6;
            auto make_precond_graph = [&](double* z_buf, const double* rhs_buf) -> cudaGraphExec_t {
                cudaGraph_t g; cudaGraphExec_t ge;
                cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
                cudaMemsetAsync(z_buf, 0, n * sizeof(double), stream);
                for (int sw = 0; sw < pre_sweeps; ++sw) {
                    cht_precond_rbsor_tiled_kernel<<<g3, b3, 0, stream>>>(z_buf, rhs_buf, dw64_a, dw64_b, c.nx, c.ny, c.nz, periodic_y, 0);
                    cht_precond_rbsor_tiled_kernel<<<g3, b3, 0, stream>>>(z_buf, rhs_buf, dw64_a, dw64_b, c.nx, c.ny, c.nz, periodic_y, 1);
                }
                cudaStreamEndCapture(stream, &g);
                cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
                cudaGraphDestroy(g);
                return ge;
            };
            cudaGraphExec_t pre_p = make_precond_graph(dphat, dp);
            cudaGraphExec_t pre_s = make_precond_graph(dshat, ds);

            double b_norm = std::sqrt(std::max(1e-30, dot1(db, db)));
            double rho_old = 1.0, alpha = 1.0, omega = 1.0;
            const int max_bicg = std::min(c.cht_iters, 5000);
            for (int it = 1; it <= max_bicg; ++it) {
                bicg_iters_used = it;
                double rho_new = dot1(drhat, dr);
                if (std::abs(rho_new) < 1e-30) break;
                double beta = (it == 1) ? 0.0 : ((rho_new / rho_old) * (alpha / omega));
                cht_bicg_p_kernel<<<blocks, threads, 0, stream>>>(dp, dr, dv, beta, omega, n);
                cudaGraphLaunch(pre_p, stream);
                cht_spmv_tiled_kernel<<<g3, b3, 0, stream>>>(dphat, dv, dw64_a, dw64_b, c.nx, c.ny, c.nz, periodic_y);
                double rhat_v = dot1(drhat, dv);
                if (std::abs(rhat_v) < 1e-30) break;
                alpha = rho_new / rhat_v;
                cht_bicg_s_kernel<<<blocks, threads, 0, stream>>>(ds, dr, dv, alpha, n);
                cudaGraphLaunch(pre_s, stream);
                cht_spmv_tiled_kernel<<<g3, b3, 0, stream>>>(dshat, dt, dw64_a, dw64_b, c.nx, c.ny, c.nz, periodic_y);
                double ts = 0.0, tt = 0.0;
                dot2(dt, ds, ts, tt);
                omega = (tt > 1e-30) ? (ts / tt) : 0.0;
                cht_bicg_xr_kernel<<<blocks, threads, 0, stream>>>(dT, dr, dphat, dshat, ds, dt, alpha, omega, n);
                rho_old = rho_new;
                if ((it % 10) == 0 || it == max_bicg) {
                    bicg_rel_res = std::sqrt(std::max(0.0, dot1(dr, dr))) / b_norm;
                    if (bicg_rel_res < c.tol) break;
                }
            }
            cudaGraphExecDestroy(pre_p);
            cudaGraphExecDestroy(pre_s);
            cudaFree(db); cudaFree(dr); cudaFree(drhat); cudaFree(dp); cudaFree(dphat);
            cudaFree(dv); cudaFree(ds); cudaFree(dshat); cudaFree(dt); cudaFree(dred);
        } else {
            const int fp32_iters = (c.cht_iters * 4) / 5;
            const int fp64_iters = c.cht_iters - fp32_iters;
            const int batch = 200;

            if (fp32_iters > 0) {
                cudaGraph_t g32; cudaGraphExec_t ge32;
                cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
                for (int b = 0; b < batch; ++b) {
                    cht_sor_precomp_tiled_kernel<float, float4><<<g3, b3, 0, stream>>>(dT_f, dw32_a, dw32_b, c.nx, c.ny, c.nz, periodic_y, 0);
                    cht_sor_precomp_tiled_kernel<float, float4><<<g3, b3, 0, stream>>>(dT_f, dw32_a, dw32_b, c.nx, c.ny, c.nz, periodic_y, 1);
                }
                cudaStreamEndCapture(stream, &g32);
                cudaGraphInstantiate(&ge32, g32, nullptr, nullptr, 0);
                for (int g = 0; g < fp32_iters / batch; ++g) cudaGraphLaunch(ge32, stream);
                for (int rem = 0; rem < (fp32_iters % batch); ++rem) {
                    cht_sor_precomp_tiled_kernel<float, float4><<<g3, b3, 0, stream>>>(dT_f, dw32_a, dw32_b, c.nx, c.ny, c.nz, periodic_y, 0);
                    cht_sor_precomp_tiled_kernel<float, float4><<<g3, b3, 0, stream>>>(dT_f, dw32_a, dw32_b, c.nx, c.ny, c.nz, periodic_y, 1);
                }
                promote_theta_f32_to_f64_kernel<<<blocks, threads, 0, stream>>>(dT_f, dT, n);
                cudaStreamSynchronize(stream);
                cudaGraphExecDestroy(ge32);
                cudaGraphDestroy(g32);
            }

            if (fp64_iters > 0) {
                cudaGraph_t g64; cudaGraphExec_t ge64;
                cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
                for (int b = 0; b < batch; ++b) {
                    cht_sor_precomp_tiled_kernel<double, Stencil64><<<g3, b3, 0, stream>>>(dT, dw64_a, dw64_b, c.nx, c.ny, c.nz, periodic_y, 0);
                    cht_sor_precomp_tiled_kernel<double, Stencil64><<<g3, b3, 0, stream>>>(dT, dw64_a, dw64_b, c.nx, c.ny, c.nz, periodic_y, 1);
                }
                cudaStreamEndCapture(stream, &g64);
                cudaGraphInstantiate(&ge64, g64, nullptr, nullptr, 0);
                for (int g = 0; g < fp64_iters / batch; ++g) cudaGraphLaunch(ge64, stream);
                for (int rem = 0; rem < (fp64_iters % batch); ++rem) {
                    cht_sor_precomp_tiled_kernel<double, Stencil64><<<g3, b3, 0, stream>>>(dT, dw64_a, dw64_b, c.nx, c.ny, c.nz, periodic_y, 0);
                    cht_sor_precomp_tiled_kernel<double, Stencil64><<<g3, b3, 0, stream>>>(dT, dw64_a, dw64_b, c.nx, c.ny, c.nz, periodic_y, 1);
                }
                cudaStreamSynchronize(stream);
                cudaGraphExecDestroy(ge64);
                cudaGraphDestroy(g64);
            }
        }
        (void)bicg_iters_used; (void)bicg_rel_res;

        add_tin_kernel<<<blocks, threads, 0, stream>>>(dT, c.t_in, n);
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
        cudaFree(dw64_a); cudaFree(dw64_b); cudaFree(dw32_a); cudaFree(dw32_b); cudaFree(dT_f);
        double t_cht = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cht0).count();

        // Copy final fields back for quantitative verification
        std::vector<float> ux_h(n), rho_h(n);
        cudaMemcpy(T_host.data(), dT, n * sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(ux_h.data(), dux, n * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(rho_h.data(), drho, n * sizeof(float), cudaMemcpyDeviceToHost);

        // Global energy balance: Q_out = sum_outlet rho_air * cp_air * ux_phys * (T - T_in) * dx^2
        double Q_out = 0.0, mdot_out = 0.0, p_in_avg = 0.0, p_out_avg = 0.0;
        int n_in = 0, n_out = 0;
        double T_max = c.t_in;
        for (size_t idx = 0; idx < n; ++idx) {
            if (flags[idx] == SOLID_CONDUCTOR || flags[idx] == FLUID) T_max = std::max(T_max, T_host[idx]);
        }
        for (int k = 0; k < c.nz; ++k) {
            for (int j = 0; j < c.ny; ++j) {
                size_t id_in = (static_cast<size_t>(k) * c.ny + j) * c.nx + 0;
                size_t id_out = (static_cast<size_t>(k) * c.ny + j) * c.nx + (c.nx - 2);
                if (flags[id_in] == INLET) { p_in_avg += rho_h[id_in]; ++n_in; }
                if (flags[id_out] == FLUID || flags[id_out] == OUTLET) {
                    double u_p = static_cast<double>(ux_h[id_out]) * u_scale;
                    mdot_out += c.rho_air * u_p * c.dx * c.dx;
                    Q_out += rho_cp * u_p * (T_host[id_out] - c.t_in) * c.dx * c.dx;
                    p_out_avg += rho_h[id_out];
                    ++n_out;
                }
            }
        }
        double imbal_pct = (Q_total_in > 0.0) ? (std::abs(Q_out - Q_total_in) / Q_total_in * 100.0) : 0.0;
        double dP_pa = ((p_in_avg / std::max(1, n_in)) - (p_out_avg / std::max(1, n_out))) / 3.0 * c.rho_air * u_scale * u_scale;

        std::cout << std::fixed << std::setprecision(4)
                  << "scene=" << c.scene << " grid=" << c.nx << "x" << c.ny << "x" << c.nz
                  << " solver=" << c.solver << " iters=" << bicg_iters_used << " res=" << std::scientific << std::setprecision(2) << bicg_rel_res << std::fixed << std::setprecision(4) << " t_lbm=" << t_lbm << "s t_cht=" << t_cht << "s"
                  << " Q_in=" << Q_total_in << "W Q_out=" << Q_out << "W imbal=" << imbal_pct << "%"
                  << " T_max=" << T_max << "K dP=" << dP_pa << "Pa";

        if (c.scene == "shah_london") {
            // Evaluate thermally developed Nusselt number at x = 0.85 * Lx
            int ix = static_cast<int>(0.85 * c.nx);
            int jmid = c.ny / 2;
            double H_phys = static_cast<double>(z_top_fluid - z_bot_fluid + 1) * c.dx;
            double Dh = 2.0 * H_phys;
            // Bulk (cup-mixing) temperature T_b = sum(u * T) / sum(u)
            double sum_uT = 0.0, sum_u = 0.0;
            for (int k = z_bot_fluid; k <= z_top_fluid; ++k) {
                size_t id = (static_cast<size_t>(k) * c.ny + jmid) * c.nx + ix;
                double u = static_cast<double>(ux_h[id]) * u_scale;
                sum_uT += u * T_host[id];
                sum_u += u;
            }
            double Tb = sum_uT / std::max(1e-12, sum_u);
            // Exact interface temperature at face between k=solid_layers-1 (solid) and k=solid_layers (fluid)
            double Ts_top = T_host[(static_cast<size_t>(c.solid_layers - 1) * c.ny + jmid) * c.nx + ix];
            double Tf_bot = T_host[(static_cast<size_t>(c.solid_layers) * c.ny + jmid) * c.nx + ix];
            // Harmonic interface temperature: k_s*(Ts_top - T_int) = k_f*(T_int - Tf_bot)
            double T_int = (c.k_solid * Ts_top + c.k_air * Tf_bot) / (c.k_solid + c.k_air);
            double T_base = T_host[(0 * c.ny + jmid) * c.nx + ix];
            double Nu_sim = (c.q_flux * Dh) / (c.k_air * std::max(1e-9, T_int - Tb));
            double Nu_exact = 140.0 / 26.0; // Shah & London (1978) exact = 5.384615
            double nu_err = std::abs(Nu_sim - Nu_exact) / Nu_exact * 100.0;
            double x_pos = (ix + 0.5) * c.dx;
            double u_mean_sim = sum_u / static_cast<double>(z_top_fluid - z_bot_fluid + 1);
            double Tb_exact = c.t_in + c.q_flux * x_pos / (rho_cp * u_mean_sim * H_phys);
            double Tint_exact = Tb_exact + c.q_flux * Dh / (c.k_air * Nu_exact);
            // Cell center k=0 is at z = 0.5*dx, interface is at z = solid_layers*dx -> distance = (solid_layers - 0.5)*dx
            double Tbase_exact = Tint_exact + c.q_flux * ((c.solid_layers - 0.5) * c.dx) / c.k_solid;
            double tbase_err = std::abs(T_base - Tbase_exact) / (Tbase_exact - c.t_in) * 100.0;
            std::cout << " | Nu_sim=" << Nu_sim << " Nu_exact=" << Nu_exact << " Nu_err=" << nu_err << "%"
                      << " | dT_base_sim=" << (T_base - c.t_in) << "K dT_base_exact=" << (Tbase_exact - c.t_in)
                      << "K dT_err=" << tbase_err << "%";
        } else if (c.scene == "heatsink") {
            double R_ja = (T_max - c.t_in) / std::max(1e-9, Q_total_in);
            std::cout << " | R_ja=" << R_ja << "K/W T_j_C=" << (T_max - 273.15) << "C mdot=" << mdot_out << "kg/s";
        }
        std::cout << "\n";

        if (c.save_vtk) {
            write_cht_vtk(c.out_prefix + ".vtk", c.nx, c.ny, c.nz, c.dx, T_host, ux_h, flags, u_scale);
        }

        cudaFree(df1); cudaFree(df2); cudaFree(dux); cudaFree(duy); cudaFree(duz); cudaFree(drho);
        cudaFree(dflags); cudaFree(dT); cudaFree(dk); cudaFree(dq);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
