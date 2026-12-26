#include "thermal_3d.hpp"
#include <chrono>

using namespace hfoam::thermal;

static inline double harmonic_k(double k1, double k2) {
    return (k1 + k2 > 0.0) ? (2.0 * k1 * k2 / (k1 + k2)) : 0.0;
}

int main(int argc, char** argv) {
    try {
        ThermalConfig c = parse_args(argc, argv);
        const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
        const size_t stride_z = static_cast<size_t>(c.nx) * c.ny;
        const double dx = c.lx / c.nx, dy = c.ly / c.ny, dz = c.lz / c.nz;
        const double dV = dx * dy * dz;

        std::vector<double> T(n, c.t_init), Tnew(n, c.t_init), qvol, k_field, rhocp;
        build_heat_source(c, qvol);
        build_material_fields(c, k_field, rhocp);

        auto add_bc = [](const FaceBc& bc, double area, double g_half, double& diag, double& rhs) {
            if (bc.type == BcType::FixedT) {
                diag += 2.0 * g_half;
                rhs += 2.0 * g_half * bc.value;
            } else if (bc.type == BcType::HeatFlux) {
                rhs += bc.value * area;
            } else if (bc.type == BcType::Convection) {
                double coeff = 1.0 / (1.0 / (2.0 * g_half) + 1.0 / (bc.value * area));
                diag += coeff;
                rhs += coeff * bc.t_inf;
            }
        };

        auto t0 = std::chrono::steady_clock::now();
        double max_diff = 1.0;
        int iter = 0;

        if (c.transient) {
            const int nsteps = std::max(1, static_cast<int>(std::ceil(c.tend / c.dt)));
            for (iter = 1; iter <= nsteps; ++iter) {
                max_diff = 0.0;
                #pragma omp parallel for collapse(3) reduction(max:max_diff)
                for (int k = 0; k < c.nz; ++k) {
                    for (int j = 0; j < c.ny; ++j) {
                        for (int i = 0; i < c.nx; ++i) {
                            const size_t idx = static_cast<size_t>(k) * stride_z + static_cast<size_t>(j) * c.nx + i;
                            const double kc = k_field[idx];
                            const double cap = rhocp[idx] * dV / c.dt;
                            double diag = cap, rhs = cap * T[idx] + qvol[idx] * dV;

                            if (i > 0) { double g = harmonic_k(kc, k_field[idx - 1]) * (dy * dz) / dx; diag += g; rhs += g * T[idx - 1]; }
                            else add_bc(c.bc[0], dy * dz, kc * (dy * dz) / dx, diag, rhs);
                            if (i + 1 < c.nx) { double g = harmonic_k(kc, k_field[idx + 1]) * (dy * dz) / dx; diag += g; rhs += g * T[idx + 1]; }
                            else add_bc(c.bc[1], dy * dz, kc * (dy * dz) / dx, diag, rhs);

                            if (j > 0) { double g = harmonic_k(kc, k_field[idx - c.nx]) * (dx * dz) / dy; diag += g; rhs += g * T[idx - c.nx]; }
                            else add_bc(c.bc[2], dx * dz, kc * (dx * dz) / dy, diag, rhs);
                            if (j + 1 < c.ny) { double g = harmonic_k(kc, k_field[idx + c.nx]) * (dx * dz) / dy; diag += g; rhs += g * T[idx + c.nx]; }
                            else add_bc(c.bc[3], dx * dz, kc * (dx * dz) / dy, diag, rhs);

                            if (k > 0) { double g = harmonic_k(kc, k_field[idx - stride_z]) * (dx * dy) / dz; diag += g; rhs += g * T[idx - stride_z]; }
                            else add_bc(c.bc[4], dx * dy, kc * (dx * dy) / dz, diag, rhs);
                            if (k + 1 < c.nz) { double g = harmonic_k(kc, k_field[idx + stride_z]) * (dx * dy) / dz; diag += g; rhs += g * T[idx + stride_z]; }
                            else add_bc(c.bc[5], dx * dy, kc * (dx * dy) / dz, diag, rhs);

                            double val = rhs / diag;
                            double diff = std::abs(val - T[idx]);
                            if (diff > max_diff) max_diff = diff;
                            Tnew[idx] = val;
                        }
                    }
                }
                T.swap(Tnew);
            }
        } else {
            // Red-Black SOR steady-state solver
            for (iter = 1; iter <= c.max_iters; ++iter) {
                max_diff = 0.0;
                for (int color = 0; color < 2; ++color) {
                    #pragma omp parallel for collapse(3) reduction(max:max_diff)
                    for (int k = 0; k < c.nz; ++k) {
                        for (int j = 0; j < c.ny; ++j) {
                            for (int i = 0; i < c.nx; ++i) {
                                if (((i + j + k) & 1) != color) continue;
                                const size_t idx = static_cast<size_t>(k) * stride_z + static_cast<size_t>(j) * c.nx + i;
                                const double kc = k_field[idx];
                                double diag = 0.0, rhs = qvol[idx] * dV;

                                if (i > 0) { double g = harmonic_k(kc, k_field[idx - 1]) * (dy * dz) / dx; diag += g; rhs += g * T[idx - 1]; }
                                else add_bc(c.bc[0], dy * dz, kc * (dy * dz) / dx, diag, rhs);
                                if (i + 1 < c.nx) { double g = harmonic_k(kc, k_field[idx + 1]) * (dy * dz) / dx; diag += g; rhs += g * T[idx + 1]; }
                                else add_bc(c.bc[1], dy * dz, kc * (dy * dz) / dx, diag, rhs);

                                if (j > 0) { double g = harmonic_k(kc, k_field[idx - c.nx]) * (dx * dz) / dy; diag += g; rhs += g * T[idx - c.nx]; }
                                else add_bc(c.bc[2], dx * dz, kc * (dx * dz) / dy, diag, rhs);
                                if (j + 1 < c.ny) { double g = harmonic_k(kc, k_field[idx + c.nx]) * (dx * dz) / dy; diag += g; rhs += g * T[idx + c.nx]; }
                                else add_bc(c.bc[3], dx * dz, kc * (dx * dz) / dy, diag, rhs);

                                if (k > 0) { double g = harmonic_k(kc, k_field[idx - stride_z]) * (dx * dy) / dz; diag += g; rhs += g * T[idx - stride_z]; }
                                else add_bc(c.bc[4], dx * dy, kc * (dx * dy) / dz, diag, rhs);
                                if (k + 1 < c.nz) { double g = harmonic_k(kc, k_field[idx + stride_z]) * (dx * dy) / dz; diag += g; rhs += g * T[idx + stride_z]; }
                                else add_bc(c.bc[5], dx * dy, kc * (dx * dy) / dz, diag, rhs);

                                double gs = rhs / diag;
                                double val = (1.0 - c.omega) * T[idx] + c.omega * gs;
                                double diff = std::abs(val - T[idx]);
                                if (diff > max_diff) max_diff = diff;
                                T[idx] = val;
                            }
                        }
                    }
                }
                if (max_diff < c.tol) break;
            }
        }

        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ThermalResult r;
        r.iters = iter;
        r.residual = max_diff;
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
        write_perf_json(c, r, "hfoam_thermal_3d_cpu");

        std::cout << std::fixed << std::setprecision(4)
                  << "mode=" << (c.transient ? "transient" : "steady_sor")
                  << " cells=" << n << " iters=" << r.iters
                  << " res=" << std::scientific << r.residual << std::fixed
                  << " Tmin=" << r.t_min << "K Tmax=" << r.t_max << "K Tmean=" << r.t_mean << "K"
                  << " R_theta=" << r.r_theta_k_per_w << "K/W"
                  << " wall=" << r.wall_s << "s MCUPS=" << r.mcups << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
