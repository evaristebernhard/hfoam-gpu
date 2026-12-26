#include "lbm_d3q19.hpp"
#include <chrono>

using namespace hfoam::lbm;

int main(int argc, char** argv) {
    try {
        LbmConfig c = parse_args(argc, argv);
        const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
        std::vector<uint8_t> flags;
        build_scene_flags(c, flags);

        // SoA layout: f[q * n + idx]
        std::vector<real> f(static_cast<size_t>(Q) * n), f_next(static_cast<size_t>(Q) * n);
        std::vector<real> rho(n, real(1)), ux(n, real(0)), uy(n, real(0)), uz(n, real(0));

        // Initialize to equilibrium with gentle uniform flow
        for (size_t idx = 0; idx < n; ++idx) {
            real u0 = (flags[idx] == SOLID) ? real(0) : real(c.u_in);
            ux[idx] = u0;
            real u2 = u0 * u0;
            for (int q = 0; q < Q; ++q) {
                real cu = real(CX[q]) * u0;
                f[static_cast<size_t>(q) * n + idx] = real(W[q]) * (real(1) + real(3) * cu + real(4.5) * cu * cu - real(1.5) * u2);
            }
        }

        const real tau0 = real(3.0 * c.nu + 0.5);
        const real cs2_factor = real(18.0 * c.cs_les * c.cs_les);
        auto t0 = std::chrono::steady_clock::now();

        for (int step = 0; step < c.steps; ++step) {
            #pragma omp parallel for collapse(3)
            for (int k = 0; k < c.nz; ++k) {
                for (int j = 0; j < c.ny; ++j) {
                    for (int i = 0; i < c.nx; ++i) {
                        const size_t idx = (static_cast<size_t>(k) * c.ny + j) * c.nx + i;
                        const uint8_t fl = flags[idx];
                        if (fl == SOLID) {
                            for (int q = 0; q < Q; ++q)
                                f_next[static_cast<size_t>(OPP[q]) * n + idx] = f[static_cast<size_t>(q) * n + idx];
                            continue;
                        }

                        real loc[Q];
                        real r = real(0), vx = real(0), vy = real(0), vz = real(0);
                        for (int q = 0; q < Q; ++q) {
                            real fq = f[static_cast<size_t>(q) * n + idx];
                            loc[q] = fq;
                            r += fq;
                            vx += real(CX[q]) * fq;
                            vy += real(CY[q]) * fq;
                            vz += real(CZ[q]) * fq;
                        }
                        real inv_r = (r > real(1e-6)) ? (real(1) / r) : real(1);
                        vx *= inv_r; vy *= inv_r; vz *= inv_r;

                        if (fl == INLET) { r = real(1); vx = real(c.u_in); vy = real(0); vz = real(0); }
                        else if (fl == OUTLET) { r = real(1); }

                        real u2 = vx * vx + vy * vy + vz * vz;
                        real tau = tau0;
                        if (cs2_factor > real(0)) {
                            real qxx = 0, qyy = 0, qzz = 0, qxy = 0, qxz = 0, qyz = 0;
                            for (int q = 0; q < Q; ++q) {
                                real cu = real(CX[q]) * vx + real(CY[q]) * vy + real(CZ[q]) * vz;
                                real feq = real(W[q]) * r * (real(1) + real(3) * cu + real(4.5) * cu * cu - real(1.5) * u2);
                                real fneq = loc[q] - feq;
                                qxx += real(CX[q] * CX[q]) * fneq;
                                qyy += real(CY[q] * CY[q]) * fneq;
                                qzz += real(CZ[q] * CZ[q]) * fneq;
                                qxy += real(CX[q] * CY[q]) * fneq;
                                qxz += real(CX[q] * CZ[q]) * fneq;
                                qyz += real(CY[q] * CZ[q]) * fneq;
                            }
                            real qmag = std::sqrt(qxx*qxx + qyy*qyy + qzz*qzz + real(2)*(qxy*qxy + qxz*qxz + qyz*qyz));
                            tau = real(0.5) * (tau0 + std::sqrt(tau0 * tau0 + cs2_factor * qmag * inv_r));
                        }
                        real inv_tau = real(1) / tau;

                        for (int q = 0; q < Q; ++q) {
                            real cu = real(CX[q]) * vx + real(CY[q]) * vy + real(CZ[q]) * vz;
                            real feq = real(W[q]) * r * (real(1) + real(3) * cu + real(4.5) * cu * cu - real(1.5) * u2);
                            real post = (fl == INLET) ? feq : (loc[q] - inv_tau * (loc[q] - feq));
                            int ni = i + CX[q], nj = j + CY[q], nk = k + CZ[q];
                            if (ni >= 0 && ni < c.nx && nj >= 0 && nj < c.ny && nk >= 0 && nk < c.nz) {
                                size_t nidx = (static_cast<size_t>(nk) * c.ny + nj) * c.nx + ni;
                                f_next[static_cast<size_t>(q) * n + nidx] = post;
                            }
                        }

                        if (step == c.steps - 1) {
                            rho[idx] = r; ux[idx] = vx; uy[idx] = vy; uz[idx] = vz;
                        }
                    }
                }
            }
            f.swap(f_next);
        }

        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double mlups = (wall_s > 0.0) ? (static_cast<double>(n) * c.steps / wall_s / 1e6) : 0.0;
        if (c.save_vtk) write_vtk(c, rho, ux, uy, uz, flags, c.out_prefix + ".vtk");
        write_perf_json(c, wall_s, mlups, "hfoam_lbm_3d_cpu");
        std::cout << "scene=" << c.scene << " precision=" << kPrecisionName
                  << " cells=" << n << " steps=" << c.steps
                  << " wall=" << wall_s << "s MLUPS=" << mlups << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
