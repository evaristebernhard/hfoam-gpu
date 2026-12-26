#pragma once
// HFOAM 3D D3Q19 Incompressible LBM Core (Business Lines A, B, E)
// Supports FP32 / FP64 precision toggle (-DHFOAM_LBM_FP32), Smagorinsky LES,
// Zou-He velocity inlet, zero-gradient outlet, bounce-back solid obstacles
// (built-in sphere/cylinder/heatsink-fin presets or raw voxel mask),
// MLUPS throughput telemetry, and standard ASCII VTK output.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hfoam::lbm {

#ifdef HFOAM_LBM_FP32
using real = float;
constexpr const char* kPrecisionName = "fp32";
#else
using real = double;
constexpr const char* kPrecisionName = "fp64";
#endif

constexpr int Q = 19;

// D3Q19 discrete velocity vectors & weights
constexpr int CX[Q]  = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
constexpr int CY[Q]  = {0, 0, 0, 1,-1, 0, 0, 1, 1,-1,-1, 0, 0, 0, 0, 1,-1, 1,-1};
constexpr int CZ[Q]  = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1, 1,-1,-1, 1, 1,-1,-1};
constexpr int OPP[Q] = {0, 2, 1, 4, 3, 6, 5,10, 9, 8, 7,14,13,12,11,18,17,16,15};
constexpr double W[Q] = {
    1.0/3.0,
    1.0/18.0, 1.0/18.0, 1.0/18.0, 1.0/18.0, 1.0/18.0, 1.0/18.0,
    1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0,
    1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0
};

enum CellFlag : uint8_t {
    FLUID = 0,
    SOLID = 1,
    INLET = 2,
    OUTLET = 3
};

struct LbmConfig {
    int nx = 128, ny = 64, nz = 64;
    int steps = 1000;
    double u_in = 0.08;        // Lattice inlet velocity (Ma_lbm = u_in * sqrt(3) < 0.2)
    double nu = 0.01;          // Lattice kinematic viscosity (tau = 3*nu + 0.5)
    double cs_les = 0.16;      // Smagorinsky constant (0 disables LES)
    std::string scene = "cylinder"; // cylinder | sphere | fins | channel
    std::string voxel_mask;         // Optional binary uint8 mask (nx*ny*nz) from stl_voxelize.py
    std::string out_prefix = "lbm_out";
    std::string perf_json;
    int save_vtk = 1;
};

inline LbmConfig parse_args(int argc, char** argv) {
    LbmConfig c;
    auto need = [&](int& i) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + argv[i]);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--nx") c.nx = std::stoi(need(i));
        else if (k == "--ny") c.ny = std::stoi(need(i));
        else if (k == "--nz") c.nz = std::stoi(need(i));
        else if (k == "--steps") c.steps = std::stoi(need(i));
        else if (k == "--u_in") c.u_in = std::stod(need(i));
        else if (k == "--nu") c.nu = std::stod(need(i));
        else if (k == "--les") c.cs_les = std::stod(need(i));
        else if (k == "--scene") c.scene = need(i);
        else if (k == "--voxel_mask") c.voxel_mask = need(i);
        else if (k == "--out") c.out_prefix = need(i);
        else if (k == "--perf_json") c.perf_json = need(i);
        else if (k == "--save_vtk") c.save_vtk = std::stoi(need(i));
        else if (k == "--help" || k == "-h") {
            std::cout << "Usage: hfoam_lbm_3d_[cpu|gpu] [--nx N --ny N --nz N --steps N "
                         "--u_in V --nu NU --les CS --scene cylinder|sphere|fins|channel "
                         "--out prefix --perf_json path --save_vtk 0|1]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option: " + k);
        }
    }
    if (c.nx < 8 || c.ny < 8 || c.nz < 8 || c.steps < 1 || c.nu <= 0.0 || c.u_in < 0.0 || c.u_in >= 0.3)
        throw std::invalid_argument("invalid LBM grid, steps, nu, or u_in (must satisfy 0 <= u_in < 0.3)");
    return c;
}

inline void build_scene_flags(const LbmConfig& c, std::vector<uint8_t>& flags) {
    const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
    flags.assign(n, FLUID);
    if (!c.voxel_mask.empty()) {
        std::ifstream is(c.voxel_mask, std::ios::binary);
        if (!is) throw std::runtime_error("cannot open voxel_mask: " + c.voxel_mask);
        is.read(reinterpret_cast<char*>(flags.data()), static_cast<std::streamsize>(n));
        if (static_cast<size_t>(is.gcount()) != n)
            throw std::runtime_error("voxel_mask size mismatch (expected nx*ny*nz bytes)");
        return;
    }
    const double cx = 0.25 * c.nx, cy = 0.5 * c.ny, cz = 0.5 * c.nz;
    const double rad = 0.14 * std::min(c.ny, c.nz);

    for (int k = 0; k < c.nz; ++k) {
        for (int j = 0; j < c.ny; ++j) {
            for (int i = 0; i < c.nx; ++i) {
                const size_t idx = (static_cast<size_t>(k) * c.ny + j) * c.nx + i;
                if (i == 0) { flags[idx] = INLET; continue; }
                if (i == c.nx - 1) { flags[idx] = OUTLET; continue; }
                if (j == 0 || j == c.ny - 1 || k == 0 || k == c.nz - 1) {
                    flags[idx] = SOLID;
                    continue;
                }
                if (c.scene == "cylinder") {
                    double dx = i - cx, dy = j - cy;
                    if (dx * dx + dy * dy <= rad * rad) flags[idx] = SOLID;
                } else if (c.scene == "sphere") {
                    double dx = i - cx, dy = j - cy, dz = k - cz;
                    if (dx * dx + dy * dy + dz * dz <= rad * rad) flags[idx] = SOLID;
                } else if (c.scene == "fins") {
                    // Electronic heatsink pin-fin array in middle third of duct
                    if (i > c.nx / 4 && i < 3 * c.nx / 4 && k < (2 * c.nz) / 3) {
                        if ((j % 8) < 2) flags[idx] = SOLID;
                    }
                }
            }
        }
    }
}

inline void write_vtk(
    const LbmConfig& c,
    const std::vector<real>& rho,
    const std::vector<real>& ux,
    const std::vector<real>& uy,
    const std::vector<real>& uz,
    const std::vector<uint8_t>& flags,
    const std::string& path
) {
    std::ofstream os(path);
    const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
    os << "# vtk DataFile Version 3.0\nHFOAM D3Q19 LBM\nASCII\nDATASET STRUCTURED_POINTS\n";
    os << "DIMENSIONS " << c.nx << " " << c.ny << " " << c.nz << "\n";
    os << "ORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA " << n << "\n";
    os << "SCALARS rho float 1\nLOOKUP_TABLE default\n";
    for (size_t i = 0; i < n; ++i) os << static_cast<float>(rho[i]) << "\n";
    os << "SCALARS solid int 1\nLOOKUP_TABLE default\n";
    for (size_t i = 0; i < n; ++i) os << (flags[i] == SOLID ? 1 : 0) << "\n";
    os << "VECTORS U float\n";
    for (size_t i = 0; i < n; ++i)
        os << static_cast<float>(ux[i]) << " " << static_cast<float>(uy[i]) << " " << static_cast<float>(uz[i]) << "\n";
}

inline void write_perf_json(const LbmConfig& c, double wall_s, double mlups, const std::string& binary) {
    if (c.perf_json.empty()) return;
    std::ofstream os(c.perf_json);
    const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
    os << "{\n"
       << "  \"binary\": \"" << binary << "\",\n"
       << "  \"precision\": \"" << kPrecisionName << "\",\n"
       << "  \"scene\": \"" << c.scene << "\",\n"
       << "  \"n_cells\": " << n << ",\n"
       << "  \"steps\": " << c.steps << ",\n"
       << "  \"wall_s\": " << wall_s << ",\n"
       << "  \"mlups\": " << mlups << "\n"
       << "}\n";
}

} // namespace hfoam::lbm
