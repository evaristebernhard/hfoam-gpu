#pragma once
// HFOAM 3D D3Q19 Incompressible LBM Core (Business Lines A, B, E)
// Supports:
//   - FP16S (shifted FP16 storage + FP32 compute, -DHFOAM_LBM_FP16S), FP32 (-DHFOAM_LBM_FP32), FP64
//   - AA-Pattern single-buffer streaming (half VRAM, FluidX3D-class bandwidth)
//   - Smagorinsky LES subgrid turbulence
//   - Arbitrary STL voxel mask (--voxel_mask) + built-in scenes (cylinder, sphere, fins, channel)
//   - Fan P-Q momentum body-force zone (--fan_box x0,x1,y0,y1,z0,z1 --fan_fx F)
//   - Optional passive scalar temperature advection-diffusion (--thermal_lbm 1) for forced air cooling
//   - Momentum-exchange aerodynamic drag/lift force integration (Fx, Fy, Fz, Cd, Cl)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hfoam::lbm {

#if defined(HFOAM_LBM_FP16S)
using real = float;
constexpr const char* kPrecisionName = "fp16s";
#elif defined(HFOAM_LBM_FP32)
using real = float;
constexpr const char* kPrecisionName = "fp32";
#else
using real = double;
constexpr const char* kPrecisionName = "fp64";
#endif

constexpr int Q = 19;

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
    OUTLET = 3,
    OBSTACLE = 4, // Solid obstacle whose hydrodynamic drag/lift (Cd, Cl) is integrated
    SLIP = 5      // Free-slip wind-tunnel wall
};

struct LbmConfig {
    int nx = 128, ny = 64, nz = 64;
    int steps = 1000;
    double u_in = 0.08;
    double nu = 0.01;
    double cs_les = 0.16;
    std::string scene = "cylinder";
    std::string voxel_mask;
    std::string sdf_file;
    int wall_model = 0;
    int cumulant = 0;
    // Fan P-Q momentum source box in lattice indices
    int fan_enabled = 0;
    int fan_x0 = 0, fan_x1 = 0, fan_y0 = 0, fan_y1 = 0, fan_z0 = 0, fan_z1 = 0;
    double fan_fx = 0.0; // Lattice body force per unit mass along +X
    // Passive scalar thermal convection-diffusion (forced air cooling)
    int thermal_lbm = 0;
    double pr = 0.71;
    double t_in = 300.0;
    double t_solid = 350.0;
    // Output
    std::string out_prefix = "lbm_out";
    std::string perf_json;
    int save_vtk = 1;
    int compute_forces = 0;
    int inlet_parabolic = 0;
    int force_avg_steps = 200;
    double ref_area_override = 0.0;
};

inline void parse_box6(const std::string& s, int& x0, int& x1, int& y0, int& y1, int& z0, int& z1) {
    std::stringstream ss(s);
    char sep;
    if (!(ss >> x0 >> sep >> x1 >> sep >> y0 >> sep >> y1 >> sep >> z0 >> sep >> z1))
        throw std::invalid_argument("invalid --fan_box (expected x0,x1,y0,y1,z0,z1)");
}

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
        else if (k == "--sdf_file") c.sdf_file = need(i);
        else if (k == "--wall_model") c.wall_model = std::stoi(need(i));
        else if (k == "--cumulant") c.cumulant = std::stoi(need(i));
        else if (k == "--fan_box") {
            parse_box6(need(i), c.fan_x0, c.fan_x1, c.fan_y0, c.fan_y1, c.fan_z0, c.fan_z1);
            c.fan_enabled = 1;
        }
        else if (k == "--fan_fx") { c.fan_fx = std::stod(need(i)); c.fan_enabled = 1; }
        else if (k == "--thermal_lbm") c.thermal_lbm = std::stoi(need(i));
        else if (k == "--pr") c.pr = std::stod(need(i));
        else if (k == "--t_in") c.t_in = std::stod(need(i));
        else if (k == "--t_solid") c.t_solid = std::stod(need(i));
        else if (k == "--forces") c.compute_forces = std::stoi(need(i));
        else if (k == "--inlet_profile") c.inlet_parabolic = (need(i) == "parabolic") ? 1 : 0;
        else if (k == "--force_avg_steps") c.force_avg_steps = std::stoi(need(i));
        else if (k == "--ref_area") c.ref_area_override = std::stod(need(i));
        else if (k == "--out") c.out_prefix = need(i);
        else if (k == "--perf_json") c.perf_json = need(i);
        else if (k == "--save_vtk") c.save_vtk = std::stoi(need(i));
        else if (k == "--help" || k == "-h") {
            std::cout << "Usage: hfoam_lbm_3d_[cpu|gpu] [--nx N --ny N --nz N --steps N "
                         "--u_in V --nu NU --les CS --scene cylinder|sphere|fins|channel "
                         "--voxel_mask path --fan_box x0,x1,y0,y1,z0,z1 --fan_fx F "
                         "--thermal_lbm 0|1 --t_in K --t_solid K --forces 0|1 "
                         "--out prefix --perf_json path --save_vtk 0|1]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option: " + k);
        }
    }
    if (c.nx < 8 || c.ny < 8 || c.nz < 8 || c.steps < 2 || c.nu <= 0.0 || c.u_in < 0.0 || c.u_in >= 0.3)
        throw std::invalid_argument("invalid LBM grid, steps (>=2), nu, or u_in (0 <= u_in < 0.3)");
    if (c.steps & 1) ++c.steps; // AA-Pattern finishes cleanly on an even step count
    return c;
}

inline void build_scene_flags(const LbmConfig& c, std::vector<uint8_t>& flags, double& ref_area) {
    const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
    flags.assign(n, FLUID);
    ref_area = 1.0;

    if (!c.voxel_mask.empty()) {
        std::ifstream is(c.voxel_mask, std::ios::binary);
        if (!is) throw std::runtime_error("cannot open voxel_mask: " + c.voxel_mask);
        is.read(reinterpret_cast<char*>(flags.data()), static_cast<std::streamsize>(n));
        if (static_cast<size_t>(is.gcount()) != n)
            throw std::runtime_error("voxel_mask size mismatch (expected nx*ny*nz bytes)");
        // Mark interior solid cells as OBSTACLE for force integration & estimate frontal area
        std::vector<uint8_t> proj(static_cast<size_t>(c.ny) * c.nz, 0);
        for (int k = 1; k < c.nz - 1; ++k)
            for (int j = 1; j < c.ny - 1; ++j)
                for (int i = 1; i < c.nx - 1; ++i) {
                    size_t idx = (static_cast<size_t>(k) * c.ny + j) * c.nx + i;
                    if (flags[idx] == SOLID) {
                        flags[idx] = OBSTACLE;
                        proj[static_cast<size_t>(k) * c.ny + j] = 1;
                    }
                }
        size_t area = 0;
        for (uint8_t v : proj) area += v;
        ref_area = (c.ref_area_override > 0.0) ? c.ref_area_override : std::max(1.0, static_cast<double>(area));
        return;
    }

    const double cx = 0.25 * c.nx, cy = 0.5 * c.ny, cz = 0.5 * c.nz;
    const double rad = 0.14 * std::min(c.ny, c.nz);

    for (int k = 0; k < c.nz; ++k) {
        for (int j = 0; j < c.ny; ++j) {
            for (int i = 0; i < c.nx; ++i) {
                const size_t idx = (static_cast<size_t>(k) * c.ny + j) * c.nx + i;
                if (j == 0 || j == c.ny - 1 || k == 0 || k == c.nz - 1) {
                    flags[idx] = SOLID;
                    continue;
                }
                if (i == 0) { flags[idx] = INLET; continue; }
                if (i == c.nx - 1) { flags[idx] = OUTLET; continue; }
                if (c.scene == "cylinder") {
                    double dx = i - cx, dy = j - cy;
                    if (dx * dx + dy * dy <= rad * rad) flags[idx] = OBSTACLE;
                } else if (c.scene == "sphere") {
                    double dx = i - cx, dy = j - cy, dz = k - cz;
                    if (dx * dx + dy * dy + dz * dz <= rad * rad) flags[idx] = OBSTACLE;
                } else if (c.scene == "fins") {
                    if (i > c.nx / 4 && i < 3 * c.nx / 4 && k < (2 * c.nz) / 3 && (j % 8) < 2)
                        flags[idx] = OBSTACLE;
                }
            }
        }
    }
    if (c.scene == "cylinder") ref_area = 2.0 * rad * (c.nz - 2);
    else if (c.scene == "sphere") ref_area = 3.141592653589793 * rad * rad;
    else ref_area = static_cast<double>(c.ny * c.nz) * 0.25;
    if (c.ref_area_override > 0.0) ref_area = c.ref_area_override;
}

inline void write_vtk(
    const LbmConfig& c,
    const std::vector<real>& rho,
    const std::vector<real>& ux,
    const std::vector<real>& uy,
    const std::vector<real>& uz,
    const std::vector<uint8_t>& flags,
    const std::vector<float>* temp,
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
    for (size_t i = 0; i < n; ++i) os << ((flags[i] == SOLID || flags[i] == OBSTACLE) ? 1 : 0) << "\n";
    if (temp && temp->size() == n) {
        os << "SCALARS Temperature_K float 1\nLOOKUP_TABLE default\n";
        for (size_t i = 0; i < n; ++i) os << (*temp)[i] << "\n";
    }
    os << "VECTORS U float\n";
    for (size_t i = 0; i < n; ++i)
        os << static_cast<float>(ux[i]) << " " << static_cast<float>(uy[i]) << " " << static_cast<float>(uz[i]) << "\n";
}

inline void write_perf_json(
    const LbmConfig& c, double wall_s, double mlups,
    double vram_mb, double cd, double cl, const std::string& binary
) {
    if (c.perf_json.empty()) return;
    std::ofstream os(c.perf_json);
    const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
    os << "{\n"
       << "  \"binary\": \"" << binary << "\",\n"
       << "  \"precision\": \"" << kPrecisionName << "\",\n"
       << "  \"streaming\": \"aa_pattern_single_buffer\",\n"
       << "  \"scene\": \"" << c.scene << "\",\n"
       << "  \"n_cells\": " << n << ",\n"
       << "  \"steps\": " << c.steps << ",\n"
       << "  \"wall_s\": " << wall_s << ",\n"
       << "  \"mlups\": " << mlups << ",\n"
       << "  \"vram_mb\": " << vram_mb << ",\n"
       << "  \"cd\": " << cd << ",\n"
       << "  \"cl\": " << cl << "\n"
       << "}\n";
}

} // namespace hfoam::lbm
