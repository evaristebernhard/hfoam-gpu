#pragma once
// HFOAM 3D Solid Heat Conduction FVM Core (Business Line E — Stage 1)
// Supports multi-material conductivity, localized volumetric heat sources,
// convection / fixed-T / heat-flux / adiabatic BCs, thermal resistance R_theta,
// and standard ASCII VTK output on both CPU (OpenMP) and single NVIDIA GPU.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hfoam::thermal {

struct Material {
    std::string name = "aluminum";
    double k = 237.0;     // W / (m*K)
    double rho = 2700.0;  // kg / m^3
    double cp = 897.0;    // J / (kg*K)
};

inline Material lookup_material(const std::string& name) {
    if (name == "copper" || name == "cu") return {"copper", 401.0, 8960.0, 385.0};
    if (name == "aluminum" || name == "al") return {"aluminum", 237.0, 2700.0, 897.0};
    if (name == "silicon" || name == "si") return {"silicon", 148.0, 2329.0, 700.0};
    if (name == "pcb" || name == "fr4") return {"pcb", 2.5, 1850.0, 1100.0};
    if (name == "tim") return {"tim", 6.0, 2500.0, 1000.0};
    if (name == "steel") return {"steel", 16.0, 7900.0, 500.0};
    throw std::invalid_argument("unknown material: " + name);
}

enum class BcType { Adiabatic = 0, FixedT = 1, HeatFlux = 2, Convection = 3 };

struct FaceBc {
    BcType type = BcType::Adiabatic;
    double value = 300.0; // FixedT: T_wall [K]; HeatFlux: q_in [W/m^2]; Convection: h [W/(m^2*K)]
    double t_inf = 300.0; // Convection ambient temperature [K]
};

struct ThermalConfig {
    int nx = 40, ny = 40, nz = 12;
    double lx = 0.08, ly = 0.08, lz = 0.015; // [m] e.g. 80x80x15 mm heatsink base
    Material mat = lookup_material("aluminum");
    double power_w = 100.0;                  // Total heat source [W]
    double heat_x0 = 0.025, heat_x1 = 0.055; // Heat-source footprint (e.g. 30x30 mm CPU die)
    double heat_y0 = 0.025, heat_y1 = 0.055;
    double heat_z0 = 0.0,   heat_z1 = 0.003;
    double t_init = 300.0;
    double tol = 1e-7;
    int max_iters = 8000;
    double omega = 1.0; // Relaxation factor (1.0 = Jacobi)
    // Faces: 0=-x, 1=+x, 2=-y, 3=+y, 4=-z (bottom), 5=+z (top cooled face)
    FaceBc bc[6] = {
        {BcType::Adiabatic, 0.0, 300.0},
        {BcType::Adiabatic, 0.0, 300.0},
        {BcType::Adiabatic, 0.0, 300.0},
        {BcType::Adiabatic, 0.0, 300.0},
        {BcType::Adiabatic, 0.0, 300.0},
        {BcType::Convection, 450.0, 300.0}, // Top fins equivalent h = 450 W/(m^2*K)
    };
    std::string out_prefix = "thermal_out";
    std::string perf_json;
};

struct ThermalResult {
    int iters = 0;
    double residual = 0.0;
    double t_min = 0.0;
    double t_max = 0.0;
    double t_mean = 0.0;
    double r_theta_k_per_w = 0.0;
    double total_power_w = 0.0;
    double wall_s = 0.0;
    double mcups = 0.0;
};

inline FaceBc parse_bc_spec(const std::string& spec) {
    FaceBc bc;
    if (spec == "adiabatic") {
        bc.type = BcType::Adiabatic;
        return bc;
    }
    auto pos = spec.find(':');
    if (pos == std::string::npos)
        throw std::invalid_argument("invalid thermal BC: " + spec);
    std::string kind = spec.substr(0, pos);
    std::string rest = spec.substr(pos + 1);
    if (kind == "fixed_T") {
        bc.type = BcType::FixedT;
        bc.value = std::stod(rest);
    } else if (kind == "heat_flux") {
        bc.type = BcType::HeatFlux;
        bc.value = std::stod(rest);
    } else if (kind == "convection") {
        bc.type = BcType::Convection;
        auto cpos = rest.find(',');
        if (cpos == std::string::npos)
            throw std::invalid_argument("convection BC requires h,Tinf");
        bc.value = std::stod(rest.substr(0, cpos));
        bc.t_inf = std::stod(rest.substr(cpos + 1));
    } else {
        throw std::invalid_argument("unknown thermal BC type: " + kind);
    }
    return bc;
}

inline ThermalConfig parse_args(int argc, char** argv) {
    ThermalConfig c;
    auto need = [&](int& i) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + argv[i]);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--nx") c.nx = std::stoi(need(i));
        else if (k == "--ny") c.ny = std::stoi(need(i));
        else if (k == "--nz") c.nz = std::stoi(need(i));
        else if (k == "--lx") c.lx = std::stod(need(i));
        else if (k == "--ly") c.ly = std::stod(need(i));
        else if (k == "--lz") c.lz = std::stod(need(i));
        else if (k == "--material") c.mat = lookup_material(need(i));
        else if (k == "--k") c.mat.k = std::stod(need(i));
        else if (k == "--power") c.power_w = std::stod(need(i));
        else if (k == "--t_init") c.t_init = std::stod(need(i));
        else if (k == "--tol") c.tol = std::stod(need(i));
        else if (k == "--max_iters") c.max_iters = std::stoi(need(i));
        else if (k == "--bc_top") c.bc[5] = parse_bc_spec(need(i));
        else if (k == "--bc_bottom") c.bc[4] = parse_bc_spec(need(i));
        else if (k == "--out") c.out_prefix = need(i);
        else if (k == "--perf_json") c.perf_json = need(i);
        else if (k == "--help" || k == "-h") {
            std::cout << "Usage: hfoam_thermal_3d_[cpu|gpu] [--nx N --ny N --nz N --lx L --ly L --lz L "
                         "--material copper|aluminum|silicon|pcb --power W --bc_top convection:450,300 "
                         "--max_iters N --tol E --out prefix --perf_json path]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option: " + k);
        }
    }
    if (c.nx < 2 || c.ny < 2 || c.nz < 2 || c.lx <= 0 || c.ly <= 0 || c.lz <= 0 || c.mat.k <= 0)
        throw std::invalid_argument("invalid grid dimensions or conductivity");
    return c;
}

inline void build_heat_source(const ThermalConfig& c, std::vector<double>& qvol) {
    const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
    qvol.assign(n, 0.0);
    const double dx = c.lx / c.nx, dy = c.ly / c.ny, dz = c.lz / c.nz;
    const double dV = dx * dy * dz;
    std::vector<size_t> hot_cells;
    for (int k = 0; k < c.nz; ++k) {
        double z = (k + 0.5) * dz;
        if (z < c.heat_z0 || z > c.heat_z1) continue;
        for (int j = 0; j < c.ny; ++j) {
            double y = (j + 0.5) * dy;
            if (y < c.heat_y0 || y > c.heat_y1) continue;
            for (int i = 0; i < c.nx; ++i) {
                double x = (i + 0.5) * dx;
                if (x >= c.heat_x0 && x <= c.heat_x1)
                    hot_cells.push_back((static_cast<size_t>(k) * c.ny + j) * c.nx + i);
            }
        }
    }
    if (hot_cells.empty()) {
        // Fallback: center cell on bottom plane
        hot_cells.push_back(static_cast<size_t>(c.ny / 2) * c.nx + (c.nx / 2));
    }
    const double q_density = c.power_w / (static_cast<double>(hot_cells.size()) * dV);
    for (size_t idx : hot_cells) qvol[idx] = q_density;
}

inline void write_vtk(const ThermalConfig& c, const std::vector<double>& T, const std::string& path) {
    std::ofstream os(path);
    const double dx = c.lx / c.nx, dy = c.ly / c.ny, dz = c.lz / c.nz;
    os << "# vtk DataFile Version 3.0\nHFOAM Thermal 3D\nASCII\nDATASET STRUCTURED_POINTS\n";
    os << "DIMENSIONS " << c.nx << " " << c.ny << " " << c.nz << "\n";
    os << "ORIGIN " << 0.5 * dx << " " << 0.5 * dy << " " << 0.5 * dz << "\n";
    os << "SPACING " << dx << " " << dy << " " << dz << "\n";
    os << "POINT_DATA " << T.size() << "\nSCALARS Temperature_K double 1\nLOOKUP_TABLE default\n";
    os << std::setprecision(8);
    for (double v : T) os << v << "\n";
}

inline void write_perf_json(const ThermalConfig& c, const ThermalResult& r, const std::string& binary) {
    if (c.perf_json.empty()) return;
    std::ofstream os(c.perf_json);
    const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
    os << "{\n"
       << "  \"binary\": \"" << binary << "\",\n"
       << "  \"material\": \"" << c.mat.name << "\",\n"
       << "  \"k_W_mK\": " << c.mat.k << ",\n"
       << "  \"n_cells\": " << n << ",\n"
       << "  \"iters\": " << r.iters << ",\n"
       << "  \"residual\": " << r.residual << ",\n"
       << "  \"power_w\": " << r.total_power_w << ",\n"
       << "  \"t_min_k\": " << r.t_min << ",\n"
       << "  \"t_max_k\": " << r.t_max << ",\n"
       << "  \"t_mean_k\": " << r.t_mean << ",\n"
       << "  \"r_theta_k_per_w\": " << r.r_theta_k_per_w << ",\n"
       << "  \"wall_s\": " << r.wall_s << ",\n"
       << "  \"mcups\": " << r.mcups << "\n"
       << "}\n";
}

} // namespace hfoam::thermal
