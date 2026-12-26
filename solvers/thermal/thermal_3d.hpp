#pragma once
// HFOAM 3D Multi-Material Solid Heat Conduction FVM Core (Business Line E — Stage 2)
// Features:
//   - Multi-material vertical layer stacks (--stack "silicon:0.001,tim:0.0002,copper:0.004,aluminum:0.010")
//     with harmonic-mean interface conductivity for exact TIM contact thermal resistance
//   - Built-in material library (copper, aluminum, silicon, pcb, tim, steel)
//   - Localized volumetric heat source (e.g. CPU/GPU die footprint)
//   - Red-Black SOR steady-state acceleration (--omega 1.85) + explicit/implicit transient heat-up (--transient 1)
//   - Analytical spreading resistance / thermal resistance R_theta = (T_max - T_ref) / P [K/W]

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

struct LayerSpec {
    Material mat;
    double thickness = 0.0; // [m]
};

enum class BcType { Adiabatic = 0, FixedT = 1, HeatFlux = 2, Convection = 3 };

struct FaceBc {
    BcType type = BcType::Adiabatic;
    double value = 300.0;
    double t_inf = 300.0;
};

struct ThermalConfig {
    int nx = 40, ny = 40, nz = 16;
    double lx = 0.08, ly = 0.08, lz = 0.015;
    Material mat = lookup_material("aluminum");
    std::vector<LayerSpec> stack;            // Optional multi-material Z-stack (bottom -> top)
    double power_w = 100.0;
    double heat_x0 = 0.025, heat_x1 = 0.055;
    double heat_y0 = 0.025, heat_y1 = 0.055;
    double heat_z0 = 0.0,   heat_z1 = 0.002;
    double t_init = 300.0;
    double tol = 1e-7;
    int max_iters = 6000;
    double omega = 1.75;                     // Red-Black SOR relaxation (1.0 = Gauss-Seidel/Jacobi)
    int transient = 0;                       // 0 = steady-state SOR, 1 = transient heat-up
    double dt = 0.01;                        // Transient timestep [s]
    double tend = 5.0;                       // Transient end time [s]
    FaceBc bc[6] = {
        {BcType::Adiabatic, 0.0, 300.0},
        {BcType::Adiabatic, 0.0, 300.0},
        {BcType::Adiabatic, 0.0, 300.0},
        {BcType::Adiabatic, 0.0, 300.0},
        {BcType::Adiabatic, 0.0, 300.0},
        {BcType::Convection, 450.0, 300.0},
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
    if (spec == "adiabatic") { bc.type = BcType::Adiabatic; return bc; }
    auto pos = spec.find(':');
    if (pos == std::string::npos) throw std::invalid_argument("invalid thermal BC: " + spec);
    std::string kind = spec.substr(0, pos), rest = spec.substr(pos + 1);
    if (kind == "fixed_T") { bc.type = BcType::FixedT; bc.value = std::stod(rest); }
    else if (kind == "heat_flux") { bc.type = BcType::HeatFlux; bc.value = std::stod(rest); }
    else if (kind == "convection") {
        bc.type = BcType::Convection;
        auto cpos = rest.find(',');
        if (cpos == std::string::npos) throw std::invalid_argument("convection BC requires h,Tinf");
        bc.value = std::stod(rest.substr(0, cpos));
        bc.t_inf = std::stod(rest.substr(cpos + 1));
    } else throw std::invalid_argument("unknown thermal BC type: " + kind);
    return bc;
}

inline std::vector<LayerSpec> parse_stack(const std::string& spec, double& total_lz) {
    std::vector<LayerSpec> layers;
    std::stringstream ss(spec);
    std::string item;
    double sum_z = 0.0;
    while (std::getline(ss, item, ',')) {
        auto pos = item.find(':');
        if (pos == std::string::npos) throw std::invalid_argument("invalid stack item: " + item);
        LayerSpec ls;
        ls.mat = lookup_material(item.substr(0, pos));
        ls.thickness = std::stod(item.substr(pos + 1));
        if (ls.thickness <= 0.0) throw std::invalid_argument("layer thickness must be > 0");
        sum_z += ls.thickness;
        layers.push_back(ls);
    }
    if (layers.empty()) throw std::invalid_argument("empty --stack");
    total_lz = sum_z;
    return layers;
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
        else if (k == "--stack") c.stack = parse_stack(need(i), c.lz);
        else if (k == "--k") c.mat.k = std::stod(need(i));
        else if (k == "--power") c.power_w = std::stod(need(i));
        else if (k == "--t_init") c.t_init = std::stod(need(i));
        else if (k == "--tol") c.tol = std::stod(need(i));
        else if (k == "--max_iters") c.max_iters = std::stoi(need(i));
        else if (k == "--omega") c.omega = std::stod(need(i));
        else if (k == "--transient") c.transient = std::stoi(need(i));
        else if (k == "--dt") c.dt = std::stod(need(i));
        else if (k == "--tend") c.tend = std::stod(need(i));
        else if (k == "--bc_top") c.bc[5] = parse_bc_spec(need(i));
        else if (k == "--bc_bottom") c.bc[4] = parse_bc_spec(need(i));
        else if (k == "--out") c.out_prefix = need(i);
        else if (k == "--perf_json") c.perf_json = need(i);
        else if (k == "--help" || k == "-h") {
            std::cout << "Usage: hfoam_thermal_3d_[cpu|gpu] [--nx N --ny N --nz N --lx L --ly L --lz L "
                         "--material copper|aluminum|silicon|pcb --stack silicon:0.001,tim:0.0002,copper:0.005 "
                         "--power W --omega 1.75 --transient 0|1 --dt S --tend S --bc_top convection:450,300 "
                         "--out prefix --perf_json path]\n";
            std::exit(0);
        } else throw std::invalid_argument("unknown option: " + k);
    }
    if (c.nx < 2 || c.ny < 2 || c.nz < 2 || c.lx <= 0 || c.ly <= 0 || c.lz <= 0 || c.omega <= 0 || c.omega >= 2.0)
        throw std::invalid_argument("invalid grid dimensions, conductivity, or SOR omega (0 < omega < 2)");
    return c;
}

inline void build_material_fields(const ThermalConfig& c, std::vector<double>& k_field, std::vector<double>& rhocp) {
    const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
    k_field.assign(n, c.mat.k);
    rhocp.assign(n, c.mat.rho * c.mat.cp);
    if (c.stack.empty()) return;

    const double dz = c.lz / c.nz;
    for (int k = 0; k < c.nz; ++k) {
        double z = (k + 0.5) * dz;
        double acc = 0.0;
        const Material* chosen = &c.stack.back().mat;
        for (const auto& ls : c.stack) {
            acc += ls.thickness;
            if (z <= acc) { chosen = &ls.mat; break; }
        }
        for (int j = 0; j < c.ny; ++j)
            for (int i = 0; i < c.nx; ++i) {
                size_t idx = (static_cast<size_t>(k) * c.ny + j) * c.nx + i;
                k_field[idx] = chosen->k;
                rhocp[idx] = chosen->rho * chosen->cp;
            }
    }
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
    if (hot_cells.empty())
        hot_cells.push_back(static_cast<size_t>(c.ny / 2) * c.nx + (c.nx / 2));
    const double q_density = c.power_w / (static_cast<double>(hot_cells.size()) * dV);
    for (size_t idx : hot_cells) qvol[idx] = q_density;
}

inline void write_vtk(const ThermalConfig& c, const std::vector<double>& T, const std::vector<double>& k_field, const std::string& path) {
    std::ofstream os(path);
    const double dx = c.lx / c.nx, dy = c.ly / c.ny, dz = c.lz / c.nz;
    os << "# vtk DataFile Version 3.0\nHFOAM Thermal 3D\nASCII\nDATASET STRUCTURED_POINTS\n";
    os << "DIMENSIONS " << c.nx << " " << c.ny << " " << c.nz << "\n";
    os << "ORIGIN " << 0.5 * dx << " " << 0.5 * dy << " " << 0.5 * dz << "\n";
    os << "SPACING " << dx << " " << dy << " " << dz << "\n";
    os << "POINT_DATA " << T.size() << "\nSCALARS Temperature_K double 1\nLOOKUP_TABLE default\n";
    os << std::setprecision(8);
    for (double v : T) os << v << "\n";
    os << "SCALARS Conductivity_WmK double 1\nLOOKUP_TABLE default\n";
    for (double v : k_field) os << v << "\n";
}

inline void write_perf_json(const ThermalConfig& c, const ThermalResult& r, const std::string& binary) {
    if (c.perf_json.empty()) return;
    std::ofstream os(c.perf_json);
    const size_t n = static_cast<size_t>(c.nx) * c.ny * c.nz;
    os << "{\n"
       << "  \"binary\": \"" << binary << "\",\n"
       << "  \"mode\": \"" << (c.transient ? "transient" : "steady_sor") << "\",\n"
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
