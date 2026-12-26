# HFOAM — Single-GPU Numerical Simulation Engine

Modular, single-GPU CUDA/C++17 numerical simulation engine and Python CLI covering five business lines:

- **HFOAM Benchmark (A)**: Hardware telemetry, MCUPS throughput, CPU vs GPU benchmarking (`python -m hfoam bench`).
- **HFOAM Flow (B)**: 2D/3D compressible cold-flow & turbulent industrial aerodynamics with Gmsh v4.1 `.msh`, named patches (`total_inlet`, `pressure_outlet`, `massflow_inlet`, `noslip_wall`), wall forces, cross-section probes, and P-Q sweeps (`python -m hfoam mesh`, `sweep`).
- **HFOAM Research (C)**: Finite-rate reactive flow with universal Cantera/CHEMKIN CUDA codegen, 2T thermal nonequilibrium, OpenFOAM `polyMesh` import (`python -m hfoam import-foam`), and binary restart checkpoints.
- **HFOAM Visual (D)**: Headless 4K PyVista/VTK numerical Schlieren, Q-Criterion vortex structures, streamlines, and locked-colorbar multi-design comparisons (`python -m hfoam viz`).
- **HFOAM Thermal (E)**: 3D multi-material solid heat conduction GPU/CPU FVM solver with localized heat sources, convection BCs, and thermal resistance calculation (`hfoam_thermal_3d_gpu` / `hfoam_thermal_3d_cpu`).

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for architecture details.

## License

PolyForm Noncommercial License 1.0.0 — free for non-commercial use.
