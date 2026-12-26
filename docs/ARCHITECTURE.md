# HFOAM Studio Architecture

HFOAM is a single-GPU numerical simulation engine and engineering workflow suite built around three studio service lines:

1. **GPU Simulation** — Industrial compressible gas flow (nozzles, valves, manifolds, blow-off jets) and electronic thermal management.
2. **GPU Acceleration** — Custom CUDA/C++ solver development, scientific code porting, and CPU/GPU accuracy & speedup verification.
3. **Scientific Visualization** — Headless 4K numerical Schlieren, Q-Criterion vortex structures, streamlines, and locked-colorbar multi-design comparisons.

## Design Principles

- **Single-GPU First**: Every data structure, memory estimator, and kernel targets a single workstation/consumer NVIDIA GPU (e.g., 8–24 GB VRAM). No MPI or cluster complexity.
- **Decoupled Physics Kernels, Unified Contracts**:
  - Each physical solver (`solvers/compressible/`, future `solvers/thermal/`, future `solvers/incompressible/`) keeps its own optimal GPU memory layout with zero virtual-dispatch overhead.
  - All solvers share four clean contracts:
    1. **Mesh Contract**: Gmsh v4.1 ASCII `.msh` (STEP/STL and OpenFOAM `polyMesh` convert into `.msh`).
    2. **Case Contract**: Declarative `case.json` / `case.yaml` driven by `python -m hfoam run`.
    3. **Output Contract**: Standard VTK/VTU field snapshots + structured JSON telemetry (`perf_json`, patch stats, wall forces, plane probes).
    4. **Reliability Contract**: Pre-flight VRAM dry-run, mesh Jacobian audit, binary restart checkpoints, global conservation checks, and strict CLI validation.

## Repository Layout

```text
hfoam-gpu/
├── CMakeLists.txt           # CMake CUDA/C++17 build & CTest registration
├── core/                    # Shared C++/CUDA infrastructure (Gmsh reader, restart I/O, probes, reliability)
├── solvers/
│   ├── compressible/        # 2D & 3D compressible + finite-rate reactive FVM GPU/CPU solvers
│   └── thermal/             # Reserved for P4 solid heat conduction / CHT solver
├── mechanisms/              # Cantera YAML & CHEMKIN chemical mechanisms (air_1sp.yaml, H2/air, ...)
├── python/hfoam/            # Unified Python CLI & engineering workflow toolkit
├── examples/                # Declarative industrial & research case templates
├── tests/                   # Automated GPU/CPU regression & validation suites
└── docs/                    # Architecture, validation benchmarks, delivery specs
```

## Roadmap (P0–P5)

- **P0 (Foundation)**: Modular repository layout, CMake + CTest, unified `case.json`/`case.yaml` runner, Gmsh v4.1 + OpenFOAM import, restart, probes, conservation, VRAM dry-run.
- **P1 (A + D)**: Standardized single-GPU Benchmark suite (`hfoam bench`) + PyVista/VTK 4K scientific visualization (`hfoam viz`).
- **P2 (B — Industrial Flow)**: Compressible cold-flow nozzles, valves, manifolds, pressure-drop P-Q sweeps (`hfoam sweep`), wall roughness, SST validation.
- **P3 (C — Research & Customization)**: Python API / `pybind11` hooks, custom source terms, Optuna Bayesian optimization, AI4Science dataset export.
- **P4 (E — Thermal)**: 3D multi-material solid conduction -> forced air cooling -> conjugate heat transfer (CHT).
- **P5 (Productization)**: Packaging, licensing, and optional desktop workbench.
