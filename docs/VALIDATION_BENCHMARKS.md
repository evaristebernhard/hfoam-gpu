# HFOAM Validation Benchmarks & Quantitative Acceptance Criteria

Every HFOAM physics engine must pass **peer-reviewed experimental or exact analytical benchmarks** before being used for commercial client delivery or public GPU benchmark showcases.

---

## 1. Compressible Reactive Flow (`solvers/compressible/`, Business Line C)

- **Reference Paper**: Wu, Y., Rao, S., Zheng, P., Qin, X., Wang, H. X., Chen, B., Yang, Q., & Xu, X. (2025). *Effect of thermal non-equilibrium on the instability of oblique detonation waves.* **Combustion and Flame**, 282, 114530. DOI: `10.1016/j.combustflame.2025.114530`.
- **Benchmark Case**: Table 1 Case 1 — Stoichiometric $\text{H}_2/\text{air}$, $Ma_1 = 7.0$, $T_1 = 300\text{ K}$, $p_1 = 101{,}325\text{ Pa}$, wedge angle $\theta = 33^\circ$ (EQ vs. 2T NEQ).
- **Acceptance Criteria**:
  - Oblique detonation wave angle within $\pm 1.0^\circ$ of paper reference.
  - Initiation length ($x_{\text{ind}}$) trend correctly captures NEQ delay relative to EQ.
  - Peak post-detonation $T$, $T_v$, and $\text{H}_2\text{O}/\text{OH}$ mass fractions match published profiles; zero NaN/negative-pressure states on GPU and CPU.
  - CPU vs. GPU agreement on coarse regression grid: relative $L_2$ error $< 10^{-5}$; restart continuity `0 -> t1 -> t2` vs. `0 -> t2`: relative error $< 10^{-10}$.

---

## 2. Industrial Compressible Cold-Flow Nozzles (`solvers/compressible/`, Business Line B)

- **Reference Papers**:
  1. Hunter, C. A. (1998). *Experimental, Theoretical, and Computational Investigation of Separated Nozzle Flows.* NASA Langley planar convergent-divergent nozzle ($A_e/A_t = 1.8$, $\text{NPR} = 1.6 \text{–} 5.4$).
  2. Papamoschou, D., & Zill, A. (2004) / Xiao et al. (2012). Over-expanded planar C-D nozzle ($A_e/A_t = 1.5$, $\text{NPR} = 1.27 \text{–} 2.4$).
- **Acceptance Criteria**:
  - **Mass Conservation**: $|\dot{m}_{\text{in}} - \dot{m}_{\text{out}}| / \dot{m}_{\text{in}} \le 1.0\%$ at steady state.
  - **Choked Mass Flow**: Within $\pm 2.0\%$ of 1D isentropic choked theoretical $\dot{m}^*$ for ideal dry air ($\gamma = 1.4$).
  - **Shock Location & Wall Pressure**: Wall static pressure $p_w(x)/p_0$ captures the lambda-shock jump location within $\pm 5\%$ of nozzle divergent length and distinguishes symmetric vs. over-expanded separation regimes across NPR.
  - **Engineering Workflow**: End-to-end `STEP/Gmsh .msh -> odw3d_gpu --chem 0 -> patch_stats + wall_forces + plane_probe` runs on a single 8 GB GPU.

---

## 3. Incompressible 3D Aerodynamics & GPU Showcase (`solvers/incompressible/`, Business Lines A & B)

- **Reference Paper 3A (Laminar/Transitional Benchmark)**: Schäfer, M., & Turek, S. (1996). *Benchmark Computations of Laminar Flow Around a Cylinder* (DFG 3D-2Z, $D = 0.1\text{ m}$ in $2.5 \times 0.41 \times 0.41\text{ m}$ channel, $Re = 20$ and $Re = 100$).
  - **Acceptance Criteria**: Drag $C_D$, lift $C_L$, Strouhal number $St$, and channel pressure drop $\Delta p$ fall within published DFG benchmark bounds; CPU vs. GPU relative error $< 10^{-5}$ (FP64).
- **Reference Paper 3B (Automotive Bluff Body — FluidX3D Territory)**: Ahmed, S. R., Ramm, G., & Faltin, G. (1984). *Some Salient Features of the Time-Averaged Ground Vehicle Wake*, SAE Paper 840300 (frontal area $0.112\text{ m}^2$, rear slant $25^\circ$ vs. $35^\circ$).
  - **Acceptance Criteria**:
    - $25^\circ$ slant: $C_D$ within $\pm 8\%$ of measured $0.285 \text{–} 0.299$, capturing C-pillar counter-rotating longitudinal vortices.
    - $35^\circ$ slant: $C_D$ within $\pm 8\%$ of measured $0.260$, capturing full slant separation and drag drop across the critical $30^\circ$ angle.
- **Single-GPU Performance Gate (RTX 5060 Laptop 8 GB)**:
  - FP32 D3Q19 LBM throughput $\ge 300\text{ MLUPS}$ (target $\ge 600\text{ MLUPS}$ after memory coalescing / pull-scheme optimization); zero VRAM overflow up to 90% of free VRAM.

---

## 4. Electronic Thermal Conduction & Multi-Material Spreaders (`solvers/thermal/`, Business Line E)

- **Reference Paper**: Muzychka, Y. S., Culham, J. R., & Yovanovich, M. M. (2003). *Thermal Spreading Resistance of Eccentric Heat Sources on Rectangular Flux Channels*, **ASME Journal of Electronic Packaging**, 125(2), 178–185; and Muzychka, Yovanovich & Culham (2004), *Thermal Spreading Resistance in Compound and Orthotropic Systems* (multi-layer with interfacial TIM resistance).
- **Acceptance Criteria**:
  - **1D Conduction + Convection Limit** ($A_{\text{source}} = A_{\text{base}}$): Exact match ($< 0.1\%$ error) to $R_{1D} = \sum_i \frac{t_i}{k_i A} + \frac{1}{h A}$.
  - **3D Spreading Resistance** ($A_{\text{source}} < A_{\text{base}}$, isotropic aluminum/copper & compound `silicon + tim + copper + aluminum` stack): Total thermal resistance $R_\theta = (T_{\max} - T_\infty)/P$ within $\le 2.0\%$ of Muzychka-Yovanovich analytical series solution on converged grid.
  - **Steady-State Residual**: Red-Black SOR reaches $\max |\Delta T| < 10^{-7}\text{ K}$ with heat balance $|P_{\text{in}} - Q_{\text{conv,out}}| / P_{\text{in}} < 0.5\%$.
  - **Transient Heat-Up**: Lumped-capacitance limit ($Bi \ll 0.1$) matches $T(t) = T_\infty + \frac{P}{hA}(1 - e^{-t/\tau})$ within $\le 1.0\%$.

---

## 5. Software & Single-GPU Commercial Readiness Gates (Cross-Cutting)

| Gate | Requirement |
| :--- | :--- |
| **CLI Strictness** | Every invalid flag, unknown patch, or non-physical value exits non-zero with explicit `stderr` message. |
| **Memory Safety** | `--dry_run 1` predicts VRAM within $\pm 15\%$ and blocks OOM before kernel launch. |
| **Reproducibility** | Every run driven by `case.json`/`case.yaml` emits `perf.json` + exact solver parameters. |
| **CPU/GPU Parity** | Every solver ships matching OpenMP CPU and CUDA GPU executables verified against each other. |
