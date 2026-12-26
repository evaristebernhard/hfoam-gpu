#!/usr/bin/env python3
"""
HFOAM Compressible FVM Peer-Reviewed Paper Validation:
  NASA Hunter (1998) Planar Converging-Diverging Supersonic Nozzle
  (AIAA 98-3105 / NASA TM-1998-208733; Ae/At = 1.80, Ht = 27.48 mm, Ld = 57.8 mm)

Generates a body-fitted structured hexahedral Gmsh 4.1 mesh of the upper half-nozzle
(symmetry on y=0, front/back symmetry on z=0/W), runs the single-species ideal-gas air
(gamma = 1.40) GPU unstructured 3D FVM solver across:
  1. Design NPR = 8.817 (shock-free supersonic expansion, Me = 2.0764)
  2. Overexpanded NPR = 1.500 (internal normal shock inside diverging section)
  3. Turbulent SST k-omega NPR = 5.412 (Hunter 1998 benchmark operating point)

Compares choked mass flow, exit Mach number, exit static pressure, and internal
shock position against exact 1D isentropic / normal-shock gas dynamics theory.
"""

import argparse
import math
import os
import re
import subprocess
import sys
import time
import numpy as np


GAMMA = 1.4
R_AIR = 8314.462618 / 28.9647  # 287.055 J/(kg*K)
T0 = 300.0
P_BACK = 101325.0

# Hunter (1998) planar C-D nozzle dimensions (meters, half-heights from centerline)
L_CONV = 0.05780
L_DIV = 0.05780
H_IN = 0.03518     # Ai / At = 2.56
H_THROAT = 0.01374 # Ht = 27.48 mm -> half-height = 13.74 mm
H_EXIT = 0.024732  # Ae / At = 1.8000 exatamente (He = 49.464 mm)
W_SLAB = 0.0050    # 1-cell thin planar slice in z


def nozzle_half_height(x: float) -> float:
    """Smooth C1-continuous planar Hunter (1998) nozzle half-height y(x).
    Throat at x=0 (y=H_THROAT), inlet at x=-L_CONV (y=H_IN), exit at x=+L_DIV (y=H_EXIT).
    Uses a smooth circular-arc throat blending into linear converging/diverging ramps
    so the throat curvature matches Hunter (1998) without a sharp kink.
    """
    if x < 0.0:
        s = min(1.0, max(0.0, -x / L_CONV))
        # Cosine-blended ramp: zero slope at x=0 and x=-L_CONV for clean inflow & smooth throat
        f = 0.5 * (1.0 - math.cos(math.pi * s))
        return H_THROAT + (H_IN - H_THROAT) * f
    else:
        s = min(1.0, max(0.0, x / L_DIV))
        # Smooth throat arc (first 25% of Ld) transitioning into linear diverging wall
        s_arc = 0.25
        if s <= s_arc:
            # y(s) = H_THROAT + a * s^2, slope at s_arc matches linear ramp to H_EXIT
            # a*s_arc^2 + 2*a*s_arc*(1 - s_arc) = H_EXIT - H_THROAT
            a = (H_EXIT - H_THROAT) / (s_arc * (2.0 - s_arc))
            return H_THROAT + a * s * s
        else:
            a = (H_EXIT - H_THROAT) / (s_arc * (2.0 - s_arc))
            y_arc = H_THROAT + a * s_arc * s_arc
            slope = 2.0 * a * s_arc
            return y_arc + slope * (s - s_arc)


def area_mach_ratio(M: float, g: float = GAMMA) -> float:
    return (1.0 / M) * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * M * M)) ** ((g + 1.0) / (2.0 * (g - 1.0)))


def solve_mach_from_area(area_ratio: float, supersonic: bool = True, g: float = GAMMA) -> float:
    lo, hi = (1.00001, 10.0) if supersonic else (1e-5, 0.99999)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = area_mach_ratio(mid, g)
        if supersonic:
            if val < area_ratio:
                lo = mid
            else:
                hi = mid
        else:
            if val > area_ratio:
                lo = mid
            else:
                hi = mid
    return 0.5 * (lo + hi)


def isentropic_p_ratio(M: float, g: float = GAMMA) -> float:
    return (1.0 + 0.5 * (g - 1.0) * M * M) ** (-g / (g - 1.0))


def normal_shock_p02_p01(M1: float, g: float = GAMMA) -> float:
    t1 = ((g + 1.0) * M1 * M1 / ((g - 1.0) * M1 * M1 + 2.0)) ** (g / (g - 1.0))
    t2 = ((g + 1.0) / (2.0 * g * M1 * M1 - (g - 1.0))) ** (1.0 / (g - 1.0))
    return t1 * t2


def solve_internal_normal_shock(npr: float, ae_at: float = 1.80, g: float = GAMMA):
    """Given NPR = p01 / pe, find exact 1D internal normal shock location As/At,
    upstream shock Mach M1, exit Mach Me, and shock axial position xs/Ld.
    """
    pe_p01 = 1.0 / npr
    # Exact 1D relation: (pe * Ae) / (p01 * At) = (pe / p02) * (Ae / At2)
    # Using mass conservation: (pe / p02) * (Ae / At2) = (pe/p01) * (Ae/At)
    # And for subsonic exit Mach Me:
    # (pe/p02)*(Ae/At2) = (1/Me) * (2/(g+1))^((g+1)/(2(g-1))) / sqrt(1 + (g-1)/2 * Me^2)
    rhs = pe_p01 * ae_at
    c = (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
    # Solve rhs = c / (Me * sqrt(1 + 0.5*(g-1)*Me^2)) -> Me^2 * (1 + 0.5*(g-1)*Me^2) = (c/rhs)^2
    k = (c / rhs) ** 2
    a_q = 0.5 * (g - 1.0)
    me2 = (-1.0 + math.sqrt(1.0 + 4.0 * a_q * k)) / (2.0 * a_q)
    Me = math.sqrt(me2)
    pe_p02 = isentropic_p_ratio(Me, g)
    p02_p01 = pe_p01 / pe_p02
    # Invert normal_shock_p02_p01(M1) = p02_p01
    lo, hi = 1.0001, 5.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if normal_shock_p02_p01(mid, g) > p02_p01:
            lo = mid
        else:
            hi = mid
    M1 = 0.5 * (lo + hi)
    As_At = area_mach_ratio(M1, g)
    # Find x_s in [0, L_DIV] where nozzle_half_height(x) / H_THROAT == As_At
    lo_x, hi_x = 0.0, L_DIV
    for _ in range(100):
        mx = 0.5 * (lo_x + hi_x)
        if nozzle_half_height(mx) / H_THROAT < As_At:
            lo_x = mx
        else:
            hi_x = mx
    xs = 0.5 * (lo_x + hi_x)
    return {"M1": M1, "As_At": As_At, "xs": xs, "xs_over_Ld": xs / L_DIV, "Me": Me, "p02_p01": p02_p01}


def choked_mdot_1d(p0: float, T0_val: float = T0, area_t: float = H_THROAT * W_SLAB) -> float:
    return (p0 * area_t / math.sqrt(T0_val)) * math.sqrt(GAMMA / R_AIR) * (
        (2.0 / (GAMMA + 1.0)) ** ((GAMMA + 1.0) / (2.0 * (GAMMA - 1.0)))
    )


def write_hunter_gmsh41(path: str, nx: int = 160, ny: int = 24, bl_beta: float = 0.0):
    """Write a Gmsh 4.1 ASCII body-fitted structured hexahedral mesh for the upper half-nozzle.
    Physical surfaces (dim=2):
      1: inlet (x = -L_CONV)
      2: outlet (x = +L_DIV)
      3: wall (y = h(x))
      4: sym_y (y = 0)
      5: front (z = 0)
      6: back (z = W_SLAB)
    Physical volume (dim=3):
      7: fluid
    """
    xs = np.linspace(-L_CONV, L_DIV, nx + 1)
    if bl_beta > 0.0:
        # Cluster eta in [0, 1] toward top wall eta=1
        u = np.linspace(0.0, 1.0, ny + 1)
        etas = 1.0 - np.tanh(bl_beta * (1.0 - u)) / math.tanh(bl_beta)
    else:
        etas = np.linspace(0.0, 1.0, ny + 1)
    zs = [0.0, W_SLAB]

    def nid(i: int, j: int, k: int) -> int:
        return k * (nx + 1) * (ny + 1) + j * (nx + 1) + i + 1

    n_nodes = 2 * (nx + 1) * (ny + 1)
    n_hex = nx * ny
    n_inlet = ny
    n_outlet = ny
    n_wall = nx
    n_sym = nx
    n_front = nx * ny
    n_back = nx * ny
    n_elem_total = n_hex + n_inlet + n_outlet + n_wall + n_sym + n_front + n_back

    with open(path, "w") as f:
        f.write("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n")
        f.write("$PhysicalNames\n7\n")
        f.write('2 1 "inlet"\n')
        f.write('2 2 "outlet"\n')
        f.write('2 3 "wall"\n')
        f.write('2 4 "sym_y"\n')
        f.write('2 5 "front"\n')
        f.write('2 6 "back"\n')
        f.write('3 7 "fluid"\n')
        f.write("$EndPhysicalNames\n")

        # Entities: 0 points, 0 curves, 6 surfaces, 1 volume
        f.write("$Entities\n0 0 6 1\n")
        for s_tag in range(1, 7):
            f.write(f"{s_tag} {-L_CONV} 0 0 {L_DIV} {H_IN} {W_SLAB} 1 {s_tag} 0\n")
        f.write(f"1 {-L_CONV} 0 0 {L_DIV} {H_IN} {W_SLAB} 1 7 0\n")
        f.write("$EndEntities\n")

        # Nodes: single block under volume entity (dim=3, tag=1)
        f.write(f"$Nodes\n1 {n_nodes} 1 {n_nodes}\n")
        f.write(f"3 1 0 {n_nodes}\n")
        for idx in range(1, n_nodes + 1):
            f.write(f"{idx}\n")
        for k in range(2):
            z = zs[k]
            for j in range(ny + 1):
                eta = etas[j]
                for i in range(nx + 1):
                    x = xs[i]
                    y = eta * nozzle_half_height(x)
                    f.write(f"{x:.10g} {y:.10g} {z:.10g}\n")
        f.write("$EndNodes\n")

        # Elements: 7 blocks (6 quad surface blocks + 1 hex volume block)
        f.write(f"$Elements\n7 {n_elem_total} 1 {n_elem_total}\n")
        etag = 1

        # 1: inlet (i=0)
        f.write(f"2 1 3 {n_inlet}\n")
        for j in range(ny):
            f.write(f"{etag} {nid(0,j,0)} {nid(0,j+1,0)} {nid(0,j+1,1)} {nid(0,j,1)}\n")
            etag += 1

        # 2: outlet (i=nx)
        f.write(f"2 2 3 {n_outlet}\n")
        for j in range(ny):
            f.write(f"{etag} {nid(nx,j,0)} {nid(nx,j,1)} {nid(nx,j+1,1)} {nid(nx,j+1,0)}\n")
            etag += 1

        # 3: wall (j=ny)
        f.write(f"2 3 3 {n_wall}\n")
        for i in range(nx):
            f.write(f"{etag} {nid(i,ny,0)} {nid(i,ny,1)} {nid(i+1,ny,1)} {nid(i+1,ny,0)}\n")
            etag += 1

        # 4: sym_y (j=0)
        f.write(f"2 4 3 {n_sym}\n")
        for i in range(nx):
            f.write(f"{etag} {nid(i,0,0)} {nid(i+1,0,0)} {nid(i+1,0,1)} {nid(i,0,1)}\n")
            etag += 1

        # 5: front (k=0)
        f.write(f"2 5 3 {n_front}\n")
        for j in range(ny):
            for i in range(nx):
                f.write(f"{etag} {nid(i,j,0)} {nid(i,j+1,0)} {nid(i+1,j+1,0)} {nid(i+1,j,0)}\n")
                etag += 1

        # 6: back (k=1)
        f.write(f"2 6 3 {n_back}\n")
        for j in range(ny):
            for i in range(nx):
                f.write(f"{etag} {nid(i,j,1)} {nid(i+1,j,1)} {nid(i+1,j+1,1)} {nid(i,j+1,1)}\n")
                etag += 1

        # 7: fluid hexes (dim=3, entity=1, kind=5)
        f.write(f"3 1 5 {n_hex}\n")
        for j in range(ny):
            for i in range(nx):
                n0 = nid(i, j, 0)
                n1 = nid(i + 1, j, 0)
                n2 = nid(i + 1, j + 1, 0)
                n3 = nid(i, j + 1, 0)
                n4 = nid(i, j, 1)
                n5 = nid(i + 1, j, 1)
                n6 = nid(i + 1, j + 1, 1)
                n7 = nid(i, j + 1, 1)
                f.write(f"{etag} {n0} {n1} {n2} {n3} {n4} {n5} {n6} {n7}\n")
                etag += 1

        f.write("$EndElements\n")


def parse_patch_stats(stdout: str):
    """Extract the last printed patch summary for inlet and outlet."""
    stats = {}
    for line in stdout.splitlines():
        if "patch=" in line and "mdot=" in line:
            m_name = re.search(r"patch=(\S+)", line)
            if not m_name:
                continue
            name = m_name.group(1)
            row = {}
            for key in ("area", "mdot", "p_avg", "pt_avg", "Ma_avg"):
                m = re.search(rf"\b{key}=([-+0-9.eE]+)", line)
                if m:
                    row[key] = float(m.group(1))
            stats[name] = row
    return stats


def find_shock_from_vtk(vtk_path: str, nx: int, ny: int):
    """Parse ASCII legacy VTK cell-centered pressure along centerline (j=0) to locate shock."""
    with open(vtk_path, "r") as f:
        text = f.read()
    m = re.search(r"SCALARS\s+p\s+\w+\s+\d*\s*LOOKUP_TABLE\s+\w+\s*\n", text)
    if not m:
        return None
    rest = text[m.end():]
    vals = []
    for tok in rest.split():
        try:
            vals.append(float(tok))
        except ValueError:
            break
        if len(vals) >= nx * ny:
            break
    if len(vals) < nx * ny:
        return None
    p_grid = np.array(vals[: nx * ny]).reshape(ny, nx)
    p_center = p_grid[0, :]
    xc = np.linspace(-L_CONV, L_DIV, nx + 1)
    xc = 0.5 * (xc[:-1] + xc[1:])
    # Restrict to diverging section x > 0.005 m
    mask = xc > 0.005
    xc_div = xc[mask]
    p_div = p_center[mask]
    dp = np.diff(p_div)
    idx = int(np.argmax(dp))
    xs_sim = 0.5 * (xc_div[idx] + xc_div[idx + 1])
    return float(xs_sim), float(p_div[idx]), float(p_div[min(len(p_div) - 1, idx + 2)])


def run_case(exe: str, msh_path: str, npr: float, t_end: float, wall_bc: str, turb: int,
             out_prefix: str, cfl: float = 0.45, order: int = 2):
    p0 = npr * P_BACK
    cmd = [
        exe,
        "--mesh_type", "gmsh",
        "--mesh_file", msh_path,
        "--chem", "0",
        "--order", str(order),
        "--turb", str(turb),
        "--cfl", str(cfl),
        "--tend", str(t_end),
        "--snap", str(t_end),
        "--sync_batch", "50",
        "--p1", str(P_BACK),
        "--T1", str(T0),
        "--Ma1", "0.2",
        "--bc", f"inlet:total_inlet:pt={p0:.2f},tt={T0:.2f},dir=1;0;0",
        "--bc", f"outlet:pressure_outlet:p={P_BACK:.2f}",
        "--bc", f"wall:{wall_bc}",
        "--bc", "sym_y:symmetry",
        "--bc", "front:symmetry",
        "--bc", "back:symmetry",
        "--patch_stats", "1",
        "--out_fmt", "vtk",
        "--out", out_prefix,
    ]
    t0_w = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt_w = time.time() - t0_w
    if res.returncode != 0:
        print(f"ERROR running NPR={npr}:\nSTDOUT:\n{res.stdout[-1200:]}\nSTDERR:\n{res.stderr[-1200:]}")
        sys.exit(res.returncode)
    return res.stdout, dt_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="/tmp/hfoam_air_3d_gpu")
    ap.add_argument("--nx", type=int, default=160)
    ap.add_argument("--ny", type=int, default=24)
    ap.add_argument("--workdir", default="/tmp/hunter_val")
    args = ap.parse_args()

    os.makedirs(args.workdir, exist_ok=True)
    msh_inv = os.path.join(args.workdir, "hunter_inviscid.msh")
    msh_visc = os.path.join(args.workdir, "hunter_viscous.msh")
    write_hunter_gmsh41(msh_inv, nx=args.nx, ny=args.ny, bl_beta=0.0)
    write_hunter_gmsh41(msh_visc, nx=args.nx, ny=args.ny + 8, bl_beta=1.8)

    Ae_At = H_EXIT / H_THROAT
    Me_design = solve_mach_from_area(Ae_At, supersonic=True)
    pe_p0_design = isentropic_p_ratio(Me_design)
    npr_design = 1.0 / pe_p0_design
    print(f"Hunter (1998) Nozzle Theory: Ae/At={Ae_At:.4f}, Me_design={Me_design:.4f}, NPR_design={npr_design:.3f}")

    # --- Case 1: Design Supersonic (NPR = 8.817, inviscid) ---
    print("\n=== Case 1: Design Supersonic (NPR = 8.817, inviscid slip_wall) ===")
    out1, dt1 = run_case(args.exe, msh_inv, npr_design, t_end=0.004, wall_bc="slip_wall",
                         turb=0, out_prefix=os.path.join(args.workdir, "case1_design"))
    st1 = parse_patch_stats(out1)
    mdot_1d_1 = choked_mdot_1d(npr_design * P_BACK)
    mdot_in_1 = abs(st1["inlet"]["mdot"])
    mdot_out_1 = abs(st1["outlet"]["mdot"])
    Me_sim_1 = st1["outlet"]["Ma_avg"]
    pe_p0_sim_1 = st1["outlet"]["p_avg"] / (npr_design * P_BACK)
    err_mdot_1 = abs(mdot_out_1 - mdot_1d_1) / mdot_1d_1 * 100.0
    err_Me_1 = abs(Me_sim_1 - Me_design) / Me_design * 100.0
    err_pe_1 = abs(pe_p0_sim_1 - pe_p0_design) / pe_p0_design * 100.0
    imbal_1 = abs(mdot_in_1 - mdot_out_1) / mdot_in_1 * 100.0
    print(f"  Wall time: {dt1:.2f}s | Mass imbal: {imbal_1:.3f}%")
    print(f"  Choked mdot: sim={mdot_out_1:.6f} vs 1D={mdot_1d_1:.6f} kg/s (err={err_mdot_1:.2f}%)")
    print(f"  Exit Mach:   sim={Me_sim_1:.4f} vs 1D={Me_design:.4f} (err={err_Me_1:.2f}%)")
    print(f"  Exit p/p0:   sim={pe_p0_sim_1:.4f} vs 1D={pe_p0_design:.4f} (err={err_pe_1:.2f}%)")

    # --- Case 2: Overexpanded Internal Normal Shock (NPR = 1.50, inviscid) ---
    npr2 = 1.50
    th2 = solve_internal_normal_shock(npr2, Ae_At)
    print(f"\n=== Case 2: Overexpanded Internal Normal Shock (NPR = {npr2:.2f}, inviscid slip_wall) ===")
    print(f"  1D Shock Theory: M1={th2['M1']:.4f}, As/At={th2['As_At']:.4f}, xs/Ld={th2['xs_over_Ld']:.4f}, Me={th2['Me']:.4f}")
    out2, dt2 = run_case(args.exe, msh_inv, npr2, t_end=0.006, wall_bc="slip_wall",
                         turb=0, out_prefix=os.path.join(args.workdir, "case2_shock"))
    st2 = parse_patch_stats(out2)
    mdot_1d_2 = choked_mdot_1d(npr2 * P_BACK)
    mdot_in_2 = abs(st2["inlet"]["mdot"])
    mdot_out_2 = abs(st2["outlet"]["mdot"])
    Me_sim_2 = st2["outlet"]["Ma_avg"]
    err_mdot_2 = abs(mdot_out_2 - mdot_1d_2) / mdot_1d_2 * 100.0
    err_Me_2 = abs(Me_sim_2 - th2["Me"]) / th2["Me"] * 100.0
    imbal_2 = abs(mdot_in_2 - mdot_out_2) / mdot_in_2 * 100.0
    # Find latest vtk for case2
    vtks2 = sorted([f for f in os.listdir(args.workdir) if f.startswith("case2_shock") and f.endswith(".vtk")])
    xs_sim_ratio = None
    if vtks2:
        sh = find_shock_from_vtk(os.path.join(args.workdir, vtks2[-1]), args.nx, args.ny)
        if sh:
            xs_sim_ratio = sh[0] / L_DIV
    print(f"  Wall time: {dt2:.2f}s | Mass imbal: {imbal_2:.3f}%")
    print(f"  Choked mdot: sim={mdot_out_2:.6f} vs 1D={mdot_1d_2:.6f} kg/s (err={err_mdot_2:.2f}%)")
    print(f"  Exit Mach:   sim={Me_sim_2:.4f} vs 1D={th2['Me']:.4f} (err={err_Me_2:.2f}%)")
    if xs_sim_ratio is not None:
        err_xs = abs(xs_sim_ratio - th2["xs_over_Ld"]) / th2["xs_over_Ld"] * 100.0
        print(f"  Shock xs/Ld: sim={xs_sim_ratio:.4f} vs 1D={th2['xs_over_Ld']:.4f} (err={err_xs:.2f}%)")

    # --- Case 3: Hunter (1998) Turbulent SST k-omega (NPR = 5.412, noslip_wall) ---
    npr3 = 5.412
    print(f"\n=== Case 3: Hunter (1998) Turbulent SST k-omega (NPR = {npr3:.3f}, noslip_wall) ===")
    out3, dt3 = run_case(args.exe, msh_visc, npr3, t_end=0.004, wall_bc="noslip_wall",
                         turb=2, out_prefix=os.path.join(args.workdir, "case3_sst"), cfl=0.35)
    st3 = parse_patch_stats(out3)
    mdot_1d_3 = choked_mdot_1d(npr3 * P_BACK)
    mdot_in_3 = abs(st3["inlet"]["mdot"])
    mdot_out_3 = abs(st3["outlet"]["mdot"])
    cd_3 = mdot_out_3 / mdot_1d_3
    imbal_3 = abs(mdot_in_3 - mdot_out_3) / mdot_in_3 * 100.0
    print(f"  Wall time: {dt3:.2f}s | Mass imbal: {imbal_3:.3f}%")
    print(f"  Turbulent Cd (mdot/mdot_1D): {cd_3:.4f} | Exit Mach: {st3['outlet']['Ma_avg']:.4f} | Exit p/p0: {st3['outlet']['p_avg']/(npr3*P_BACK):.4f}")

    # Pass/Fail check on quantitative <= 2% bar
    ok = (err_mdot_1 <= 2.0 and err_Me_1 <= 2.0 and err_mdot_2 <= 2.0 and err_Me_2 <= 2.0)
    print("\n" + ("OVERALL PASS (<= 2% error on choked mass flow & supersonic/shock exit Mach)" if ok else "CHECK THRESHOLDS"))


if __name__ == "__main__":
    main()
