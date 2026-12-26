#!/usr/bin/env python3
"""
HFOAM LBM Authoritative Paper Validation Suite:
  1. Schafer & Turek (1996), DFG 3D-1Z Cylinder Benchmark (Re = 20):
     Exact 2.5 x 0.41 x 0.41 m channel, parabolic Poiseuille inlet, D = 0.1 m at (0.50, 0.20).
     Published reference: Cd in [6.05, 6.25] (midpoint 6.185), Cl in [0.008, 0.010].
  2. Ahmed, Ramm & Faltin (1984), SAE 840300:
     3D Ahmed Body (25 deg vs 35 deg rear slant, free-slip tunnel walls, TRT + Smagorinsky LES).
     Published reference: Cd(25 deg) ~ 0.285-0.299, Cd(35 deg) ~ 0.260 (post-critical drag drop).
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import numpy as np

FLUID, SOLID, INLET, OUTLET, OBSTACLE, SLIP = 0, 1, 2, 3, 4, 5


def build_dfg_cylinder_mask(nx: int, ny: int, nz: int, path: str) -> dict:
    """Schafer & Turek (1996) DFG 3D-1Z: fluid occupies j in [1, ny-2], k in [1, nz-2] -> H = 0.41 m."""
    H_lu = ny - 2
    dx = 0.41 / H_lu
    # Cell-center coordinates in meters (halfway bounce-back places walls at j=0.5 and j=ny-1.5)
    x = (np.arange(nx, dtype=np.float32) - 0.5) * dx
    y = (np.arange(ny, dtype=np.float32) - 0.5) * dx
    z = (np.arange(nz, dtype=np.float32) - 0.5) * dx
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")

    cyl = ((X - 0.50) ** 2 + (Y - 0.20) ** 2) <= (0.05 ** 2)
    flags = np.full((nz, ny, nx), FLUID, dtype=np.uint8)
    flags[:, :, 0] = INLET
    flags[:, :, -1] = OUTLET
    flags[0, :, :] = SOLID
    flags[-1, :, :] = SOLID
    flags[:, 0, :] = SOLID
    flags[:, -1, :] = SOLID
    flags[cyl] = SOLID
    flags.tofile(path)

    D_lu = 0.10 / dx
    ref_area = D_lu * H_lu
    return {"D_lu": float(D_lu), "H_lu": float(H_lu), "ref_area": float(ref_area), "dx": float(dx)}


def build_ahmed_mask(nx: int, ny: int, nz: int, slant_deg: float, path: str) -> dict:
    """Exact SAE 840300 Ahmed Body with free-slip wind-tunnel side/top walls."""
    # Uniform dx across all axes for undistorted geometry
    Lx = 4.8  # X in [-1.0, 3.8]
    dx = Lx / (nx - 1)
    Ly = dx * (ny - 1)
    Lz = dx * (nz - 1)

    x = -1.0 + np.arange(nx, dtype=np.float32) * dx
    y = -0.5 * Ly + np.arange(ny, dtype=np.float32) * dx
    z = np.arange(nz, dtype=np.float32) * dx
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")

    L, W, H, g = 1.044, 0.389, 0.288, 0.050
    slant_len = 0.222
    phi = math.radians(slant_deg)
    x_slant_start = L - slant_len * math.cos(phi)

    in_x = (X >= 0.0) & (X <= L)
    in_y = np.abs(Y) <= (0.5 * W)
    z_top = np.where(
        X > x_slant_start,
        (g + H) - (X - x_slant_start) * math.tan(phi),
        g + H,
    )
    body = in_x & in_y & (Z >= g) & (Z <= z_top)

    # Rounded front edges (R = 0.10 m)
    R = 0.10
    front = (X >= 0.0) & (X < R)
    top_c = front & (Z > g + H - R) & (((X - R) ** 2 + (Z - (g + H - R)) ** 2) > R ** 2)
    bot_c = front & (Z < g + R) & (((X - R) ** 2 + (Z - (g + R)) ** 2) > R ** 2)
    side_c = front & (np.abs(Y) > 0.5 * W - R) & (((X - R) ** 2 + (np.abs(Y) - (0.5 * W - R)) ** 2) > R ** 2)
    body = body & (~top_c) & (~bot_c) & (~side_c)

    flags = np.full((nz, ny, nx), FLUID, dtype=np.uint8)
    flags[0, :, :] = SLIP   # moving wind-tunnel belt floor
    flags[-1, :, :] = SLIP  # freestream tunnel ceiling
    flags[:, 0, :] = SLIP   # freestream tunnel side wall
    flags[:, -1, :] = SLIP  # freestream tunnel side wall
    flags[:, :, 0] = INLET
    flags[:, :, -1] = OUTLET
    flags[body] = SOLID
    flags.tofile(path)

    ref_area_lu = (W * H) / (dx * dx)
    return {"slant_deg": slant_deg, "dx": float(dx), "L_lu": float(L / dx), "ref_area": float(ref_area_lu)}


def run_lbm(exe: str, args: list) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        jpath = tf.name
    try:
        cmd = [exe] + args + ["--forces", "1", "--save_vtk", "0", "--perf_json", jpath]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("  GPU:", res.stdout.strip())
        with open(jpath) as f:
            return json.load(f)
    finally:
        if os.path.exists(jpath):
            os.remove(jpath)


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else "/tmp/lbm_aa_fp16s"
    if not os.path.exists(exe):
        print(f"Binary not found: {exe}")
        sys.exit(1)

    with tempfile.TemporaryDirectory() as td:
        # 1. Schafer & Turek (1996) DFG 3D-1Z (Re = 20, parabolic Poiseuille inlet, D = 20 lu)
        print("=== 1. Schafer & Turek (1996) DFG 3D-1Z (Re=20, Parabolic Inlet, 502x84x84, D=20lu) ===")
        nx, ny, nz = 502, 84, 84
        mask_dfg = os.path.join(td, "dfg_3d1z.bin")
        info = build_dfg_cylinder_mask(nx, ny, nz, mask_dfg)
        u_mean = 0.015  # U_max = 2.25 * 0.035 = 0.07875 (Ma < 0.14, low compressibility error!)
        nu = u_mean * info["D_lu"] / 20.0  # Re = U_mean * D / nu = 20.0
        r_dfg = run_lbm(exe, [
            "--scene", "dfg_3d_1z", "--voxel_mask", mask_dfg,
            "--nx", str(nx), "--ny", str(ny), "--nz", str(nz),
            "--u_in", f"{u_mean:.6f}", "--nu", f"{nu:.6f}", "--les", "0",
            "--inlet_profile", "parabolic",
            "--ref_area", f"{info['ref_area']:.4f}",
            "--force_avg_steps", "400",
            "--steps", "24000"
        ])
        cd_ref_mid = 6.185  # Schafer & Turek (1996) reference band [6.05, 6.25], high-res FEM = 6.1853
        err_dfg = abs(r_dfg["cd"] - cd_ref_mid) / cd_ref_mid * 100.0
        in_band = (6.05 <= r_dfg["cd"] <= 6.25)
        print(f"  DFG 3D-1Z Result: Cd={r_dfg['cd']:.4f} (ref [6.05, 6.25], FEM=6.185, err={err_dfg:.2f}%), Cl={r_dfg['cl']:.4f} (ref [0.008, 0.010]), in_band={in_band}")

        # 2. Ahmed Body (1984) 25 deg vs 35 deg (384x128x80, free-slip tunnel, TRT + LES)
        print("=== 2. Ahmed, Ramm & Faltin (1984) SAE 840300 (25 deg vs 35 deg, 384x128x80, Free-Slip + TRT-LES) ===")
        ax, ay, az = 384, 128, 80
        results = {}
        for deg in (25.0, 35.0):
            mpath = os.path.join(td, f"ahmed_{int(deg)}.bin")
            ainfo = build_ahmed_mask(ax, ay, az, deg, mpath)
            r = run_lbm(exe, [
                "--scene", f"ahmed_{int(deg)}deg", "--voxel_mask", mpath,
                "--nx", str(ax), "--ny", str(ay), "--nz", str(az),
                "--u_in", "0.08", "--nu", "0.001", "--les", "0.16",
                "--ref_area", f"{ainfo['ref_area']:.4f}",
                "--force_avg_steps", "1000",
                "--steps", "6000"
            ])
            results[deg] = r
            print(f"  Ahmed {int(deg)} deg (L_lu={ainfo['L_lu']:.1f}, Re_L={0.08*ainfo['L_lu']/0.001:.0f}): Cd={r['cd']:.4f}, Cl={r['cl']:.4f}, VRAM={r['vram_mb']:.1f}MB, MLUPS={r['mlups']:.1f}")

        cd25, cd35 = results[25.0]["cd"], results[35.0]["cd"]
        print(f"  Ahmed Drag Delta (Cd25 - Cd35) = {cd25 - cd35:+.4f} (SAE 840300 ref: Cd25~0.285-0.299, Cd35~0.260)")


if __name__ == "__main__":
    main()
