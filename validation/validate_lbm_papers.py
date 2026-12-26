#!/usr/bin/env python3
"""
HFOAM LBM Authoritative Paper Validation Suite:
  1. Ahmed, Ramm & Faltin (1984), SAE 840300:
     3D Ahmed Body (25 deg vs 35 deg rear slant angle, LES Smagorinsky Cs=0.16)
     Reference: Cd(25 deg) ~ 0.285-0.299, Cd(35 deg) ~ 0.260 (post-critical drag drop)
  2. Schafer & Turek (1996), DFG 3D Cylinder Benchmark (Re = 20):
     Exact channel aspect ratio 2.5 x 0.41 x 0.41 m, cylinder D = 0.1 m at (0.5, 0.20)
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import numpy as np

FLUID, SOLID, INLET, OUTLET = 0, 1, 2, 3


def build_ahmed_mask(nx: int, ny: int, nz: int, slant_deg: float, path: str) -> dict:
    """Exact SAE 840300 Ahmed Body proportions voxelized into (nz, ny, nx) uint8 mask."""
    # Physical dimensions (meters): L=1.044, W=0.389, H=0.288, clearance=0.050, slant_len=0.222
    # Domain: X in [-1.2, 3.8] (5.0 m), Y in [-0.75, 0.75] (1.5 m), Z in [0.0, 1.2] (1.2 m)
    x = np.linspace(-1.2, 3.8, nx, dtype=np.float32)
    y = np.linspace(-0.75, 0.75, ny, dtype=np.float32)
    z = np.linspace(0.0, 1.2, nz, dtype=np.float32)
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")

    L, W, H, g = 1.044, 0.389, 0.288, 0.050
    slant_len = 0.222
    phi = math.radians(slant_deg)
    dx_slant = slant_len * math.cos(phi)
    dz_slant = slant_len * math.sin(phi)
    x_slant_start = L - dx_slant

    # Main box with rounded front nose (r = 0.10 m) and rear slant
    in_x = (X >= 0.0) & (X <= L)
    in_y = np.abs(Y) <= (0.5 * W)
    in_z = (Z >= g) & (Z <= g + H)

    # Slant plane cut at rear top
    z_top = np.where(
        X > x_slant_start,
        (g + H) - (X - x_slant_start) * math.tan(phi),
        g + H,
    )
    body = in_x & in_y & (Z >= g) & (Z <= z_top)

    # Rounded front edges (radius R=0.10 m at x < 0.10)
    R = 0.10
    front_zone = (X >= 0.0) & (X < R)
    # Trim top/bottom front corners
    top_corner = front_zone & (Z > g + H - R) & (((X - R) ** 2 + (Z - (g + H - R)) ** 2) > R ** 2)
    bot_corner = front_zone & (Z < g + R) & (((X - R) ** 2 + (Z - (g + R)) ** 2) > R ** 2)
    side_corner = front_zone & (np.abs(Y) > 0.5 * W - R) & (((X - R) ** 2 + (np.abs(Y) - (0.5 * W - R)) ** 2) > R ** 2)
    body = body & (~top_corner) & (~bot_corner) & (~side_corner)

    flags = np.full((nz, ny, nx), FLUID, dtype=np.uint8)
    flags[:, :, 0] = INLET
    flags[:, :, -1] = OUTLET
    flags[0, :, :] = SOLID  # ground plane
    flags[-1, :, :] = SOLID
    flags[:, 0, :] = SOLID
    flags[:, -1, :] = SOLID
    flags[body] = SOLID

    flags.tofile(path)
    return {
        "slant_deg": slant_deg,
        "body_cells": int(body.sum()),
        "dx_m": float(5.0 / (nx - 1)),
    }


def build_dfg_cylinder_mask(nx: int, ny: int, nz: int, path: str) -> dict:
    """Schafer & Turek (1996) DFG 3D-1Z/2Z channel: 2.5 x 0.41 x 0.41 m, D=0.1 m at (0.5, 0.20)."""
    x = np.linspace(0.0, 2.5, nx, dtype=np.float32)
    y = np.linspace(0.0, 0.41, ny, dtype=np.float32)
    z = np.linspace(0.0, 0.41, nz, dtype=np.float32)
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")

    cyl = ((X - 0.5) ** 2 + (Y - 0.20) ** 2) <= (0.05 ** 2)
    flags = np.full((nz, ny, nx), FLUID, dtype=np.uint8)
    flags[:, :, 0] = INLET
    flags[:, :, -1] = OUTLET
    flags[0, :, :] = SOLID
    flags[-1, :, :] = SOLID
    flags[:, 0, :] = SOLID
    flags[:, -1, :] = SOLID
    flags[cyl] = SOLID
    flags.tofile(path)
    dx = 2.5 / (nx - 1)
    D_lu = 0.1 / dx
    return {"D_lu": float(D_lu), "cyl_cells": int(cyl.sum())}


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
        # 1. DFG 3D Cylinder (Schafer & Turek 1996, Re=20)
        print("=== 1. Schafer & Turek (1996) DFG 3D Cylinder (Re=20, 250x42x42) ===")
        nx, ny, nz = 250, 42, 42
        mask_dfg = os.path.join(td, "dfg_cyl.bin")
        info = build_dfg_cylinder_mask(nx, ny, nz, mask_dfg)
        u_in = 0.04
        nu = u_in * info["D_lu"] / 20.0  # Re = U*D/nu = 20
        r_dfg = run_lbm(exe, [
            "--scene", "dfg_3d_cyl", "--voxel_mask", mask_dfg,
            "--nx", str(nx), "--ny", str(ny), "--nz", str(nz),
            "--u_in", f"{u_in:.5f}", "--nu", f"{nu:.6f}", "--les", "0",
            "--steps", "3000"
        ])
        print(f"  DFG Re=20 (D_lu={info['D_lu']:.1f}): Cd={r_dfg['cd']:.3f}, Cl={r_dfg['cl']:.4f}, MLUPS={r_dfg['mlups']:.1f}")

        # 2. Ahmed Body (1984) 25 deg vs 35 deg slant (256x96x80, LES=0.16)
        print("=== 2. Ahmed, Ramm & Faltin (1984) SAE 840300 (25 deg vs 35 deg, 256x96x80, LES) ===")
        ax, ay, az = 256, 96, 80
        results = {}
        for deg in (25.0, 35.0):
            mpath = os.path.join(td, f"ahmed_{int(deg)}.bin")
            build_ahmed_mask(ax, ay, az, deg, mpath)
            r = run_lbm(exe, [
                "--scene", f"ahmed_{int(deg)}deg", "--voxel_mask", mpath,
                "--nx", str(ax), "--ny", str(ay), "--nz", str(az),
                "--u_in", "0.08", "--nu", "0.002", "--les", "0.16",
                "--steps", "4000"
            ])
            results[deg] = r
            print(f"  Ahmed {int(deg)} deg: Cd={r['cd']:.3f}, Cl={r['cl']:.3f}, VRAM={r['vram_mb']:.1f}MB, MLUPS={r['mlups']:.1f}")

        cd25, cd35 = results[25.0]["cd"], results[35.0]["cd"]
        print(f"  Drag Delta (Cd25 - Cd35) = {cd25 - cd35:+.3f} (SAE 840300 ref: Cd25~0.285-0.299, Cd35~0.260)")


if __name__ == "__main__":
    main()
