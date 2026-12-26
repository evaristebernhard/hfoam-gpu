#!/usr/bin/env python3
"""
STL -> 3D LBM Voxel Mask Generator (python/hfoam/stl_voxelize.py)

Voxelizes any client STL (Ahmed body, heatsink, valve, UAV) into a compact uint8
binary mask (0=FLUID, 1=SOLID, 2=INLET, 3=OUTLET) consumable directly by
hfoam_lbm_3d_gpu / hfoam_lbm_3d_cpu.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def voxelize_stl(stl_path: Path, nx: int, ny: int, nz: int, pad_ratio: float, out_bin: Path) -> dict:
    try:
        import pyvista as pv  # type: ignore
    except ImportError as exc:
        raise SystemExit("pyvista is required for STL voxelization (pip install pyvista)") from exc

    surf = pv.read(str(stl_path))
    xmin, xmax, ymin, ymax, zmin, zmax = surf.bounds
    dx, dy, dz = xmax - xmin, ymax - ymin, zmax - zmin
    # Domain box with upstream/downstream wind-tunnel padding along +X
    bx0 = xmin - pad_ratio * dx
    bx1 = xmax + 2.5 * pad_ratio * dx
    by0 = ymin - pad_ratio * dy
    by1 = ymax + pad_ratio * dy
    bz0 = zmin - pad_ratio * dz
    bz1 = zmax + pad_ratio * dz

    xs = np.linspace(bx0, bx1, nx)
    ys = np.linspace(by0, by1, ny)
    zs = np.linspace(bz0, bz1, nz)
    grid = pv.RectilinearGrid(xs, ys, zs)
    sel = grid.select_enclosed_points(surf, tolerance=1e-6, check_surface=False)
    inside = np.asarray(sel["SelectedPoints"], dtype=np.uint8).reshape((nz, ny, nx))

    flags = np.zeros((nz, ny, nx), dtype=np.uint8)
    flags[inside > 0] = 1  # SOLID
    flags[:, 0, :] = 1
    flags[:, -1, :] = 1
    flags[0, :, :] = 1
    flags[-1, :, :] = 1
    flags[:, :, 0] = 2     # INLET
    flags[:, :, -1] = 3    # OUTLET

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    flags.tofile(out_bin)
    return {
        "stl": str(stl_path),
        "out_mask": str(out_bin),
        "dims": [nx, ny, nz],
        "solid_cells": int(np.sum(flags == 1)),
        "fluid_cells": int(np.sum(flags == 0)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Voxelize STL into HFOAM LBM uint8 mask")
    ap.add_argument("--stl", type=Path, required=True)
    ap.add_argument("--nx", type=int, default=160)
    ap.add_argument("--ny", type=int, default=80)
    ap.add_argument("--nz", type=int, default=80)
    ap.add_argument("--pad", type=float, default=0.8, help="Wind-tunnel padding ratio")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    info = voxelize_stl(args.stl, args.nx, args.ny, args.nz, args.pad, args.out)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
