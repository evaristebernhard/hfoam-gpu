#!/usr/bin/env python3
"""
HFOAM Unified Command-Line Interface (python/hfoam/cli.py)

Single entry point across all 5 studio business lines:
  hfoam run <case.json|yaml>     Run a declarative simulation case (Flow / Research / Thermal)
  hfoam mesh ...                 CAD (STEP/STL) -> Gmsh v4.1 + quality + VRAM pre-flight
  hfoam import-foam ...          OpenFOAM polyMesh -> Gmsh v4.1 converter
  hfoam sweep ...                Parametric sweep & P-Q / pressure-drop curve driver
  hfoam viz ...                  PyVista/VTK scientific visualization & multi-design compare
  hfoam bench ...                Single-GPU hardware benchmark & MCUPS report
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import case_runner


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="hfoam",
        description="HFOAM Single-GPU Numerical Simulation Studio CLI",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a declarative case.json or case.yaml simulation")
    p_run.add_argument("config", type=Path, help="Path to case.json or case.yaml")
    p_run.add_argument("--bin-dir", type=Path, default=Path("build"), help="Directory containing compiled binaries")
    p_run.add_argument("--dry-run", action="store_true", help="Run solver VRAM & BC pre-flight only")
    p_run.add_argument("--print-cmd", action="store_true", help="Print resolved solver command and exit")

    # Delegate subcommands cleanly to specialized modules
    for name, help_text in [
        ("mesh", "CAD/parametric geometry -> Gmsh v4.1 .msh & VRAM pre-flight"),
        ("import-foam", "Convert OpenFOAM constant/polyMesh -> Gmsh v4.1 .msh"),
        ("sweep", "Run batch parametric sweep & pressure-drop curves"),
        ("viz", "PyVista/VTK scientific visualization & multi-design compare"),
        ("bench", "Single-GPU benchmark suite & MCUPS report"),
        ("optimize", "Automated SciPy multi-parameter design optimization"),
        ("voxelize", "Voxelize client STL into 3D LBM uint8 solid mask"),
    ]:
        p = sub.add_parser(name, help=help_text, add_help=False)
        p.add_argument("rest", nargs=argparse.REMAINDER)

    args = ap.parse_args(argv)

    if args.command == "run":
        return case_runner.run_case(
            args.config, bin_dir=args.bin_dir, dry_run=args.dry_run, print_only=args.print_cmd
        )

    dispatch = {
        "mesh": "cad_to_msh",
        "import-foam": "openfoam_to_msh",
        "sweep": "hfoam_sweep",
        "viz": "hfoam_viz",
        "bench": "hfoam_bench",
        "optimize": "optimize",
        "voxelize": "stl_voxelize",
    }
    mod_name = dispatch[args.command]
    mod = __import__(f"{__package__}.{mod_name}", fromlist=["main"])
    old_argv = sys.argv
    try:
        sys.argv = [f"hfoam {args.command}", *args.rest]
        return int(mod.main() or 0)
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    sys.exit(main())
