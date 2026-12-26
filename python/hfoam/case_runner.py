#!/usr/bin/env python3
"""
Unified HFOAM Case Configuration Runner (python/hfoam/case_runner.py)

P0 Architectural Contract:
  A single declarative JSON/YAML case file drives every solver & business line
  (Benchmark, Industrial Flow, Research, Thermal) with reproducible parameters,
  automatic pre-flight VRAM check, and structured metrics.json output.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_case_config(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
            return yaml.safe_load(text)
        except ImportError as exc:
            raise SystemExit(
                "PyYAML is required for .yaml configs (pip install pyyaml), or use .json"
            ) from exc
    return json.loads(text)


def build_solver_command(cfg: Dict[str, Any], bin_dir: Path, case_dir: Path, dry_run: bool = False) -> List[str]:
    solver = cfg.get("solver", "odw3d_gpu")
    binary = bin_dir / solver
    cmd: List[str] = [str(binary)]

    mesh = cfg.get("mesh", {})
    if "type" in mesh:
        cmd += ["--mesh_type", str(mesh["type"])]
    if "file" in mesh:
        mpath = Path(mesh["file"])
        if not mpath.is_absolute():
            mpath = (case_dir / mpath).resolve()
        cmd += ["--mesh_file", str(mpath)]
    for k in ("nx", "ny", "nz", "dx"):
        if k in mesh:
            cmd += [f"--{k}", str(mesh[k])]

    physics = cfg.get("physics", {})
    if "mode" in physics:
        cmd += ["--mode", str(physics["mode"])]
    if "chem" in physics:
        cmd += ["--chem", "1" if physics["chem"] else "0"]
    if "turb" in physics:
        cmd += ["--turb", str(physics["turb"])]
    if "noslip" in physics:
        cmd += ["--noslip", "1" if physics["noslip"] else "0"]

    time_cfg = cfg.get("time", {})
    if "tend" in time_cfg:
        cmd += ["--tend", str(time_cfg["tend"])]
    if "cfl" in time_cfg:
        cmd += ["--cfl", str(time_cfg["cfl"])]
    if "max_steps" in time_cfg:
        cmd += ["--max_steps", str(time_cfg["max_steps"])]
    if "snap_interval" in time_cfg:
        cmd += ["--snap_interval", str(time_cfg["snap_interval"])]

    # Named boundary patches
    for patch_name, bc_spec in cfg.get("boundaries", {}).items():
        if isinstance(bc_spec, str):
            cmd += ["--bc", f"{patch_name}:{bc_spec}"]
        elif isinstance(bc_spec, dict):
            btype = bc_spec["type"]
            kv = [f"{k}={v}" for k, v in bc_spec.items() if k != "type"]
            spec_str = f"{patch_name}:{btype}" + (":" + ",".join(kv) if kv else "")
            cmd += ["--bc", spec_str]

    # Engineering probes & reliability options (v0.3)
    probes = cfg.get("probes", {})
    if probes.get("patch_stats"):
        cmd += ["--patch_stats", "1"]
    if probes.get("wall_forces"):
        cmd += ["--wall_forces", "1"]
    if probes.get("check_conservation"):
        cmd += ["--check_conservation", "1"]
    for plane in probes.get("planes", []):
        cmd += ["--plane_probe", f"{plane['name']}:{plane['axis']}={plane['coord']}"]

    # Output & restart
    out_cfg = cfg.get("output", {})
    out_dir = Path(out_cfg.get("dir", "results"))
    if not out_dir.is_absolute():
        out_dir = (case_dir / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_cfg.get("prefix", cfg.get("name", "run"))
    cmd += ["--out", str(out_dir / prefix)]
    if "format" in out_cfg:
        cmd += ["--out_fmt", str(out_cfg["format"])]
    if out_cfg.get("perf_json"):
        cmd += ["--perf_json", str(out_dir / out_cfg["perf_json"])]

    restart = cfg.get("restart", {})
    if "load" in restart:
        cmd += ["--restart_load", str((case_dir / restart["load"]).resolve())]
    if "save" in restart:
        cmd += ["--restart_save", str((out_dir / restart["save"]).resolve())]

    if dry_run:
        cmd += ["--dry_run", "1"]

    # Extra passthrough flags
    for tok in cfg.get("extra_args", []):
        cmd.append(str(tok))

    return cmd


def run_case(config_path: Path, bin_dir: Path, dry_run: bool = False, print_only: bool = False) -> int:
    cfg = load_case_config(config_path)
    case_dir = config_path.resolve().parent
    cmd = build_solver_command(cfg, bin_dir=bin_dir, case_dir=case_dir, dry_run=dry_run)

    if print_only:
        print(" ".join(cmd))
        return 0

    binary = Path(cmd[0])
    if not binary.exists():
        raise SystemExit(f"Solver binary not found: {binary}. Build first with CMake/make.")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=case_dir)
    elapsed = time.perf_counter() - t0
    print(f"[hfoam] finished exit={proc.returncode} wall={elapsed:.3f}s")
    return proc.returncode
