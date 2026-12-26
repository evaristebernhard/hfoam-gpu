#!/usr/bin/env python3
"""
HFOAM Parametric Sweep & Pressure-Drop / Design Optimization Runner (tools/hfoam_sweep.py)

Business Lines B & C:
  - Runs batch parameter sweeps (e.g., inlet total pressure sweep for P-Q / pressure-drop curves,
    Mach/wedge-angle ODW sweeps, or multi-geometry nozzle comparisons) on single GPU
  - Automatically parses solver per-patch stats (mdot, p_avg, pt_avg, Ma_avg) and timing
  - Supports resume (skips already-completed runs) and exports clean CSV + JSON summary

Example spec JSON (sweep_spec.json):
{
  "binary": "./odw3d_gpu",
  "base_args": [
    "--mesh_type", "gmsh", "--mesh_file", "nozzle.msh",
    "--chem", "0", "--tend", "2e-4", "--patch_stats", "1",
    "--bc", "outlet:pressure_outlet:p=101325",
    "--bc", "wall:noslip_wall",
    "--bc", "symmetry:symmetry"
  ],
  "cases": [
    {"id": "pt_2bar", "extra_args": ["--bc", "inlet:total_inlet:pt=200000,tt=300"]},
    {"id": "pt_4bar", "extra_args": ["--bc", "inlet:total_inlet:pt=400000,tt=300"]},
    {"id": "pt_6bar", "extra_args": ["--bc", "inlet:total_inlet:pt=600000,tt=300"]}
  ]
}
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional


PATCH_RE = re.compile(
    r"patch=(\S+)\s+.*?area=([0-9eE.+\-]+).*?mdot=([0-9eE.+\-]+).*?"
    r"p_avg=([0-9eE.+\-]+).*?pt_avg=([0-9eE.+\-]+).*?Ma_avg=([0-9eE.+\-]+)"
)


def parse_solver_output(stdout: str) -> Dict:
    parsed: Dict = {"patches": {}}
    steps_m = re.findall(r"(?<![/\w])steps?=(\d+)", stdout)
    if steps_m:
        parsed["steps"] = int(steps_m[-1])
    ms_m = re.findall(r"ms/step=([0-9eE.+\-]+)", stdout)
    if ms_m:
        parsed["ms_per_step"] = float(ms_m[-1])

    for m in PATCH_RE.finditer(stdout):
        pname = m.group(1)
        parsed["patches"][pname] = {
            "area": float(m.group(2)),
            "mdot": float(m.group(3)),
            "p_avg": float(m.group(4)),
            "pt_avg": float(m.group(5)),
            "Ma_avg": float(m.group(6)),
        }

    # Derived industrial metrics when inlet & outlet patches exist
    if "inlet" in parsed["patches"] and "outlet" in parsed["patches"]:
        pin = parsed["patches"]["inlet"]["p_avg"]
        pout = parsed["patches"]["outlet"]["p_avg"]
        ptin = parsed["patches"]["inlet"]["pt_avg"]
        ptout = parsed["patches"]["outlet"]["pt_avg"]
        min_flow = abs(parsed["patches"]["inlet"]["mdot"])
        mout_flow = abs(parsed["patches"]["outlet"]["mdot"])
        parsed["delta_p_pa"] = round(pin - pout, 4)
        parsed["delta_pt_pa"] = round(ptin - ptout, 4)
        parsed["mdot_in_kg_s"] = min_flow
        parsed["mdot_out_kg_s"] = mout_flow
        if max(min_flow, mout_flow) > 0:
            parsed["mass_imbalance_pct"] = round(
                100.0 * abs(min_flow - mout_flow) / max(min_flow, mout_flow), 4
            )
    return parsed


def run_sweep(spec_path: Path, out_dir: Path, resume: bool = False) -> Dict:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    binary = Path(spec["binary"])
    if not binary.is_absolute():
        binary = (spec_path.parent / binary).resolve()
    base_args: List[str] = list(spec.get("base_args", []))
    cases: List[Dict] = list(spec.get("cases", []))
    if not cases:
        raise SystemExit("Sweep spec contains no cases.")

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: List[Dict] = []

    for case in cases:
        cid = str(case["id"])
        case_dir = out_dir / cid
        case_dir.mkdir(parents=True, exist_ok=True)
        meta_path = case_dir / "result.json"

        if resume and meta_path.exists():
            prev = json.loads(meta_path.read_text(encoding="utf-8"))
            if prev.get("status") == "PASS":
                summary_rows.append(prev)
                print(f"[SKIP/RESUME] {cid}")
                continue

        extra_args = list(case.get("extra_args", []))
        out_prefix = case_dir / cid
        cmd = [str(binary), *base_args, *extra_args, "--out", str(out_prefix)]

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=case_dir, text=True, capture_output=True)
        wall_s = round(time.perf_counter() - t0, 4)
        (case_dir / "stdout.log").write_text(proc.stdout, encoding="utf-8")
        (case_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")

        row: Dict = {
            "id": cid,
            "params": case.get("params", {}),
            "status": "PASS" if proc.returncode == 0 else "FAIL",
            "returncode": proc.returncode,
            "wall_s": wall_s,
        }
        if proc.returncode == 0:
            row.update(parse_solver_output(proc.stdout))
        else:
            row["error_tail"] = proc.stderr.strip()[-300:]

        meta_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
        summary_rows.append(row)
        print(f"[{row['status']}] {cid} ({wall_s}s)")

    # Write flat CSV table for Excel / plotting / AI4Science ingestion
    csv_path = out_dir / "sweep_results.csv"
    param_keys = sorted({k for r in summary_rows for k in r.get("params", {}).keys()})
    fieldnames = [
        "id", "status", "wall_s", "steps", "ms_per_step",
        "mdot_in_kg_s", "mdot_out_kg_s", "mass_imbalance_pct",
        "delta_p_pa", "delta_pt_pa",
        *param_keys,
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=fieldnames)
        w.writeheader()
        for r in summary_rows:
            flat = {k: r.get(k, "") for k in fieldnames if k not in param_keys}
            for pk in param_keys:
                flat[pk] = r.get("params", {}).get(pk, "")
            w.writerow(flat)

    bundle = {
        "spec": str(spec_path),
        "total_cases": len(summary_rows),
        "passed": sum(1 for r in summary_rows if r["status"] == "PASS"),
        "csv_path": str(csv_path),
        "results": summary_rows,
    }
    (out_dir / "sweep_summary.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def main() -> int:
    ap = argparse.ArgumentParser(description="HFOAM Batch Parametric Sweep & P-Q Curve Runner")
    ap.add_argument("--spec", type=Path, required=True, help="JSON sweep specification file")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for sweep results")
    ap.add_argument("--resume", action="store_true", help="Skip cases that already passed")
    args = ap.parse_args()

    bundle = run_sweep(args.spec, args.out_dir, resume=args.resume)
    print(f"Sweep complete: {bundle['passed']}/{bundle['total_cases']} passed -> {bundle['csv_path']}")
    return 0 if bundle["passed"] == bundle["total_cases"] else 1


if __name__ == "__main__":
    sys.exit(main())
