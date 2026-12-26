#!/usr/bin/env python3
"""
HFOAM Automated Design Optimizer (python/hfoam/optimize.py)

Business Lines B, C, E:
  - Drives HFOAM solvers (compressible, thermal, LBM) via SciPy Powell / Nelder-Mead
    or Latin-Hypercube + local polish to optimize industrial KPIs:
      * minimize pressure drop (delta_p_pa) or total pressure loss (delta_pt_pa)
      * minimize thermal resistance (r_theta_k_per_w) or peak temperature (t_max_k)
      * match target mass flow rate (mdot_in_kg_s)
  - Logs every evaluation to opt_history.csv and opt_best.json
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import minimize

from .hfoam_sweep import parse_solver_output


def eval_objective(
    x: np.ndarray,
    spec: Dict[str, Any],
    out_dir: Path,
    history: List[Dict[str, Any]],
) -> float:
    eval_id = len(history) + 1
    case_dir = out_dir / f"eval_{eval_id:04d}"
    case_dir.mkdir(parents=True, exist_ok=True)

    params = {}
    for val, pdef in zip(x, spec["parameters"]):
        lo, hi = float(pdef["min"]), float(pdef["max"])
        params[pdef["name"]] = float(np.clip(val, lo, hi))

    binary = Path(spec["binary"])
    cmd = [str(binary)]
    for arg in spec.get("args_template", []):
        cmd.append(str(arg).format(**params, out_dir=str(case_dir), eval_id=eval_id))

    perf_path = case_dir / "perf.json"
    if spec.get("append_perf_json", True) and "--perf_json" not in cmd:
        cmd += ["--perf_json", str(perf_path)]

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=case_dir, text=True, capture_output=True)
    wall_s = round(time.perf_counter() - t0, 4)

    metrics: Dict[str, Any] = {}
    if proc.returncode == 0:
        metrics.update(parse_solver_output(proc.stdout))
        if perf_path.exists():
            metrics.update(json.loads(perf_path.read_text(encoding="utf-8")))

    obj_cfg = spec["objective"]
    metric_name = obj_cfg["metric"]
    sense = obj_cfg.get("sense", "minimize")
    target = obj_cfg.get("target", None)

    if proc.returncode != 0 or metric_name not in metrics:
        obj_val = 1e18
    else:
        raw = float(metrics[metric_name])
        if target is not None:
            obj_val = abs(raw - float(target))
        else:
            obj_val = raw if sense == "minimize" else -raw

    row = {
        "eval_id": eval_id,
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "objective": obj_val,
        "metric_value": metrics.get(metric_name, ""),
        "wall_s": wall_s,
        **params,
    }
    history.append(row)
    print(f"[opt #{eval_id:03d}] {row['status']} {metric_name}={row['metric_value']} obj={obj_val:.6g} params={params}")
    return obj_val


def run_optimization(spec_path: Path, out_dir: Path) -> Dict[str, Any]:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    pdefs = spec["parameters"]
    x0 = np.array([float(p.get("init", 0.5 * (p["min"] + p["max"]))) for p in pdefs], dtype=float)
    bounds = [(float(p["min"]), float(p["max"])) for p in pdefs]
    method = spec.get("method", "Powell")
    maxfev = int(spec.get("max_evals", 25))

    history: List[Dict[str, Any]] = []
    res = minimize(
        eval_objective,
        x0,
        args=(spec, out_dir, history),
        method=method,
        bounds=bounds if method in {"Powell", "L-BFGS-B", "TNC", "SLSQP"} else None,
        options={"maxfev": maxfev},
    )

    best = min(history, key=lambda r: r["objective"]) if history else {}
    csv_path = out_dir / "opt_history.csv"
    if history:
        with csv_path.open("w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)

    summary = {
        "spec": str(spec_path),
        "method": method,
        "total_evals": len(history),
        "converged": bool(res.success),
        "best": best,
        "history_csv": str(csv_path),
    }
    (out_dir / "opt_best.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="HFOAM Automated Design Optimizer")
    ap.add_argument("--spec", type=Path, required=True, help="Optimization JSON spec")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    args = ap.parse_args()
    summary = run_optimization(args.spec, args.out_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
