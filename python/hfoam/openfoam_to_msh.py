#!/usr/bin/env python3
"""
OpenFOAM constant/polyMesh -> Gmsh v4.1 ASCII .msh Converter (tools/openfoam_to_msh.py)

Business Line C (OpenFOAM Case Import):
  Converts standard ASCII OpenFOAM polyMesh directories (points, faces, owner,
  neighbour, boundary) containing tetrahedra (4-face), pyramids (5-face),
  prisms/wedges (5-face), and hexahedra (6-face) directly into Gmsh v4.1 ASCII .msh
  with all named boundary patches preserved 1-to-1 for odw3d_gpu / odw3d_cpu.

Usage:
  python3 tools/openfoam_to_msh.py --case /path/to/foam_case --out case.msh
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _extract_list_body(text: str) -> str:
    clean = _strip_comments(text)
    # Remove FoamFile { ... } header block
    clean = re.sub(r"FoamFile\s*\{[^}]*\}", "", clean, count=1, flags=re.S)
    m = re.search(r"\b\d+\s*\(", clean)
    if not m:
        raise ValueError("Could not locate OpenFOAM list header '<N>('")
    start = m.end()
    depth = 1
    i = start
    while i < len(clean) and depth > 0:
        if clean[i] == "(":
            depth += 1
        elif clean[i] == ")":
            depth -= 1
        i += 1
    if depth != 0:
        raise ValueError("Unbalanced parentheses in OpenFOAM list")
    return clean[start : i - 1]


def parse_points(path: Path) -> List[Tuple[float, float, float]]:
    body = _extract_list_body(path.read_text(encoding="utf-8", errors="ignore"))
    pts = []
    for m in re.finditer(r"\(\s*([0-9eE.+\-]+)\s+([0-9eE.+\-]+)\s+([0-9eE.+\-]+)\s*\)", body):
        pts.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
    if not pts:
        raise ValueError(f"No points parsed from {path}")
    return pts


def parse_faces(path: Path) -> List[List[int]]:
    body = _extract_list_body(path.read_text(encoding="utf-8", errors="ignore"))
    faces = []
    for m in re.finditer(r"\d+\s*\(([^)]+)\)", body):
        faces.append([int(tok) for tok in m.group(1).split()])
    if not faces:
        raise ValueError(f"No faces parsed from {path}")
    return faces


def parse_label_list(path: Path) -> List[int]:
    body = _extract_list_body(path.read_text(encoding="utf-8", errors="ignore"))
    return [int(tok) for tok in body.split()]


def parse_boundary(path: Path) -> List[Dict]:
    body = _extract_list_body(path.read_text(encoding="utf-8", errors="ignore"))
    patches = []
    for m in re.finditer(r"([A-Za-z0-9_.\-]+)\s*\{([^}]*)\}", body, flags=re.S):
        name = m.group(1)
        block = m.group(2)
        nf_m = re.search(r"nFaces\s+(\d+)\s*;", block)
        sf_m = re.search(r"startFace\s+(\d+)\s*;", block)
        tp_m = re.search(r"type\s+([A-Za-z0-9_]+)\s*;", block)
        if nf_m and sf_m:
            patches.append({
                "name": name,
                "type": tp_m.group(1) if tp_m else "patch",
                "nFaces": int(nf_m.group(1)),
                "startFace": int(sf_m.group(1)),
            })
    return patches


def _vec_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _tet_signed_vol(p0, p1, p2, p3) -> float:
    return _dot(_cross(_vec_sub(p1, p0), _vec_sub(p2, p0)), _vec_sub(p3, p0)) / 6.0


def _order_cell_nodes(cell_faces: List[List[int]], pts: List[Tuple[float, float, float]]) -> Tuple[int, List[int]]:
    """
    Reconstruct Gmsh 3D element type & canonical node ordering from OpenFOAM cell faces:
      type 4: tet4 (4 verts, 4 tri faces)
      type 5: hex8 (8 verts, 6 quad faces)
      type 6: prism6 (6 verts, 2 tri + 3 quad faces)
      type 7: pyramid5 (5 verts, 1 quad + 4 tri faces)
    """
    uniq = sorted({v for f in cell_faces for v in f})
    nv = len(uniq)
    nf = len(cell_faces)

    if nv == 4 and nf == 4:
        v0, v1, v2, v3 = uniq
        if _tet_signed_vol(pts[v0], pts[v1], pts[v2], pts[v3]) < 0.0:
            v1, v2 = v2, v1
        return 4, [v0, v1, v2, v3]

    if nv == 5 and nf == 5:
        quads = [f for f in cell_faces if len(f) == 4]
        if len(quads) != 1:
            raise ValueError("Malformed 5-vertex cell (expected 1 quad base for pyramid)")
        base = list(quads[0])
        apex = next(v for v in uniq if v not in base)
        if _tet_signed_vol(pts[base[0]], pts[base[1]], pts[base[2]], pts[apex]) < 0.0:
            base.reverse()
        return 7, base + [apex]

    if nv == 6 and nf == 5:
        tris = [f for f in cell_faces if len(f) == 3]
        quads = [f for f in cell_faces if len(f) == 4]
        if len(tris) != 2 or len(quads) != 3:
            raise ValueError("Malformed 6-vertex cell (expected 2 tris + 3 quads for prism)")
        bot = list(tris[0])
        top_set = set(tris[1])
        # Build adjacency from quads to match each bottom vertex to its top vertex
        adj = defaultdict(set)
        for q in quads:
            for k in range(4):
                adj[q[k]].add(q[(k + 1) % 4])
                adj[q[(k + 1) % 4]].add(q[k])
        top = []
        for vb in bot:
            cand = [vn for vn in adj[vb] if vn in top_set]
            if len(cand) != 1:
                raise ValueError("Could not uniquely pair prism bottom->top vertices")
            top.append(cand[0])
        if _tet_signed_vol(pts[bot[0]], pts[bot[1]], pts[bot[2]], pts[top[0]]) < 0.0:
            bot = [bot[0], bot[2], bot[1]]
            top = [top[0], top[2], top[1]]
        return 6, bot + top

    if nv == 8 and nf == 6 and all(len(f) == 4 for f in cell_faces):
        bot = list(cell_faces[0])
        bot_set = set(bot)
        # Opposite face shares zero vertices with bottom face
        opp = next((f for f in cell_faces[1:] if not (set(f) & bot_set)), None)
        if opp is None:
            raise ValueError("Could not find opposite face in hex cell")
        top_set = set(opp)
        adj = defaultdict(set)
        for f in cell_faces[1:]:
            if set(f) == top_set:
                continue
            for k in range(4):
                adj[f[k]].add(f[(k + 1) % 4])
                adj[f[(k + 1) % 4]].add(f[k])
        top = []
        for vb in bot:
            cand = [vn for vn in adj[vb] if vn in top_set]
            if len(cand) != 1:
                raise ValueError("Could not uniquely pair hex bottom->top vertices")
            top.append(cand[0])
        if _tet_signed_vol(pts[bot[0]], pts[bot[1]], pts[bot[2]], pts[top[0]]) < 0.0:
            bot = [bot[0], bot[3], bot[2], bot[1]]
            top = [top[0], top[3], top[2], top[1]]
        return 5, bot + top

    raise ValueError(f"Unsupported polyhedral cell: {nv} vertices, {nf} faces (only tet/pyramid/prism/hex supported)")


def write_gmsh_v41(
    out_path: Path,
    pts: List[Tuple[float, float, float]],
    cells_by_type: Dict[int, List[List[int]]],
    boundary_patches: List[Tuple[str, List[List[int]]]],
) -> None:
    """Write Gmsh v4.1 ASCII .msh preserving all boundary physical groups."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    bbox = (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))

    # Filter non-empty boundary patches
    active_patches = [(name, flist) for name, flist in boundary_patches if flist]

    with out_path.open("w", encoding="utf-8") as f:
        f.write("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n")

        # $PhysicalNames: 1 = fluid volume, 2.. = 2D boundary patches
        f.write("$PhysicalNames\n")
        f.write(f"{1 + len(active_patches)}\n")
        f.write('3 1 "fluid"\n')
        for pidx, (pname, _) in enumerate(active_patches, start=2):
            f.write(f'2 {pidx} "{pname}"\n')
        f.write("$EndPhysicalNames\n")

        # $Entities: 0 points, 0 curves, N surfaces (one per patch), 1 volume
        f.write("$Entities\n")
        f.write(f"0 0 {len(active_patches)} 1\n")
        for sidx, (_, _) in enumerate(active_patches, start=1):
            pidx = sidx + 1
            f.write(f"{sidx} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]} {bbox[4]} {bbox[5]} 1 {pidx} 0\n")
        f.write(f"1 {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]} {bbox[4]} {bbox[5]} 1 1 0\n")
        f.write("$EndEntities\n")

        # $Nodes: 1 entity block (dim=3, tag=1) containing all nodes (1-based)
        n_pts = len(pts)
        f.write("$Nodes\n")
        f.write(f"1 {n_pts} 1 {n_pts}\n")
        f.write(f"3 1 0 {n_pts}\n")
        for idx in range(1, n_pts + 1):
            f.write(f"{idx}\n")
        for x, y, z in pts:
            f.write(f"{x:.16g} {y:.16g} {z:.16g}\n")
        f.write("$EndNodes\n")

        # Build element blocks: boundary faces split by (patch, tri vs quad) + volume cells by type
        blocks: List[Tuple[int, int, int, List[List[int]]]] = []
        for sidx, (_, flist) in enumerate(active_patches, start=1):
            tris = [fc for fc in flist if len(fc) == 3]
            quads = [fc for fc in flist if len(fc) == 4]
            if tris:
                blocks.append((2, sidx, 2, tris))
            if quads:
                blocks.append((2, sidx, 3, quads))
        for etype, clist in sorted(cells_by_type.items()):
            if clist:
                blocks.append((3, 1, etype, clist))

        total_elems = sum(len(b[3]) for b in blocks)
        f.write("$Elements\n")
        f.write(f"{len(blocks)} {total_elems} 1 {total_elems}\n")
        etag = 1
        for dim, ent_tag, etype, elems in blocks:
            f.write(f"{dim} {ent_tag} {etype} {len(elems)}\n")
            for nodes in elems:
                node_str = " ".join(str(n + 1) for n in nodes)
                f.write(f"{etag} {node_str}\n")
                etag += 1
        f.write("$EndElements\n")


def convert_polymesh(case_dir: Path, out_msh: Path) -> Dict:
    pm = case_dir / "constant" / "polyMesh"
    if not pm.exists():
        pm = case_dir  # Allow passing polyMesh directory directly

    pts = parse_points(pm / "points")
    faces = parse_faces(pm / "faces")
    owner = parse_label_list(pm / "owner")
    neighbour = parse_label_list(pm / "neighbour")
    patches = parse_boundary(pm / "boundary")

    n_cells = max(max(owner), max(neighbour) if neighbour else 0) + 1
    cell_faces: List[List[List[int]]] = [[] for _ in range(n_cells)]
    for fi, c in enumerate(owner):
        cell_faces[c].append(faces[fi])
    for fi, c in enumerate(neighbour):
        cell_faces[c].append(faces[fi])

    cells_by_type: Dict[int, List[List[int]]] = defaultdict(list)
    for c in range(n_cells):
        etype, nodes = _order_cell_nodes(cell_faces[c], pts)
        cells_by_type[etype].append(nodes)

    boundary_patches: List[Tuple[str, List[List[int]]]] = []
    for p in patches:
        if p["nFaces"] == 0:
            continue
        start = p["startFace"]
        end = start + p["nFaces"]
        flist = faces[start:end]
        for fc in flist:
            if len(fc) not in (3, 4):
                raise ValueError(f"Patch '{p['name']}' contains {len(fc)}-node polygon face (only tri/quad supported)")
        boundary_patches.append((p["name"], flist))

    write_gmsh_v41(out_msh, pts, cells_by_type, boundary_patches)
    return {
        "points": len(pts),
        "cells": n_cells,
        "cell_types": {str(k): len(v) for k, v in sorted(cells_by_type.items())},
        "patches": [{"name": n, "faces": len(fl)} for n, fl in boundary_patches],
        "output_msh": str(out_msh),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert OpenFOAM ASCII polyMesh to Gmsh v4.1 .msh")
    ap.add_argument("--case", type=Path, required=True, help="OpenFOAM case directory (or constant/polyMesh path)")
    ap.add_argument("--out", type=Path, required=True, help="Output Gmsh v4.1 ASCII .msh path")
    args = ap.parse_args()

    import json
    summary = convert_polymesh(args.case, args.out)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
