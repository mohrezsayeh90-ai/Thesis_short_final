"""Boundary/interior formations designed with the frozen direct ParticlePINN.

Run with --research-root pointing to Particle_Shape_Reconstruction at the
commit recorded below. Independent DOP853 replay uses the existing full-clock
pairwise clearance protocol, without changing weights or physical diameter.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.spatial.distance import pdist
from shapely.affinity import scale, translate
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

COMMIT = "323458e38b9fb8d08f3c97219820a29c1ee6ede2"
WEIGHT = "29d4d0a4784330a2543f83ade8bc0bb1f3f5c6085950b62ed4156bf293d1e51a"
HERE = Path(__file__).resolve().parents[2]
OUTPUT = Path(os.environ.get("SHAPE_REFRESH_OUTPUT", HERE / "results/shape_refresh"))


def outline(name, root):
    if name == "duck":
        # Reuse the historical outline only; all launch schedules are new.
        source = root / "evidence/dense-duck-formation-20261104-211d7de258/source.txt"
        line = next(s for s in source.read_text().splitlines() if s.strip().startswith("outline = np.array("))
        vertices = ast.literal_eval(line.split("np.array(", 1)[1].split(", dtype=float)", 1)[0])
        poly = Polygon(vertices)
        width = .68
    elif name == "fish":
        # Curved body with a forked tail and separate dorsal/ventral fins.
        body = scale(Point(0, 0).buffer(1, quad_segs=96), .36, .12)
        poly = unary_union([body, Polygon([(-.25, 0), (-.52, .15), (-.45, 0), (-.52, -.15)]),
                            Polygon([(-.10, .09), (.015, .215), (.12, .10)]),
                            Polygon([(-.08, -.09), (.04, -.19), (.16, -.08)])])
        width = .72
    elif name == "butterfly":
        right = Polygon([(0, .06), (.11, .26), (.29, .31), (.40, .25), (.42, .13),
                         (.33, .02), (.23, -.02), (.34, -.12), (.31, -.26),
                         (.18, -.31), (.07, -.19), (0, -.08)])
        poly = unary_union([right, scale(right, xfact=-1, yfact=1, origin=(0, 0)),
                            scale(Point(0, 0).buffer(1, quad_segs=64), .045, .26)])
        width = .54
    elif name == "turtle":
        shell = scale(Point(0, 0).buffer(1, quad_segs=96), .28, .15)
        head = scale(Point(.34, .025).buffer(1, quad_segs=64), .11, .065)
        parts = [shell, head, Polygon([(-.23, .025), (-.42, 0), (-.23, -.025)])]
        for x in (-.16, .16):
            for sign in (-1, 1):
                parts.append(Polygon([(x-.07, sign*.09), (x-.10, sign*.23),
                                      (x+.01, sign*.20), (x+.07, sign*.08)]))
        poly = unary_union(parts)
        width = .68
    else:
        raise ValueError(name)
    assert poly.geom_type == "Polygon" and poly.is_valid
    x0, y0, x1, y1 = poly.bounds
    poly = translate(poly, xoff=-(x0+x1)/2, yoff=-(y0+y1)/2)
    return translate(scale(poly, xfact=width/(x1-x0), yfact=.232/(y1-y0), origin=(0, 0)), 1.48, .15)


def sample(poly, pitch):
    ring = poly.exterior
    # Boundary comes first and retains its cyclic order in every saved array.
    count = int(ring.length/pitch)
    boundary = []
    for t in np.linspace(0, ring.length, count, endpoint=False):
        p = np.asarray(ring.interpolate(t).coords[0])
        if not boundary or np.min(np.linalg.norm(np.asarray(boundary)-p, axis=1)) >= pitch*.94:
            boundary.append(p)
    while len(boundary)>1 and np.linalg.norm(boundary[-1]-boundary[0]) < pitch*.94:
        boundary.pop()
    points = list(boundary)
    minx, miny, maxx, maxy = poly.bounds
    for j, y in enumerate(np.arange(miny+pitch*.70, maxy, pitch*np.sqrt(3)/2)):
        for x in np.arange(minx+pitch*.5*(1+j%2), maxx, pitch):
            p = np.array([x, y])
            if poly.contains(Point(p)) and np.min(np.linalg.norm(np.asarray(points)-p, axis=1)) >= pitch*.94:
                points.append(p)
    return np.asarray(points), len(boundary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", required=True, type=Path)
    parser.add_argument("--shape", choices=("duck", "fish", "butterfly", "turtle"), required=True)
    parser.add_argument("--pitch", type=float, default=.034)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--sweeps", type=int, default=24)
    parser.add_argument("--candidates", type=int, default=16)
    args = parser.parse_args()
    root = args.research_root.resolve()
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() == COMMIT
    sys.path.insert(0, str(root))
    import torch
    from parametric_particle_pinn.model import load_checkpoint
    from parametric_particle_pinn.thesis_results.backend import DirectPINN
    from parametric_particle_pinn.thesis_results.formation import run_case
    torch.set_num_threads(1)
    checkpoint = root / "parametric_particle_pinn/results/cpu/best.pt"
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == WEIGHT
    model = load_checkpoint(checkpoint)
    engine = DirectPINN(model)
    poly = outline(args.shape, root)
    points, nb = sample(poly, args.pitch)
    identity = f"{args.shape}_p{args.pitch:.4f}_s{args.seed}_b{args.candidates}_w{args.sweeps}"
    folder = OUTPUT / "trials" / identity
    folder.mkdir(parents=True, exist_ok=True)
    case = dict(id=identity, shape=args.shape, N=len(points), boundary_count=nb,
                mode="free", ports=[], cap=None, min_age=.03, max_age=5., min_gap=0.,
                collision_aware=True, seed=args.seed, targets=points.tolist(),
                outline=np.asarray(poly.exterior.coords).tolist(), target_pitch=args.pitch,
                target_minimum=float(pdist(points).min()),
                budgets=dict(age_nodes=361, free_velocity_nodes=9,
                             candidates_per_slot=args.candidates, allocation_sweeps=args.sweeps, nfev=35))
    metadata = dict(research_commit=COMMIT, checkpoint_sha256=WEIGHT,
                    physical_diameter=model.config["physics"]["diameter"],
                    acceptance_clearance=.026, case=case,
                    target_sha256=hashlib.sha256(points.astype("<f8").tobytes()).hexdigest())
    print(identity, "N", len(points), "boundary", nb, "interior", len(points)-nb, flush=True)
    if (folder / "metrics.json").exists():
        assert json.loads((folder / 'case.json').read_text()) == metadata, 'Existing inputs differ; use a new trial ID.'
        print("existing replay retained", flush=True)
        return
    (folder / "case.json").write_text(json.dumps(metadata, indent=2)+"\n")
    result = run_case(engine, model, case, folder)
    print(identity, result["status"], result["reasons"], result["elapsed_seconds"], flush=True)
    print(json.dumps(result.get("methods", {}).get("dop853", {})), flush=True)


if __name__ == "__main__":
    main()
