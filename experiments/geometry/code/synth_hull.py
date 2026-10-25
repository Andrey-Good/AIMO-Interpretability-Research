# Convex hull of n Gaussian points: vertex share and facet count vs dimension.
import sys, time
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog

rng = np.random.default_rng(0)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
for d in (2, 3, 4, 5):
    X = rng.standard_normal((n, d))
    t = time.time()
    h = ConvexHull(X)
    print(f"d={d:2d}: vertices {len(h.vertices):4d}/{n} ({len(h.vertices)/n:.0%}), facets {len(h.simplices):7d}, {time.time()-t:.2f}s", flush=True)
for d in (8, 12, 20):
    X = rng.standard_normal((n, d))
    t = time.time()
    m = 200  # test a random subset of points with LP
    idx = rng.choice(n, m, replace=False)
    nv = 0
    for i in idx:
        others = np.delete(X, i, axis=0)
        A = np.vstack([others.T, np.ones(n - 1)])
        b = np.concatenate([X[i], [1.0]])
        r = linprog(np.zeros(n - 1), A_eq=A, b_eq=b, bounds=(0, None), method="highs")
        nv += (r.status == 2)  # infeasible -> not inside hull of others -> vertex
    print(f"d={d:2d}: vertex share ~{nv/m:.0%} (LP on {m} random points), {time.time()-t:.1f}s", flush=True)
