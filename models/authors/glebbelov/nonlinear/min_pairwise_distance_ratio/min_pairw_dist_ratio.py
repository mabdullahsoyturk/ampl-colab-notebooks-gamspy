"""Ratio of the pairwise distances of 12 points in space
(authors/glebbelov/nonlinear/min_pairwise_distance_ratio/min_pairw_dist_ratio.ipynb).

Maximise the smallest squared distance while the largest is at most 1. The model is nonconvex: a local NLP solver is
started from random points (NumPy seed 0) and the best local optimum is returned.
"""

import gamspy as gp
import numpy as np

N, D = 12, 3
STARTS = 20


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"p{n}" for n in range(1, N + 1)], description="points")
    j = gp.Alias(m, "j", i)
    k = gp.Set(m, "k", records=[f"x{n}" for n in range(1, D + 1)], description="dimensions")
    x = gp.Variable(m, "x", domain=[i, k])
    x.lo[i, k], x.up[i, k] = 0, 1
    t_min = gp.Variable(m, "t_min", description="smallest squared distance")
    t_min.lo[...], t_min.up[...] = 0, 1

    squared = gp.Sum(k, gp.math.sqr(x[i, k] - x[j, k]))
    smallest = gp.Equation(m, "smallest", domain=[i, j])
    smallest[i, j].where[i.ord < j.ord] = squared >= t_min
    largest = gp.Equation(m, "largest", domain=[i, j])
    largest[i, j].where[i.ord < j.ord] = squared <= 1
    model = gp.Model(m, "distances", equations=m.getEquations(), problem="NLP", sense="max", objective=t_min)

    start = gp.Parameter(m, "start", domain=[i, k])
    rng, best = np.random.default_rng(0), 0.0
    for _ in range(STARTS):
        start.setRecords(rng.random((N, D)))
        x.l[i, k] = start[i, k]
        t_min.l[...] = 0
        model.solve(solver="CONOPT")
        if model.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal):
            best = max(best, model.objective_value)
    return {"objective": best}


if __name__ == "__main__":
    print(solve())
