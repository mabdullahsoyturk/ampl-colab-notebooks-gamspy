"""Capacitated p-median problem (authors/lentz/gcg/cpmp.ipynb).

Upstream solves it with GCG, first with an automatic and then with a
user-defined Dantzig-Wolfe decomposition. The model is the same in both cases
and is solved here with CPLEX.
"""

import gamspy as gp

DISTANCE = [[0, 6, 54, 52, 19], [6, 0, 28, 75, 61], [54, 28, 0, 91, 40], [52, 75, 91, 0, 28], [19, 61, 40, 28, 0]]
DEMAND = [14, 13, 9, 15, 6]
CAPACITY = 39
MEDIANS = 2


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 6), description="locations")
    j = gp.Alias(m, "j", i)
    d = gp.Parameter(
        m, "d", domain=[i, j], records=[(a, b, v) for a, row in enumerate(DISTANCE, 1) for b, v in enumerate(row, 1)]
    )
    w = gp.Parameter(m, "w", domain=i, records=list(enumerate(DEMAND, 1)))
    c = gp.Parameter(m, "c", domain=i, records=[(n, CAPACITY) for n in range(1, 6)])
    x = gp.Variable(m, "x", type="binary", domain=[i, j], description="location i is served by median j")
    y = gp.Variable(m, "y", type="binary", domain=i, description="location is a median")

    allocate = gp.Equation(m, "allocate", domain=i)
    allocate[i] = gp.Sum(j, x[i, j]) == 1
    capacity = gp.Equation(m, "capacity", domain=j)
    capacity[j] = gp.Sum(i, w[i] * x[i, j]) <= c[j] * y[j]
    n_medians = gp.Equation(m, "n_medians")
    n_medians[...] = gp.Sum(j, y[j]) <= MEDIANS

    cpmp = gp.Model(
        m,
        "cpmp",
        equations=[allocate, capacity, n_medians],
        problem="MIP",
        sense="min",
        objective=gp.Sum([i, j], d[i, j] * x[i, j]),
    )
    cpmp.solve(options=gp.Options(relative_optimality_gap=0))
    assert cpmp.status == gp.ModelStatus.OptimalGlobal
    return {"objective": cpmp.objective_value, "medians": sorted(k for k, v in y.toDict().items() if v > 0.5)}


if __name__ == "__main__":
    print(solve())
