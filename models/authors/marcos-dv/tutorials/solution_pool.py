"""The five best solutions of a selection problem (authors/marcos-dv/tutorials/solution_pool.ipynb).

The notebook uses the solution pools of Gurobi and CPLEX. Here the model is
solved five times, each time with a cut against the solutions found so far. For
the cut, x (0, 1 or 2) is the sum of two ordered binaries. The random weights
of the AMPL model are in data/marcos-dv. Many items have the same weight, so
the five best solutions all have the optimal value; the pools printed in the
notebook also contain worse ones (down to 27059, or the trivial solution).
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "marcos-dv" / "solution_pool.json"


def solve(n_solutions=5):
    m = gp.Container()
    weights = json.loads(DATA.read_text())
    i = gp.Set(m, "i", records=[f"i{n}" for n in range(1, len(weights) + 1)], description="items")
    u = gp.Set(m, "u", records=["first", "second"], description="unit of an item")
    s = gp.Set(m, "s", records=range(n_solutions), description="solutions")
    w = gp.Parameter(m, "w", domain=i, records=list(zip(i.toList(), weights)))
    x = gp.Variable(m, "x", type="binary", domain=[i, u])
    capacity = gp.Equation(m, "capacity")
    capacity[...] = gp.Sum([i, u], x[i, u]) <= 133
    ordered = gp.Equation(m, "ordered", domain=i)
    ordered[i] = x[i, "second"] <= x[i, "first"]

    known = gp.Set(m, "known", domain=s, description="solutions found so far")
    found = gp.Parameter(m, "found", domain=[s, i, u])
    differ = gp.Equation(m, "differ", domain=s)
    differ[known[s]] = gp.Sum([i, u], x[i, u] + found[s, i, u] - 2 * found[s, i, u] * x[i, u]) >= 1

    profit = gp.Sum([i, u], w[i] * x[i, u])
    equations = [capacity, ordered]
    profits = []
    for label in s.toList():
        pool = gp.Model(m, "pool", equations=equations, problem="MIP", sense="max", objective=profit)
        pool.solve(options=gp.Options(relative_optimality_gap=0))
        assert pool.status == gp.ModelStatus.OptimalGlobal
        profits.append(round(pool.objective_value))
        found[label, i, u] = gp.math.Round(x.l[i, u])
        known[label] = True
        equations = [capacity, ordered, differ]
    return {"objective": profits}


if __name__ == "__main__":
    print(solve())
