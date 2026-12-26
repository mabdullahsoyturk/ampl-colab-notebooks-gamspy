"""Assignment of tasks whose cost falls with the load of a worker (authors/mikhail/Inverse_cost/Inverse_cost.ipynb).

The cost of a task is divided by one plus the number of tasks of the worker.
The nonconvex MINLP is kept and solved with SCIP.
"""

import gamspy as gp

COST = {
    "Alice": (5, 8, 6, 7, 5, 8),
    "Bob": (7, 6, 8, 5, 7, 6),
    "Carol": (6, 7, 5, 8, 6, 7),
    "Dave": (8, 5, 7, 6, 8, 5),
}
MAX_TASKS = 3


def solve():
    m = gp.Container()
    w = gp.Set(m, "w", records=list(COST), description="workers")
    t = gp.Set(m, "t", records=[f"Task{n}" for n in range(1, 7)], description="tasks")
    cost = gp.Parameter(
        m, "cost", domain=[w, t], records=[(k, f"Task{n}", c) for k, row in COST.items() for n, c in enumerate(row, 1)]
    )

    x = gp.Variable(m, "x", type="binary", domain=[w, t])
    load = gp.Variable(m, "load", type="positive", domain=w, description="number of tasks")
    load.up[w] = MAX_TASKS
    def_load = gp.Equation(m, "def_load", domain=w)
    def_load[w] = load[w] == gp.Sum(t, x[w, t])
    one_worker = gp.Equation(m, "one_worker", domain=t)
    one_worker[t] = gp.Sum(w, x[w, t]) == 1

    assign = gp.Model(
        m,
        "assign",
        equations=m.getEquations(),
        problem="MINLP",
        sense="min",
        objective=gp.Sum(w, gp.Sum(t, cost[w, t] * x[w, t]) / (1 + load[w])),
    )
    assign.solve(solver="SCIP", options=gp.Options(relative_optimality_gap=1e-9, time_limit=100))
    assert assign.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), assign.status
    return {"objective": assign.objective_value, "x": sorted(k for k, v in x.toDict().items() if v > 0.5)}


if __name__ == "__main__":
    print(solve())
