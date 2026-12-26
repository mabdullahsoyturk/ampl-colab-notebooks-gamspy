"""P-median problem on two random instances (authors/marcos-dv/location/p_median.ipynb)."""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "marcos-dv" / "p_median.json"


def solve_instance(instance):
    m = gp.Container()
    i = gp.Set(m, "i", records=list(instance["customers"]), description="customers")
    j = gp.Set(m, "j", records=list(instance["facilities"]), description="facilities")
    axis = gp.Set(m, "axis", records=["x", "y"])
    at_customer, at_facility = (
        gp.Parameter(
            m,
            f"at_{name}",
            domain=[s, axis],
            records=[(k, a, v) for k, xy in instance[name].items() for a, v in zip("xy", xy)],
        )
        for s, name in ((i, "customers"), (j, "facilities"))
    )
    cost = gp.Parameter(m, "cost", domain=[i, j])
    cost[i, j] = gp.math.sqrt(gp.Sum(axis, gp.math.sqr(at_customer[i, axis] - at_facility[j, axis])))

    x = gp.Variable(m, "x", type="binary", domain=[i, j], description="customer is served by facility")
    y = gp.Variable(m, "y", type="binary", domain=j, description="facility is open")
    assign = gp.Equation(m, "assign", domain=i)
    assign[i] = gp.Sum(j, x[i, j]) == 1
    is_open = gp.Equation(m, "is_open", domain=[i, j])
    is_open[i, j] = x[i, j] <= y[j]
    n_open = gp.Equation(m, "n_open")
    n_open[...] = gp.Sum(j, y[j]) == instance["p"]

    p_median = gp.Model(
        m,
        "p_median",
        equations=[assign, is_open, n_open],
        problem="MIP",
        sense="min",
        objective=gp.Sum([i, j], cost[i, j] * x[i, j]),
    )
    p_median.solve(options=gp.Options(relative_optimality_gap=0))
    assert p_median.status == gp.ModelStatus.OptimalGlobal
    return {"objective": p_median.objective_value, "open": [k for k, v in y.toDict().items() if v > 0.5]}


def solve():
    return {name: solve_instance(instance) for name, instance in json.loads(DATA.read_text()).items()}


if __name__ == "__main__":
    print(solve())
