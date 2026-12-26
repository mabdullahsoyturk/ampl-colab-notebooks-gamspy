"""Facility location: big-M constants from declared bounds
(authors/glebbelov/modeling-practice/declared_bounds_bigm.ipynb).

The AMPL drivers turn Open = 0 ==> sum Ship <= 0 into a big-M constraint. Here the constraint is written with the
constants the notebook reports: the total demand for the implication on the sum, the facility capacity when the sum is
a named variable with a bound. (named_capacity_row is identical to named_and_bounded after presolve.)
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "declared_bounds_bigm.json"


def solve():
    data = json.loads(DATA.read_text())
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"f{n}" for n in range(len(data["cap"]))], description="facilities")
    j = gp.Set(m, "j", records=[f"c{n}" for n in range(len(data["dem"]))], description="customers")
    cap = gp.Parameter(m, "cap", domain=i, records=[(f"f{n}", v) for n, v in enumerate(data["cap"])])
    fix = gp.Parameter(m, "fix", domain=i, records=[(f"f{n}", v) for n, v in enumerate(data["fix"])])
    dem = gp.Parameter(m, "dem", domain=j, records=[(f"c{n}", v) for n, v in enumerate(data["dem"])])
    rows = [(f"f{a}", f"c{b}", v) for a, row in enumerate(data["cost"]) for b, v in enumerate(row)]
    cost = gp.Parameter(m, "cost", domain=[i, j], records=rows)

    is_open = gp.Variable(m, "is_open", type="binary", domain=i)
    ship = gp.Variable(m, "ship", type="positive", domain=[i, j])
    ship.up[i, j] = dem[j]
    out = gp.Variable(m, "out", type="positive", domain=i, description="total shipped from a facility")
    out.up[i] = cap[i]

    demand = gp.Equation(m, "demand", domain=j)
    demand[j] = gp.Sum(i, ship[i, j]) == dem[j]
    capacity = gp.Equation(m, "capacity", domain=i)
    capacity[i] = gp.Sum(j, ship[i, j]) <= cap[i]
    use_sum = gp.Equation(m, "use_sum", domain=i)
    use_sum[i] = gp.Sum(j, ship[i, j]) <= sum(data["dem"]) * is_open[i]
    out_def = gp.Equation(m, "out_def", domain=i)
    out_def[i] = out[i] == gp.Sum(j, ship[i, j])
    use_out = gp.Equation(m, "use_out", domain=i)
    use_out[i] = out[i] <= cap[i] * is_open[i]

    result = {}
    for name, equations in {
        "implication_on_sum": [demand, capacity, use_sum],
        "named_and_bounded": [demand, out_def, use_out],
    }.items():
        result[name] = {}
        for key, problem in {"root_bound": "RMIP", "optimum": "MIP"}.items():
            model = gp.Model(
                m,
                f"{name}_{problem}",
                equations=equations,
                problem=problem,
                sense="min",
                objective=gp.Sum(i, fix[i] * is_open[i]) + gp.Sum([i, j], cost[i, j] * ship[i, j]),
            )
            model.solve(options=gp.Options(relative_optimality_gap=0))
            assert model.status == gp.ModelStatus.OptimalGlobal
            result[name][key] = model.objective_value
    return result


if __name__ == "__main__":
    print(solve())
