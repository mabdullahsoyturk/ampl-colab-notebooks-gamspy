"""Capacitated facility location for three demand levels (authors/gomfy/dev/1_floc.ipynb).

The low demand file upstream holds the same numbers as the medium one, so both solves give the same cost.
"""

import gamspy as gp
from _floc import DEMAND, FACILITIES, OPTIMAL, VARIABLE_COST

LEVELS = {"low": "Medium", "medium": "Medium", "high": "High"}  # demand column used for each data file


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=FACILITIES.index, description="facilities")
    j = gp.Set(m, "j", records=DEMAND.index, description="customers")
    fixed_cost = gp.Parameter(m, "fixed_cost", domain=i, records=FACILITIES["fixed_cost"].reset_index())
    capacity = gp.Parameter(m, "capacity", domain=i, records=FACILITIES["capacity"].reset_index())
    cost = gp.Parameter(m, "cost", domain=[i, j], records=VARIABLE_COST, uels_on_axes=True)
    demand = gp.Parameter(m, "demand", domain=j)

    facility_open = gp.Variable(m, "facility_open", type="binary", domain=i)
    production = gp.Variable(m, "production", type="positive", domain=[i, j])

    satisfy = gp.Equation(m, "satisfy", domain=j)
    satisfy[j] = gp.Sum(i, production[i, j]) >= demand[j]
    within = gp.Equation(m, "within", domain=i)
    within[i] = gp.Sum(j, production[i, j]) <= capacity[i] * facility_open[i]
    enough = gp.Equation(m, "enough")
    enough[...] = gp.Sum(i, capacity[i] * facility_open[i]) >= gp.Sum(j, demand[j])

    model = gp.Model(
        m,
        "floc_det",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(i, fixed_cost[i] * facility_open[i]) + gp.Sum([i, j], cost[i, j] * production[i, j]),
    )
    result = {}
    for level, column in LEVELS.items():
        demand.setRecords(DEMAND[column].reset_index())
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == OPTIMAL
        result[level] = {
            "objective": model.objective_value,
            "open": sorted(k for k, v in facility_open.toDict().items() if v > 0.5),
        }
    return result


if __name__ == "__main__":
    print(solve())
