"""Stochastic facility location, extensive form (authors/gomfy/dev/2_stoch_floc.ipynb)."""

import gamspy as gp
from _floc import DEMAND, FACILITIES, OPTIMAL, PROBABILITY, VARIABLE_COST


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=FACILITIES.index, description="facilities")
    j = gp.Set(m, "j", records=DEMAND.index, description="customers")
    s = gp.Set(m, "s", records=list(PROBABILITY), description="scenarios")
    fixed_cost = gp.Parameter(m, "fixed_cost", domain=i, records=FACILITIES["fixed_cost"].reset_index())
    capacity = gp.Parameter(m, "capacity", domain=i, records=FACILITIES["capacity"].reset_index())
    cost = gp.Parameter(m, "cost", domain=[i, j], records=VARIABLE_COST, uels_on_axes=True)
    demand = gp.Parameter(m, "demand", domain=[j, s], records=DEMAND, uels_on_axes=True)
    prob = gp.Parameter(m, "prob", domain=s, records=list(PROBABILITY.items()))

    facility_open = gp.Variable(m, "facility_open", type="binary", domain=i)
    production = gp.Variable(m, "production", type="positive", domain=[i, j, s])

    satisfy = gp.Equation(m, "satisfy", domain=[j, s])
    satisfy[j, s] = gp.Sum(i, production[i, j, s]) >= demand[j, s]
    within = gp.Equation(m, "within", domain=[i, s])
    within[i, s] = gp.Sum(j, production[i, j, s]) <= capacity[i] * facility_open[i]
    enough = gp.Equation(m, "enough")
    enough[...] = gp.Sum(i, capacity[i] * facility_open[i]) >= gp.Smax(s, gp.Sum(j, demand[j, s]))

    model = gp.Model(
        m,
        "floc_ef",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(i, fixed_cost[i] * facility_open[i])
        + gp.Sum([s, i, j], prob[s] * cost[i, j] * production[i, j, s]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == OPTIMAL
    return {
        "objective": model.objective_value,
        "open": sorted(k for k, v in facility_open.toDict().items() if v > 0.5),
    }


if __name__ == "__main__":
    print(solve())
