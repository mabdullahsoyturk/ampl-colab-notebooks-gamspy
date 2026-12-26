"""Unit commitment with identical generators per type (authors/gomfy/energy/unit_commitment.ipynb)."""

import gamspy as gp
import pandas as pd

TYPES = pd.DataFrame(
    {
        "generators": [12, 10, 5],
        "min_load": [850, 1250, 1500],
        "max_load": [2000, 1750, 4000],
        "base_cost": [1000, 2600, 3000],
        "per_mw_cost": [2, 1.3, 3],
        "startup_cost": [2000, 1000, 500],
    },
    index=["gas", "hydro", "wind"],
)
PERIODS = {  # hours, demand
    "12 am to 6 am": (6, 15000),
    "6 am to 9 am": (3, 30000),
    "9 am to 3 pm": (6, 25000),
    "3 pm to 6 pm": (3, 40000),
    "6 pm to 12 am": (6, 27000),
}
RESERVE = 1.15
MAX_START = 5  # generators of each type running before the first period


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=list(PERIODS), description="periods")
    g = gp.Set(m, "g", records=TYPES.index, description="generator types")
    data = {c: gp.Parameter(m, c, domain=g, records=TYPES[c].reset_index()) for c in TYPES}
    hours = gp.Parameter(m, "hours", domain=t, records=[(k, v[0]) for k, v in PERIODS.items()])
    demand = gp.Parameter(m, "demand", domain=t, records=[(k, v[1]) for k, v in PERIODS.items()])

    ngen = gp.Variable(m, "ngen", type="integer", domain=[g, t], description="generators running")
    nstart = gp.Variable(m, "nstart", type="integer", domain=[g, t], description="generators started")
    output = gp.Variable(m, "output", type="positive", domain=[g, t], description="total output in MW")
    ngen.up[g, t] = data["generators"][g]

    min_output = gp.Equation(m, "min_output", domain=[g, t])
    min_output[g, t] = output[g, t] >= data["min_load"][g] * ngen[g, t]
    max_output = gp.Equation(m, "max_output", domain=[g, t])
    max_output[g, t] = output[g, t] <= data["max_load"][g] * ngen[g, t]
    meet_demand = gp.Equation(m, "meet_demand", domain=t)
    meet_demand[t] = gp.Sum(g, output[g, t]) >= demand[t]
    reserve = gp.Equation(m, "reserve", domain=t)
    reserve[t] = gp.Sum(g, data["max_load"][g] * ngen[g, t]) >= RESERVE * demand[t]
    startup = gp.Equation(m, "startup", domain=[g, t])
    startup[g, t] = ngen[g, t] <= gp.Number(MAX_START).where[t.first] + ngen[g, t.lag(1)] + nstart[g, t]

    model = gp.Model(
        m,
        "unit_commitment",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(
            [g, t],
            data["base_cost"][g] * hours[t] * ngen[g, t]
            + data["per_mw_cost"][g] * hours[t] * (output[g, t] - data["min_load"][g] * ngen[g, t])
            + data["startup_cost"][g] * nstart[g, t],
        ),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "ngen": ngen.toDict()}


if __name__ == "__main__":
    print(solve())
