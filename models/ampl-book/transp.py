"""Transportation model, AMPL book chapter 3 (ampl-book/transp.ipynb)."""

import gamspy as gp
import pandas as pd

SUPPLY = {"GARY": 1400, "CLEV": 2600, "PITT": 2900}
DEMAND = {"FRA": 900, "DET": 1200, "LAN": 600, "WIN": 400, "STL": 1700, "FRE": 1100, "LAF": 1000}
COST = pd.DataFrame(
    [[39, 14, 11, 14, 16, 82, 8], [27, 9, 12, 9, 26, 95, 17], [24, 14, 17, 13, 28, 99, 20]],
    index=list(SUPPLY),
    columns=list(DEMAND),
)


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(SUPPLY), description="origins")
    j = gp.Set(m, "j", records=list(DEMAND), description="destinations")
    supply = gp.Parameter(m, "supply", domain=i, records=list(SUPPLY.items()))
    demand = gp.Parameter(m, "demand", domain=j, records=list(DEMAND.items()))
    cost = gp.Parameter(m, "cost", domain=[i, j], records=COST, uels_on_axes=True)

    trans = gp.Variable(m, "trans", type="positive", domain=[i, j], description="units shipped")

    supply_balance = gp.Equation(m, "supply_balance", domain=i)
    supply_balance[i] = gp.Sum(j, trans[i, j]) == supply[i]
    demand_balance = gp.Equation(m, "demand_balance", domain=j)
    demand_balance[j] = gp.Sum(i, trans[i, j]) == demand[j]

    model = gp.Model(
        m,
        "transp",
        equations=m.getEquations(),
        problem="LP",
        sense="min",
        objective=gp.Sum([i, j], cost[i, j] * trans[i, j]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "trans": trans.toDict()}


if __name__ == "__main__":
    print(solve())
