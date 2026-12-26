"""Nonlinear transportation: convex and concave costs (ampl-lecture/nltrans_lecture.ipynb).

The notebook also shows two solver failures (no starting point; derivative of x^0.8 at zero). Only the working
formulations are translated: bounds away from zero and from the limits, starting point alpha * limit.
With exponent 0.8 the problem is not convex and the values are local optima.
"""

import gamspy as gp
import pandas as pd

SUPPLY = {"GARY": 1400, "CLEV": 2600, "PITT": 2900}
DEMAND = {"FRA": 900, "DET": 1200, "LAN": 600, "WIN": 400, "STL": 1700, "FRE": 1100, "LAF": 1000}
RATE = pd.DataFrame(
    [[39, 14, 11, 14, 16, 82, 8], [27, 9, 12, 9, 26, 95, 17], [24, 14, 17, 13, 28, 99, 20]],
    index=list(SUPPLY),
    columns=list(DEMAND),
)
LIMIT = pd.DataFrame(
    [
        [500, 1000, 1000, 1000, 800, 500, 1000],
        [500, 800, 800, 800, 500, 500, 1000],
        [800, 600, 600, 600, 500, 500, 900],
    ],
    index=list(SUPPLY),
    columns=list(DEMAND),
)


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(SUPPLY), description="origins")
    j = gp.Set(m, "j", records=list(DEMAND), description="destinations")
    supply = gp.Parameter(m, "supply", domain=i, records=list(SUPPLY.items()))
    demand = gp.Parameter(m, "demand", domain=j, records=list(DEMAND.items()))
    rate = gp.Parameter(m, "rate", domain=[i, j], records=RATE, uels_on_axes=True)
    limit = gp.Parameter(m, "limit", domain=[i, j], records=LIMIT, uels_on_axes=True)

    trans = gp.Variable(m, "trans", type="positive", domain=[i, j], description="units shipped")
    trans.up[i, j] = 0.9999 * limit[i, j]

    supply_balance = gp.Equation(m, "supply_balance", domain=i)
    supply_balance[i] = gp.Sum(j, trans[i, j]) == supply[i]
    demand_balance = gp.Equation(m, "demand_balance", domain=j)
    demand_balance[j] = gp.Sum(i, trans[i, j]) == demand[j]

    congestion = 1 - trans[i, j] / limit[i, j]
    convex = gp.Model(
        m,
        "nltrans",
        equations=m.getEquations(),
        problem="NLP",
        sense="min",
        objective=gp.Sum([i, j], rate[i, j] * trans[i, j] / congestion),
    )
    concave = gp.Model(
        m,
        "nltransd",
        equations=m.getEquations(),
        problem="NLP",
        sense="min",
        objective=gp.Sum([i, j], rate[i, j] * trans[i, j] ** 0.8 / congestion),
    )
    local = (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal)

    trans.l[i, j] = limit[i, j] / 2
    convex.solve(solver="KNITRO")
    assert convex.status in local

    trans.lo[i, j] = 1e-10
    multistart = {}
    for step in range(1, 11):
        alpha = step / 10
        trans.l[i, j] = alpha * limit[i, j]
        concave.solve(solver="KNITRO")
        assert concave.status in local
        multistart[alpha] = concave.objective_value
    return {
        "objective": convex.objective_value,
        "concave_objective": multistart[0.5],
        "best_concave_objective": min(multistart.values()),
        "multistart": multistart,
    }


if __name__ == "__main__":
    print(solve())
