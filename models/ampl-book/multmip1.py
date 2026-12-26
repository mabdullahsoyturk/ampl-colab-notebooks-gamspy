"""Multicommodity transportation with fixed route costs (ampl-book/multmip1.ipynb)."""

import gamspy as gp
import pandas as pd

ORIG = ["GARY", "CLEV", "PITT"]
DEST = ["FRA", "DET", "LAN", "WIN", "STL", "FRE", "LAF"]
PROD = ["bands", "coils", "plate"]
SUPPLY = pd.DataFrame([[400, 800, 200], [700, 1600, 300], [800, 1800, 300]], index=ORIG, columns=PROD)
DEMAND = pd.DataFrame(
    [
        [300, 500, 100],
        [300, 750, 100],
        [100, 400, 0],
        [75, 250, 50],
        [650, 950, 200],
        [225, 850, 100],
        [250, 500, 250],
    ],
    index=DEST,
    columns=PROD,
)
LIMIT = 625
VARIABLE_COST = {
    "bands": [[30, 10, 8, 10, 11, 71, 6], [22, 7, 10, 7, 21, 82, 13], [19, 11, 12, 10, 25, 83, 15]],
    "coils": [[39, 14, 11, 14, 16, 82, 8], [27, 9, 12, 9, 26, 95, 17], [24, 14, 17, 13, 28, 99, 20]],
    "plate": [[41, 15, 12, 16, 17, 86, 8], [29, 9, 13, 9, 28, 99, 18], [26, 14, 17, 13, 31, 104, 20]],
}
FIXED_COST = pd.DataFrame(
    [
        [3000, 1200, 1200, 1200, 2500, 3500, 2500],
        [2000, 1000, 1500, 1200, 2500, 3000, 2200],
        [2000, 1200, 1500, 1500, 2500, 3500, 2200],
    ],
    index=ORIG,
    columns=DEST,
)


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=ORIG, description="origins")
    j = gp.Set(m, "j", records=DEST, description="destinations")
    p = gp.Set(m, "p", records=PROD, description="products")
    supply = gp.Parameter(m, "supply", domain=[i, p], records=SUPPLY, uels_on_axes=True)
    demand = gp.Parameter(m, "demand", domain=[j, p], records=DEMAND, uels_on_axes=True)
    fcost = gp.Parameter(m, "fcost", domain=[i, j], records=FIXED_COST, uels_on_axes=True)
    vcost = gp.Parameter(
        m,
        "vcost",
        domain=[i, j, p],
        records=[
            (o, d, k, cost)
            for k, rows in VARIABLE_COST.items()
            for o, row in zip(ORIG, rows)
            for d, cost in zip(DEST, row)
        ],
    )

    trans = gp.Variable(m, "trans", type="positive", domain=[i, j, p], description="units shipped")
    use = gp.Variable(m, "use", type="binary", domain=[i, j], description="1 if the route is used")

    supply_balance = gp.Equation(m, "supply_balance", domain=[i, p])
    supply_balance[i, p] = gp.Sum(j, trans[i, j, p]) == supply[i, p]
    demand_balance = gp.Equation(m, "demand_balance", domain=[j, p])
    demand_balance[j, p] = gp.Sum(i, trans[i, j, p]) == demand[j, p]
    multi = gp.Equation(m, "multi", domain=[i, j])
    multi[i, j] = gp.Sum(p, trans[i, j, p]) <= LIMIT * use[i, j]

    model = gp.Model(
        m,
        "multmip1",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum([i, j, p], vcost[i, j, p] * trans[i, j, p]) + gp.Sum([i, j], fcost[i, j] * use[i, j]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "use": use.toDict()}


if __name__ == "__main__":
    print(solve())
