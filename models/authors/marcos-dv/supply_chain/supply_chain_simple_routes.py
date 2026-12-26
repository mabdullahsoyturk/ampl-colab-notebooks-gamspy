"""Multi-product transport with route costs (authors/marcos-dv/supply_chain/supply_chain_simple_routes.ipynb)."""

import gamspy as gp

ORIG, DEST = ["GARY", "CLEV", "PITT"], ["FRA", "DET", "LAN", "WIN", "STL", "FRE", "LAF"]
SUPPLY = {"bands": (400, 700, 800), "coils": (800, 1600, 1800), "plate": (200, 300, 300)}
DEMAND = {
    "bands": (300, 300, 100, 75, 650, 225, 250),
    "coils": (500, 750, 400, 250, 950, 850, 500),
    "plate": (100, 100, 0, 50, 200, 100, 250),
}
FIXED = {
    "GARY": (3000, 1200, 1200, 1200, 2500, 3500, 2500),
    "CLEV": (2000, 1000, 1500, 1200, 2500, 3000, 2200),
    "PITT": (2000, 1200, 1500, 1500, 2500, 3500, 2200),
}
VARIABLE = {
    ("bands", "GARY"): (30, 10, 8, 10, 11, 71, 6),
    ("bands", "CLEV"): (22, 7, 10, 7, 21, 82, 13),
    ("bands", "PITT"): (19, 11, 12, 10, 25, 83, 15),
    ("coils", "GARY"): (39, 14, 11, 14, 16, 82, 8),
    ("coils", "CLEV"): (27, 9, 12, 9, 26, 95, 17),
    ("coils", "PITT"): (24, 14, 17, 13, 28, 99, 20),
    ("plate", "GARY"): (41, 15, 12, 16, 17, 86, 8),
    ("plate", "CLEV"): (29, 9, 13, 9, 28, 99, 18),
    ("plate", "PITT"): (26, 14, 17, 13, 31, 104, 20),
}
LIMIT = 625


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=ORIG, description="origins")
    j = gp.Set(m, "j", records=DEST, description="destinations")
    p = gp.Set(m, "p", records=list(SUPPLY), description="products")
    supply = gp.Parameter(
        m, "supply", domain=[i, p], records=[(o, k, v) for k, row in SUPPLY.items() for o, v in zip(ORIG, row)]
    )
    demand = gp.Parameter(
        m, "demand", domain=[j, p], records=[(d, k, v) for k, row in DEMAND.items() for d, v in zip(DEST, row)]
    )
    fixed = gp.Parameter(
        m, "fixed", domain=[i, j], records=[(o, d, v) for o, row in FIXED.items() for d, v in zip(DEST, row)]
    )
    unit_cost = gp.Parameter(
        m,
        "unit_cost",
        domain=[i, j, p],
        records=[(o, d, k, v) for (k, o), row in VARIABLE.items() for d, v in zip(DEST, row)],
    )
    trans = gp.Variable(m, "trans", type="positive", domain=[i, j, p], description="units shipped")
    use = gp.Variable(m, "use", type="binary", domain=[i, j], description="route is used")
    ship_supply = gp.Equation(m, "ship_supply", domain=[i, p])
    ship_supply[i, p] = gp.Sum(j, trans[i, j, p]) == supply[i, p]
    meet_demand = gp.Equation(m, "meet_demand", domain=[j, p])
    meet_demand[j, p] = gp.Sum(i, trans[i, j, p]) == demand[j, p]
    multi = gp.Equation(m, "multi", domain=[i, j])
    multi[i, j] = gp.Sum(p, trans[i, j, p]) <= LIMIT * use[i, j]
    routes = gp.Model(
        m,
        "routes",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum([i, j, p], unit_cost[i, j, p] * trans[i, j, p]) + gp.Sum([i, j], fixed[i, j] * use[i, j]),
    )
    routes.solve(options=gp.Options(relative_optimality_gap=0))
    assert routes.status == gp.ModelStatus.OptimalGlobal
    return {"objective": routes.objective_value}


if __name__ == "__main__":
    print(solve())
