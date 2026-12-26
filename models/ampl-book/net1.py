"""General transshipment model (ampl-book/net1.ipynb)."""

import gamspy as gp

CITIES = ["PITT", "NE", "SE", "BOS", "EWR", "BWI", "ATL", "MCO"]
SUPPLY = {"PITT": 450}
DEMAND = {"BOS": 90, "EWR": 120, "BWI": 120, "ATL": 70, "MCO": 50}
LINKS = {  # cost, capacity
    ("PITT", "NE"): (2.5, 250),
    ("PITT", "SE"): (3.5, 250),
    ("NE", "BOS"): (1.7, 100),
    ("NE", "EWR"): (0.7, 100),
    ("NE", "BWI"): (1.3, 100),
    ("SE", "EWR"): (1.3, 100),
    ("SE", "BWI"): (0.8, 100),
    ("SE", "ATL"): (0.2, 100),
    ("SE", "MCO"): (2.1, 100),
}


def solve():
    m = gp.Container()
    k = gp.Set(m, "k", records=CITIES)
    i, j = gp.Alias(m, "i", k), gp.Alias(m, "j", k)
    link = gp.Set(m, "link", domain=[k, k], records=list(LINKS))
    supply = gp.Parameter(m, "supply", domain=k, records=list(SUPPLY.items()))
    demand = gp.Parameter(m, "demand", domain=k, records=list(DEMAND.items()))
    cost = gp.Parameter(m, "cost", domain=[k, k], records=[(*a, v[0]) for a, v in LINKS.items()])
    capacity = gp.Parameter(m, "capacity", domain=[k, k], records=[(*a, v[1]) for a, v in LINKS.items()])

    ship = gp.Variable(m, "ship", type="positive", domain=[k, k], description="packages shipped")
    ship.up[link] = capacity[link]

    balance = gp.Equation(m, "balance", domain=k)
    balance[k] = supply[k] + gp.Sum(link[i, k], ship[i, k]) == demand[k] + gp.Sum(link[k, j], ship[k, j])

    model = gp.Model(
        m, "net1", equations=[balance], problem="LP", sense="min", objective=gp.Sum(link, cost[link] * ship[link])
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "ship": ship.toDict()}


if __name__ == "__main__":
    print(solve())
