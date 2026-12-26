"""Vehicle routing with fair profits and time windows (authors/marcos-dv/routing/vrp_fptw.ipynb).

The smallest profit of a vehicle is maximized. The notebook downloads an
instance of another repository (no licence) with 25 customers and stops at a gap
of 79 %; data/marcos-dv/vrp_fptw.json is a random instance with 8 customers and
3 vehicles. The implication for the arrival times is written with a big M.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "marcos-dv" / "vrp_fptw.json"


def solve():
    data = json.loads(DATA.read_text())
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(data["demand"])), description="depot 0 and customers")
    j, h = gp.Alias(m, "j", i), gp.Alias(m, "h", i)
    k = gp.Set(m, "k", records=range(data["vehicles"]), description="vehicles")
    customer = gp.Set(m, "customer", domain=i, records=range(1, len(data["demand"])))
    revenue, demand, early, late = (
        gp.Parameter(m, name, domain=i, records=list(enumerate(data[name])))
        for name in ("revenue", "demand", "early", "late")
    )
    d = gp.Parameter(
        m,
        "d",
        domain=[i, j],
        description="distance, travel time and cost",
        records=[(a, b, v) for a, row in enumerate(data["distance"]) for b, v in enumerate(row)],
    )

    x = gp.Variable(m, "x", type="binary", domain=[i, j, k], description="vehicle uses arc")
    x.fx[i, i, k] = 0
    v = gp.Variable(m, "v", domain=i, description="arrival time")
    v.lo[i], v.up[i] = early[i], late[i]
    y = gp.Variable(m, "y", description="smallest profit")

    one_visit = gp.Equation(m, "one_visit", domain=j)
    one_visit[j].where[customer[j]] = gp.Sum([k, i], x[i, j, k]) == 1
    flow = gp.Equation(m, "flow", domain=[j, k])
    flow[j, k] = gp.Sum(i, x[i, j, k]) == gp.Sum(h, x[j, h, k])
    depot = gp.Equation(m, "depot", domain=k)
    depot[k] = gp.Sum(customer[j], x["0", j, k]) <= 1
    distance_limit = gp.Equation(m, "distance_limit", domain=k)
    distance_limit[k] = gp.Sum([i, j], d[i, j] * x[i, j, k]) <= data["autonomy"]
    capacity = gp.Equation(m, "capacity", domain=k)
    capacity[k] = gp.Sum([i, j], demand[j] * x[i, j, k]) <= data["capacity"]
    arrival = gp.Equation(m, "arrival", domain=[i, j, k])
    arrival[i, j, k].where[customer[j] & (gp.Ord(i) != gp.Ord(j))] = v[i] + d[i, j] <= v[j] + (
        late[i] + d[i, j] - early[j]
    ) * (1 - x[i, j, k])
    smallest = gp.Equation(m, "smallest", domain=k)
    smallest[k] = y <= gp.Sum([i, j], (revenue[j] - d[i, j]) * x[i, j, k])

    vrp = gp.Model(m, "vrp", equations=m.getEquations(), problem="MIP", sense="max", objective=y)
    vrp.solve(options=gp.Options(relative_optimality_gap=1e-7, time_limit=300))
    assert vrp.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), vrp.status
    following = {(a, c): b for (a, b, c), value in x.toDict().items() if value > 0.5}
    routes = {}
    for vehicle in k.toList():
        node, route = "0", []
        while (node := following.get((node, vehicle), "0")) != "0":
            route.append(node)
        routes[vehicle] = route
    return {"objective": vrp.objective_value, "routes": routes}


if __name__ == "__main__":
    print(solve())
