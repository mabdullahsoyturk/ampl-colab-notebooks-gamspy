"""Electric grid that survives the loss of a node (authors/fdabrandao/military/electric_grid_with_redundancy.ipynb).

Cheapest set of links such that all demands are met in normal operation and after the failure of any single node.
Upstream stops after 10 s at 4669.50, not proven optimal. Its second model, the failure of any two nodes, has the same
form with 210 pairs instead of 21 nodes (21390 variables, gap 21 % upstream) and is left out.
"""

import gamspy as gp

NODES = {  # x, y, demand (positive) or supply (negative)
    1: (300, 100, -900),
    2: (600, 100, -500),
    3: (700, 200, -1200),
    4: (900, 700, -450),
    5: (500, 500, -750),
    6: (400, 900, -1200),
    7: (150, 100, 200),
    8: (400, 80, 300),
    9: (950, 70, 200),
    10: (30, 120, 250),
    11: (600, 300, 300),
    12: (20, 450, 250),
    13: (300, 500, 300),
    14: (950, 450, 300),
    15: (70, 800, 250),
    16: (350, 750, 150),
    17: (500, 750, 250),
    18: (600, 800, 300),
    19: (600, 900, 100),
    20: (750, 750, 250),
    21: (850, 950, 250),
}
CAPACITY = 1000


def distance(u, v):
    (x1, y1, _), (x2, y2, _) = NODES[u], NODES[v]
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5


def candidate_links():
    """Links from every node to its five nearest nodes."""
    links = set()
    for u in NODES:
        nearest = sorted((distance(u, v), v) for v in NODES if v != u)[:5]
        links |= {(min(u, v), max(u, v)) for _, v in nearest}
    return sorted(links)


def solve():
    links = candidate_links()
    m = gp.Container()
    n = gp.Set(m, "n", records=[f"n{u}" for u in NODES], description="nodes")
    i, j = gp.Alias(m, "i", n), gp.Alias(m, "j", n)
    r = gp.Set(m, "r", records=["none", *(f"n{u}" for u in NODES)], description="failed node")
    link = gp.Set(m, "link", domain=[i, j], records=[(f"n{u}", f"n{v}") for u, v in links])
    arc = gp.Set(m, "arc", domain=[i, j], description="both directions of the links")
    arc[i, j] = link[i, j] | link[j, i]
    cost = gp.Parameter(m, "cost", domain=[i, j], records=[(f"n{u}", f"n{v}", distance(u, v)) for u, v in links])
    demand = gp.Parameter(m, "demand", domain=n, records=[(f"n{u}", v[2]) for u, v in NODES.items()])

    build = gp.Variable(m, "build", type="binary", domain=[i, j])
    flow = gp.Variable(m, "flow", type="positive", domain=[i, j, r])
    flow.fx[i, j, r].where[i.sameAs(r) | j.sameAs(r)] = 0
    balance = gp.Equation(m, "balance", domain=[n, r])
    balance[n, r].where[~n.sameAs(r)] = (
        gp.Sum(i.where[arc[i, n]], flow[i, n, r]) - gp.Sum(j.where[arc[n, j]], flow[n, j, r]) >= demand[n]
    )
    exists = gp.Equation(m, "exists", domain=[i, j, r])
    exists[arc[i, j], r] = flow[i, j, r] <= CAPACITY * (build[i, j].where[link[i, j]] + build[j, i].where[link[j, i]])

    model = gp.Model(
        m,
        "grid",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(link, cost[link] * build[link]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=300))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
