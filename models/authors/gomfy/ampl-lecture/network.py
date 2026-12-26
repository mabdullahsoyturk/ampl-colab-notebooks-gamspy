"""Maximum flow and shortest path in a small network (authors/gomfy/ampl-lecture/network.ipynb)."""

import gamspy as gp

EDGES = {
    ("a", "b"): 50,
    ("a", "c"): 100,
    ("b", "d"): 40,
    ("b", "e"): 20,
    ("c", "d"): 60,
    ("c", "f"): 20,
    ("d", "e"): 50,
    ("d", "f"): 60,
    ("e", "g"): 70,
    ("f", "g"): 70,
}
START, FINISH = "a", "g"


def solve():
    m = gp.Container()
    k = gp.Set(m, "k", records=sorted({node for edge in EDGES for node in edge}), description="nodes")
    i, j = gp.Alias(m, "i", k), gp.Alias(m, "j", k)
    edge = gp.Set(m, "edge", domain=[k, k], records=list(EDGES))
    inner = gp.Set(m, "inner", domain=k, description="nodes other than start and finish")
    inner[k] = True
    inner[START] = False
    inner[FINISH] = False
    weight = gp.Parameter(m, "weight", domain=[k, k], records=[(*e, w) for e, w in EDGES.items()])

    flow = gp.Variable(m, "flow", type="positive", domain=[k, k])
    balance = gp.Equation(m, "balance", domain=k)
    balance[inner[k]] = gp.Sum(edge[i, k], flow[i, k]) == gp.Sum(edge[k, j], flow[k, j])
    unit_flow = gp.Equation(m, "unit_flow")
    unit_flow[...] = gp.Sum(edge[START, j], flow[START, j]) == 1

    max_flow = gp.Model(
        m,
        "max_flow",
        equations=[balance],
        problem="LP",
        sense="max",
        objective=gp.Sum(edge[START, j], flow[START, j]),
    )
    flow.up[edge] = weight[edge]
    max_flow.solve()
    assert max_flow.status == gp.ModelStatus.OptimalGlobal

    shortest_path = gp.Model(
        m,
        "shortest_path",
        equations=[balance, unit_flow],
        problem="LP",
        sense="min",
        objective=gp.Sum(edge, weight[edge] * flow[edge]),
    )
    flow.up[edge] = float("inf")
    shortest_path.solve()
    assert shortest_path.status == gp.ModelStatus.OptimalGlobal
    return {
        "max_flow": max_flow.objective_value,
        "shortest_path": shortest_path.objective_value,
        "path": sorted("-".join(e) for e, v in flow.toDict().items() if v > 0.5),
    }


if __name__ == "__main__":
    print(solve())
