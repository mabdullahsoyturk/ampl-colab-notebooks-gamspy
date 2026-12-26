"""Arc-flow model of a multiple-choice bin packing problem (authors/fdabrandao/vpsolver/vpsolver.ipynb).

Two bin types, (5180, 9) and (5189, 9): total weight and number of items. The notebook builds the arc-flow graph with
VPSolver; here the graph is generated directly, without VPSolver's compression. A node is the used weight and number of
items, and items are added in the order of decreasing weight.
"""

import gamspy as gp

BINS = {"T1": (5180, 9, 1), "T2": (5189, 9, 1)}  # weight, number of items, cost; unlimited supply
WEIGHT = {"i1": 1120, "i2": 1250, "i3": 520, "i4": 1066, "i5": 1000, "i6": 1150}
DEMAND = {"i1": 9, "i2": 5, "i3": 91, "i4": 18, "i5": 11, "i6": 64}


def graph():
    """Arcs (from, to, item) between nodes n<weight>_<items>; loss arcs to the bin types carry the item 'loss'."""
    max_weight = max(b[0] for b in BINS.values())
    max_items = max(b[1] for b in BINS.values())
    reached, arcs = {(0, 0)}, set()
    for item in sorted(WEIGHT, key=WEIGHT.get, reverse=True):
        frontier = list(reached)
        for _ in range(min(DEMAND[item], max_items)):
            following = []
            for w, n in frontier:
                if w + WEIGHT[item] <= max_weight and n < max_items:
                    arcs.add((f"n{w}_{n}", f"n{w + WEIGHT[item]}_{n + 1}", item))
                    following.append((w + WEIGHT[item], n + 1))
            frontier = following
            reached |= set(following)
    for w, n in reached - {(0, 0)}:
        arcs |= {(f"n{w}_{n}", name, "loss") for name, (cap, items, _) in BINS.items() if w <= cap and n <= items}
    return sorted(arcs)


def solve():
    arcs = graph()
    nodes = sorted({node for arc in arcs for node in arc[:2]})
    m = gp.Container()
    v = gp.Set(m, "v", records=nodes, description="nodes")
    u = gp.Alias(m, "u", v)
    k = gp.Set(m, "k", records=[*WEIGHT, "loss"], description="items and loss")
    i = gp.Set(m, "i", domain=k, records=list(WEIGHT), description="items")
    t = gp.Set(m, "t", domain=v, records=list(BINS), description="bin types")
    arc = gp.Set(m, "arc", domain=[u, v, k], records=arcs)
    demand = gp.Parameter(m, "demand", domain=k, records=list(DEMAND.items()))
    cost = gp.Parameter(m, "cost", domain=v, records=[(name, b[2]) for name, b in BINS.items()])

    flow = gp.Variable(m, "flow", type="integer", domain=[u, v, k])
    bins = gp.Variable(m, "bins", type="positive", domain=v, description="bins of a type")
    satisfy = gp.Equation(m, "satisfy", domain=k)
    satisfy[i[k]] = gp.Sum(arc[u, v, k], flow[u, v, k]) >= demand[k]
    conservation = gp.Equation(m, "conservation", domain=v)
    conservation[v].where[~v.sameAs("n0_0")] = (
        gp.Sum(arc[u, v, k], flow[u, v, k]) == gp.Sum(arc[v, u, k], flow[v, u, k]) + bins[v].where[t[v]]
    )
    model = gp.Model(
        m, "arc_flow", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum(t, cost[t] * bins[t])
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=120))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
