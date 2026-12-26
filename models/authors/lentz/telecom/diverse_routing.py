"""Risk-diverse routing of circuits in a multi-layer optical network (authors/lentz/telecom/diverse_routing.ipynb).

ILP of Xu et al. (2013). An arc is a named link traversed from one end office
to the other, so parallel links need no extra nodes. All four scenarios of the
notebook are solved: two diverse circuits under three metrics, a route with
included and avoided offices, three circuits for which full diversity is
impossible, and the trade-off between cost and diversity.
"""

import math

import gamspy as gp

POSITION = {"A": (1, 4), "B": (3, 3.4), "C": (5, 4.3), "D": (4.8, 2.6), "E": (8, 3.2)}
POSITION |= {"F": (10, 0.5), "G": (7.6, 0.5), "H": (5.4, 0.5), "I": (1, 1.9)}
LINKS = {  # name: (system or multiplex, offices along the route, DWDM links used)
    "A-B": ("Type 1", "AB", ["A-B"]),
    "B-C": ("Type 1", "BC", ["B-C"]),
    "A-I": ("Type 1", "AI", ["A-I"]),
    "C-D": ("Type 2", "CD", ["C-D"]),
    "D-H": ("Type 2", "DH", ["D-H"]),
    "I-B": ("Type 2", "IB", ["I-B"]),
    "B-D": ("Type 2", "BD", ["B-D"]),
    "A-C": ("Type 3", "ABC", ["A-C"]),
    "C-E": ("Type 3", "CE", ["C-E"]),
    "E-F": ("Type 3", "EF", ["E-F"]),
    "F-G": ("Type 3", "FG", ["F-G"]),
    "G-H": ("Type 3", "GH", ["G-H"]),
    "H-I": ("Type 3", "HI", ["H-I"]),
    "E-H": ("Type 3", "EH", ["E-H"]),
    "I-D exp": ("Type 2", "IBD", ["I-B", "B-D"]),
    "C-H exp via D": ("Type 2", "CDH", ["C-D", "D-H"]),
    "C-H exp via E": ("Type 3", "CEH", ["C-E", "E-H"]),
    "A-E exp": ("Type 3", "ABCE", ["A-C", "C-E"]),
    "C-F exp": ("Type 3", "CEF", ["C-E", "E-F"]),
    "I-F mux": ("Multiplex", "IHGF", ["H-I", "G-H", "F-G"]),
    "H-F mux": ("Multiplex", "HGF", ["G-H", "F-G"]),
}
SPANS = {"srlg1": ({"A-B", "A-C"}, 25), "srlg2": ({"B-C", "A-C"}, 20), "srlg3": ({"E-H", "G-H"}, 30)}
PRICE = {  # (system, rate): (fixed cost per channel, cost per mile)
    ("Type 1", "2.5"): (10, 0.05),
    ("Type 2", "2.5"): (12, 0.04),
    ("Type 2", "10"): (30, 0.08),
    ("Type 3", "2.5"): (30, 0.03),
    ("Type 3", "10"): (25, 0.03),
    ("Multiplex", "2.5"): (0, 0.005),
}
MILES = {
    name: sum(round(100 * math.dist(POSITION[u], POSITION[v])) for u, v in zip(route, route[1:]))
    for name, (_, route, _) in LINKS.items()
}


def risk_groups():
    """Fiber spans and DWDM links with the links that fail together; contained groups are dropped."""
    groups = {g: ({e for e, v in LINKS.items() if members & set(v[2])}, miles) for g, (members, miles) in SPANS.items()}
    for link in (e for e, v in LINKS.items() if v[2] == [e]):
        groups[link] = ({e for e, v in LINKS.items() if link in v[2]}, MILES[link])
    order = list(groups)
    return {
        g: groups[g]
        for n, g in enumerate(order)
        if not any(
            groups[g][0] < groups[h][0] or (groups[g][0] == groups[h][0] and k < n)
            for k, h in enumerate(order)
            if h != g
        )
    }


def route(demands, metric="cost", absolute=True, weight=5000, node_weight=200):
    """`demands` maps a name to (source, destination, rate, included offices, avoided offices)."""
    m = gp.Container()
    t = gp.Set(m, "t", records=list(demands), description="circuits")
    u = gp.Set(m, "u", records=list(POSITION), description="offices")
    i, j = gp.Alias(m, "i", u), gp.Alias(m, "j", u)
    e = gp.Set(m, "e", records=list(LINKS), description="DWDM, express and multiplex links")
    groups = risk_groups()
    g = gp.Set(m, "g", records=list(groups), description="risk groups")
    fails = gp.Set(m, "fails", domain=[g, e], records=[(k, x) for k, v in groups.items() for x in sorted(v[0])])
    span = gp.Parameter(m, "span", domain=g, records=[(k, v[1]) for k, v in groups.items()], description="miles")

    ends = [(name, v[1][0], v[1][-1]) for name, v in LINKS.items()]
    arc = gp.Set(m, "arc", domain=[e, i, j], records=ends + [(k, b, a) for k, a, b in ends])
    passes = gp.Set(m, "passes", domain=[e, u], records=[(k, o) for k, v in LINKS.items() for o in v[1][1:-1]])

    c = gp.Parameter(m, "c", domain=[t, e], description="cost, miles or hops")
    usable = gp.Set(m, "usable", domain=[t, e], description="link can carry the rate")
    rows = []
    for name, demand in demands.items():
        for link, (system, _, _) in LINKS.items():
            if (system, demand[2]) in PRICE:
                fixed, per_mile = PRICE[system, demand[2]]
                rows.append(
                    (name, link, {"cost": round(fixed + per_mile * MILES[link], 1), "distance": MILES[link], "hops": 1})
                )
    usable.setRecords([row[:2] for row in rows])
    c.setRecords([(name, link, value[metric]) for name, link, value in rows])
    source = gp.Set(m, "source", domain=[t, u], records=[(k, v[0]) for k, v in demands.items()])
    sink = gp.Set(m, "sink", domain=[t, u], records=[(k, v[1]) for k, v in demands.items()])
    include = gp.Set(m, "include", domain=[t, u], records=[(k, o) for k, v in demands.items() for o in v[3]])
    avoid = gp.Set(m, "avoid", domain=[t, u], records=[(k, o) for k, v in demands.items() for o in v[4]])
    n_ends = gp.Parameter(m, "n_ends", domain=u, description="circuits that start or end in an office")
    n_ends[u] = gp.Sum(source[t, u], 1) + gp.Sum(sink[t, u], 1)
    a = gp.Set(m, "a", domain=[t, e, i, j], description="arcs available to a circuit")
    a[t, arc[e, i, j]] = usable[t, e]

    x = gp.Variable(m, "x", type="binary", domain=[t, e, i, j], description="circuit uses arc")
    y = gp.Variable(m, "y", type="binary", domain=[t, g], description="circuit uses risk group")
    z = gp.Variable(m, "z", type="positive", domain=[t, u], description="label that excludes detached loops")
    z.up[t, u] = len(POSITION) - 1
    shared_span = gp.Variable(m, "shared_span", type="positive", domain=g)
    shared_office = gp.Variable(m, "shared_office", type="positive", domain=u)

    def touches(t, u):
        """Links of a route at office u; passing through counts twice."""
        return gp.Sum(a[t, e, i, j].where[u.sameAs(i) | u.sameAs(j)], x[a]) + 2 * gp.Sum(
            a[t, e, i, j].where[passes[e, u]], x[a]
        )

    flow = gp.Equation(m, "flow", domain=[t, u])
    flow[t, u] = (
        gp.Sum(a[t, e, u, j], x[t, e, u, j]) - gp.Sum(a[t, e, i, u], x[t, e, i, u])
        == gp.Number(1).where[source[t, u]] - gp.Number(1).where[sink[t, u]]
    )
    group_use = gp.Equation(m, "group_use", domain=[t, g])
    group_use[t, g] = gp.Sum(a[t, e, i, j].where[fails[g, e]], x[a]) <= 2 * gp.Sum(fails[g, e], 1) * y[t, g]
    no_loop = gp.Equation(m, "no_loop", domain=[t, e, i, j])
    no_loop[a[t, e, i, j]] = z[t, j] - z[t, i] <= len(POSITION) * (1 - x[t, e, i, j]) - 1
    equations = [flow, group_use, no_loop]
    if len(avoid):
        avoided = gp.Equation(m, "avoided", domain=[t, u])
        avoided[avoid[t, u]] = touches(t, u) == 0
        equations.append(avoided)
    if len(include):
        included = gp.Equation(m, "included", domain=[t, u])
        included[include[t, u]] = touches(t, u) >= 1
        equations.append(included)

    phi = gp.Sum(a[t, e, i, j], c[t, e] * x[a])
    violation = gp.Sum(g, shared_span[g]) + node_weight * gp.Sum(u, shared_office[u])
    if absolute:
        group_diverse = gp.Equation(m, "group_diverse", domain=g)
        group_diverse[g] = gp.Sum(t, y[t, g]) <= 1
        end_office = gp.Equation(m, "end_office", domain=u)
        end_office[u].where[n_ends[u]] = gp.Sum(t, touches(t, u)) == n_ends[u]
        transit_office = gp.Equation(m, "transit_office", domain=u)
        transit_office[u].where[~n_ends[u]] = gp.Sum(t, touches(t, u)) <= 2
        equations += [group_diverse, end_office, transit_office]
    else:
        group_penalty = gp.Equation(m, "group_penalty", domain=g)
        group_penalty[g] = shared_span[g] >= span[g] * (gp.Sum(t, y[t, g]) - 1)
        office_penalty = gp.Equation(m, "office_penalty", domain=u)
        office_penalty[u] = shared_office[u] >= gp.Sum(t, touches(t, u)) - n_ends[u] - gp.Number(2).where[~n_ends[u]]
        equations += [group_penalty, office_penalty]

    routing = gp.Model(
        m,
        "routing",
        equations=equations,
        problem="MIP",
        sense="min",
        objective=phi if absolute else phi + weight * violation,
    )
    routing.solve(options=gp.Options(relative_optimality_gap=0))
    if routing.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.IntegerInfeasible):
        return "infeasible"
    assert routing.status == gp.ModelStatus.OptimalGlobal
    routes = {}
    used = {(d, start): (link, end) for (d, link, start, end), v in x.toDict().items() if v > 0.5}
    for name, demand in demands.items():
        office, routes[name] = demand[0], []
        while office != demand[1]:
            link, office = used[name, office]
            routes[name].append(link)
    phi_value = gp.Parameter(m, "phi_value")
    phi_value[...] = gp.Sum(a[t, e, i, j], c[t, e] * x.l[t, e, i, j])
    return {"objective": routing.objective_value, "cost": float(phi_value.toValue()), "routes": routes}


def solve():
    pair = {"1": ("A", "F", "10", "", ""), "2": ("A", "F", "2.5", "", "")}
    triple = {name: ("A", "C", "2.5", "", "") for name in "123"}
    return {
        "diverse_pair": {metric: route(pair, metric)["objective"] for metric in ("cost", "distance", "hops")},
        "include_avoid": route({"1": ("A", "F", "10", "D", "G")}),
        "triple_absolute": route(triple),
        "triple_maximal": {str(w): route(triple, absolute=False, weight=w) for w in (0.01, 0.1, 1, 5, 50, 500, 5000)},
    }


if __name__ == "__main__":
    print(solve())
