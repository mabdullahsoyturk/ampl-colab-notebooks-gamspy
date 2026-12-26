"""Round trip through nine airports with subtour cuts (authors/mapgccv/miscellaneous/Dynamic_routing_example.ipynb).

The notebook runs one iteration of the cut loop per click on a map; here the
loop runs to the end.
"""

import math

import gamspy as gp

AIRPORTS = {
    "Bolzano": (46.4626, 11.3264),
    "Ottawa": (45.3208, -75.6724),
    "Porto": (41.2481, -8.681389),
    "Newark": (40.6925, -74.168611),
    "Madrid": (40.493556, -3.566764),
    "Chicago": (41.978611, -87.904722),
    "Albuquerque": (35.0401, -106.6094),
    "Melbourne": (-37.673333, 144.843333),
    "San Francisco": (37.618889, -122.375),
}


def _kilometres(first, second):
    """Haversine distance."""
    (lat1, lon1), (lat2, lon2) = ([math.radians(v) for v in point] for point in (first, second))
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return round(2 * 6372.8 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))


def _tours(arcs):
    """Groups of connected nodes."""
    group = {name: {name} for name in AIRPORTS}
    for i, j in arcs:
        if group[i] is not group[j]:
            group[i] |= group[j]
            for name in group[j]:
                group[name] = group[i]
    return list({id(g): sorted(g) for g in group.values()}.values())


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(AIRPORTS), description="airports")
    j = gp.Alias(m, "j", i)
    pair = gp.Set(m, "pair", domain=[i, j])
    pair[i, j] = gp.Ord(i) < gp.Ord(j)
    distance = gp.Parameter(
        m,
        "distance",
        domain=[i, j],
        records=[(a, b, _kilometres(p, q)) for a, p in AIRPORTS.items() for b, q in AIRPORTS.items()],
    )
    s = gp.Set(m, "s", records=[f"s{n}" for n in range(1, 101)], description="subtours")
    known = gp.Set(m, "known", domain=s)
    member = gp.Set(m, "member", domain=[s, i])

    x = gp.Variable(m, "x", type="binary", domain=[i, j])
    visit = gp.Equation(m, "visit", domain=i)
    visit[i] = gp.Sum(pair[i, j], x[i, j]) + gp.Sum(pair[j, i], x[j, i]) == 2
    cut = gp.Equation(m, "cut", domain=s, description="two segments leave a subtour")
    cut[known[s]] = gp.Sum(pair[i, j].where[member[s, i] ^ member[s, j]], x[i, j]) >= 2
    length = gp.Sum(pair[i, j], distance[i, j] * x[i, j])
    first = gp.Model(m, "first", equations=[visit], problem="MIP", sense="min", objective=length)
    tour = gp.Model(m, "tour", equations=[visit, cut], problem="MIP", sense="min", objective=length)

    cuts = []
    while True:
        model = tour if cuts else first
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        tours = _tours([key for key, value in x.toDict().items() if value > 0.5])
        if len(tours) == 1:
            break
        cuts += tours
        known.setRecords([f"s{n}" for n in range(1, len(cuts) + 1)])
        member.setRecords([(f"s{n}", name) for n, group in enumerate(cuts, 1) for name in group])
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
