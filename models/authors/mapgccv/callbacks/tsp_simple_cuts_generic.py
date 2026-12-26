"""Travelling salesman problem with subtour elimination (authors/mapgccv/callbacks/tsp_simple_cuts_generic.ipynb).

Upstream adds the cuts either in a solver callback or in a loop around the
solve. The loop version is translated: solve, find the subtours of the integer
solution, add one cut per subtour, repeat until there is a single tour. The
same cuts are first added for the LP relaxation until its support graph is
connected, which saves many integer solves. The notebook runs instance
a280; ulysses22 from the same folder is solved as well.
Distances are Euclidean on the raw coordinates for both, as in the notebook.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "mapgccv" / "tsplib.json"
MAX_CUTS = 1000


def find_subtours(arcs, nodes):
    neighbours = {n: [] for n in nodes}
    for a, b in arcs:
        neighbours[a].append(b)
        neighbours[b].append(a)
    tours, left = [], set(nodes)
    while left:
        stack, tour = [min(left)], set()
        while stack:
            node = stack.pop()
            if node not in tour:
                tour.add(node)
                stack += neighbours[node]
        tours.append(tour)
        left -= tour
    return tours


def solve_instance(name):
    points = json.loads(DATA.read_text())[name]
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(points) + 1), description="nodes")
    j = gp.Alias(m, "j", i)
    hpos = gp.Parameter(m, "hpos", domain=i, records=[(n, p[0]) for n, p in enumerate(points, 1)])
    vpos = gp.Parameter(m, "vpos", domain=i, records=[(n, p[1]) for n, p in enumerate(points, 1)])
    pairs = gp.Set(m, "pairs", domain=[i, j])
    pairs[i, j] = gp.Ord(i) < gp.Ord(j)
    distance = gp.Parameter(m, "distance", domain=[i, j])
    distance[pairs[i, j]] = gp.math.sqrt(gp.math.sqr(hpos[j] - hpos[i]) + gp.math.sqr(vpos[j] - vpos[i]))

    x = gp.Variable(m, "x", type="binary", domain=[i, j], description="edge is in the tour")
    visit = gp.Equation(m, "visit", domain=i)
    visit[i] = gp.Sum(pairs[i, j], x[i, j]) + gp.Sum(pairs[j, i], x[j, i]) == 2

    k = gp.Set(m, "k", records=range(1, MAX_CUTS + 1), description="cuts")
    subtour = gp.Set(m, "subtour", domain=[k, i], description="nodes of the cut subtour")
    is_cut = gp.Set(m, "is_cut", domain=k)
    crosses = gp.Set(m, "crosses", domain=[k, i, j], description="edge leaves the subtour")
    eliminate = gp.Equation(m, "eliminate", domain=k)
    eliminate[is_cut[k]] = gp.Sum(crosses[k, i, j], x[i, j]) >= 2

    length = gp.Sum(pairs, distance[pairs] * x[pairs])
    n_cuts = 0
    for problem in ("RMIP", "MIP"):
        while True:
            equations = [visit, eliminate] if n_cuts else [visit]
            tour = gp.Model(m, "tour", equations=equations, problem=problem, sense="min", objective=length)
            tour.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
            assert tour.status == gp.ModelStatus.OptimalGlobal
            level = x.records
            arcs = level.loc[level["level"] > 1e-6, ["i", "j"]].astype(str).itertuples(index=False)
            subtours = find_subtours(arcs, i.toList())
            if len(subtours) == 1:
                break
            for nodes in subtours:
                n_cuts += 1
                assert n_cuts <= MAX_CUTS
                for node in nodes:
                    subtour[str(n_cuts), node] = True
            is_cut[k] = gp.Ord(k) <= n_cuts
            crosses[is_cut[k], pairs[i, j]] = subtour[k, i].where[~subtour[k, j]] | subtour[k, j].where[~subtour[k, i]]
    return {"objective": tour.objective_value, "cuts": n_cuts}


def solve():
    return {name: solve_instance(name) for name in ("ulysses22", "a280")}


if __name__ == "__main__":
    print(solve())
