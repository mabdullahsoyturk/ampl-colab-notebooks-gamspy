"""Reference values that upstream does not provide, computed without GAMSPy.

    python oracle/a_derived.py <checkout of ampl/colab.ampl.com>

Both notebooks stop at a time limit before the optimum is proven, and their models exceed the AMPL demo limits.
  f1 calendar     the objective only depends on the order of the races and the constraints on weeks only on the
                  positions, so the optimum is a shortest path through all races (OR-Tools CP-SAT circuit) if a feasible
                  assignment of weeks exists (separate CP-SAT model)
  electric grid   cut generation: the demand of any set of nodes needs enough links into the set after every failure.
                  A design without violated cuts is feasible (minimum cuts by networkx); the covering problem over the
                  cuts found so far is solved with CP-SAT
"""

import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
from a_notebook import run
from ortools.sat.python import cp_model
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = ROOT / "oracle" / "expected_a.json"
UPSTREAM = Path(sys.argv[1]).resolve()
F1 = "authors/eduardosalaz/f1/f1_scheduling_routing"
GRID = "authors/fdabrandao/military/electric_grid_with_redundancy"
SCALE = 10**6


def solver():
    s = cp_model.CpSolver()
    s.parameters.num_workers = 4
    s.parameters.max_time_in_seconds = 300
    return s


def shortest_calendar():
    data = json.loads((ROOT / "data" / "f1_distance.json").read_text())
    races, distance = data["races"], data["distance"]
    n, first, last = len(races), races.index("Australia"), races.index("Abu Dhabi")
    m = cp_model.CpModel()
    arcs = {(i, j): m.new_bool_var("") for i in range(n) for j in range(n) if i != j}
    m.add_circuit([(i, j, v) for (i, j), v in arcs.items()])
    m.add(arcs[last, first] == 1)
    m.minimize(sum(round(distance[i][j] * SCALE) * v for (i, j), v in arcs.items() if (i, j) != (last, first)))
    s = solver()
    assert s.solve(m) == cp_model.OPTIMAL
    return sum(distance[i][j] for (i, j), v in arcs.items() if (i, j) != (last, first) and s.value(v))


def weeks_exist():
    m = cp_model.CpModel()
    w = [m.new_int_var_from_domain(cp_model.Domain.from_intervals([[10, 30], [34, 49]]), "") for _ in range(24)]
    m.add(w[0] == 10)
    m.add(w[23] == 49)
    m.add(w[11] <= 30)
    m.add(w[12] >= 34)
    consecutive = [m.new_bool_var("") for _ in range(23)]
    for p, c in enumerate(consecutive):
        m.add(w[p + 1] == w[p] + 1).only_enforce_if(c)
        m.add(w[p + 1] >= w[p] + 2).only_enforce_if(~c)
    triple = [m.new_bool_var("") for _ in range(22)]
    for p, t in enumerate(triple):
        m.add_bool_and(consecutive[p], consecutive[p + 1]).only_enforce_if(t)
        m.add_bool_or(~consecutive[p], ~consecutive[p + 1], t)
    m.add(sum(triple) <= 2)
    for p in range(21):
        m.add(sum(consecutive[p : p + 3]) <= 2)
    return solver().solve(m) in (cp_model.OPTIMAL, cp_model.FEASIBLE)


def set_cuts(nodes, links, demand, capacity, size=6):
    """Cuts for small connected sets of nodes: their net demand needs enough links into the set after a failure."""
    near = {n: {v for link in links if n in link for v in link} for n in nodes}
    sets = level = {frozenset([n]) for n in nodes}
    for _ in range(size - 1):
        level = {s | {v} for s in level for n in s for v in near[n] - s}
        sets = sets | level
    cuts = {}
    for inside in sets:
        need = -(-sum(demand[n] for n in inside) // capacity)
        border = [link for link in links if len(inside & set(link)) == 1]
        for failed in {v for link in border for v in link} - inside if need > 0 else ():
            crossing = tuple(link in border and failed not in link for link in links)
            cuts[crossing] = max(need, cuts.get(crossing, 0))
    return np.array(list(cuts), dtype=int), np.array(list(cuts.values()))


def grid():
    names = {name: (lambda ns, name=name: ns[name]) for name in ("N", "L", "cost", "demsup", "capacity")}
    d = run(UPSTREAM / f"{GRID}.ipynb", {6: names}, stop=6)
    nodes, links, demand, capacity = d["N"], sorted(d["L"]), d["demsup"], d["capacity"]
    cost = np.array([round(d["cost"][link] * SCALE) for link in links])
    rows, needs = set_cuts(nodes, links, demand, capacity)
    master = cp_model.CpModel()
    build = [master.new_bool_var("") for _ in links]
    master.minimize(cp_model.LinearExpr.weighted_sum(build, cost.tolist()))

    def add(row, need):
        master.add(sum(v for v, used in zip(build, row) if used) >= int(need))

    def separate(x):
        """Add violated cuts for the design x, from the list of small sets or else from minimum cuts."""
        violated = np.flatnonzero(rows @ x < needs)
        for k in violated:
            add(rows[k], needs[k])
        found = list(rows[violated])
        for failed in [None, *nodes] if not found else ():
            alive = {n for n in nodes if n != failed}
            g = nx.DiGraph()
            for n in alive:
                g.add_edge("s", n, capacity=max(0, -demand[n]))
                g.add_edge(n, "t", capacity=max(0, demand[n]))
            for (u, v), used in zip(links, x):
                if used and failed not in (u, v):
                    g.add_edge(u, v, capacity=capacity)
                    g.add_edge(v, u, capacity=capacity)
            _, (near, _) = nx.minimum_cut(g, "s", "t")
            _, (_, far) = nx.minimum_cut(g.reverse(), "t", "s")
            for side in (near, far):
                need = -(-sum(demand[n] for n in alive - side) // capacity)
                row = np.array([failed not in (u, v) and (u in side) != (v in side) for u, v in links], dtype=int)
                if row @ x < need:
                    add(row, need)
                    found.append(row)
        return found

    # start with the cuts that the linear relaxation needs
    used, x = np.zeros(len(needs), dtype=bool), np.zeros(len(links))
    while (violation := needs - rows @ x).max() > 1e-6:
        used[np.argsort(violation)[-20:]] = True
        x = linprog(cost / SCALE, A_ub=-rows[used], b_ub=-needs[used], bounds=(0, 1)).x
    for k in np.flatnonzero(used):
        add(rows[k], needs[k])
    while True:
        s = solver()
        assert s.solve(master) == cp_model.OPTIMAL
        x = np.array([s.value(v) for v in build])
        found = separate(x)
        if not found:
            return sum(d["cost"][link] for link, used in zip(links, x) if used)
        while found:  # open links until the design is feasible, for more cuts
            weight = np.sum(found, axis=0) * (1 - x) / cost
            if weight.max() == 0:
                break
            x[weight.argmax()] = 1
            found = separate(x)


if __name__ == "__main__":
    assert weeks_exist()
    calendar, links = shortest_calendar(), grid()
    expected = json.loads(EXPECTED.read_text())
    expected[f"models/{F1}.py"] = {
        "source": f"{F1}.ipynb",
        "kind": "derived",
        "note": "Upstream stops at a time limit with 66485.11 (gap 45 %). Reference: CP-SAT, see oracle/a_derived.py.",
        "expected": {"objective": calendar},
    }
    expected[f"models/{GRID}.py"] = {
        "source": f"{GRID}.ipynb",
        "kind": "derived",
        "note": "Upstream stops at a time limit with 4669.50 (gap 15 %). Reference: cut generation, "
        "see oracle/a_derived.py.",
        "expected": {"objective": links},
    }
    EXPECTED.write_text(json.dumps(dict(sorted(expected.items())), indent=2) + "\n")
    for name in (F1, GRID):
        print(name, expected[f"models/{name}.py"]["expected"])
