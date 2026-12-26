"""Near-optimal but different unit commitments (authors/glebbelov/solver-features/diverse_alternatives_mga.ipynb).

Modelling to generate alternatives: within 1 % of the optimal cost, maximise the distance to the nearest plan found so
far. Three distances are used: on/off decisions, units on per type, and on/off decisions plus relative output. Only the
first alternative has a unique distance; the later ones depend on which of several equally distant plans was returned.
The solution pool of the notebook is a solver feature and is not translated.
"""

import sys
from pathlib import Path

import gamspy as gp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _uc_fleet import Fleet  # noqa: E402

BUDGET = 0.01


def alternatives(measure, rounds):
    """Cost of the optimum and distance of each further plan to the nearest earlier one."""
    fleet = Fleet(reserve_fraction=0.08)
    m, g, t, on, p, pmax = fleet.m, fleet.g, fleet.t, fleet.on, fleet.p, fleet.pmax
    optimum = fleet.optimize("cheapest", fleet.cost)

    k = gp.Set(m, "k", records=[f"plan{n}" for n in range(1, rounds + 1)], description="plans")
    found = gp.Set(m, "found", domain=k, description="plans found so far")
    ref_on = gp.Parameter(m, "ref_on", domain=[k, g, t])
    ref_p = gp.Parameter(m, "ref_p", domain=[k, g, t])
    z = gp.Variable(m, "z", type="positive", description="distance to the nearest plan")
    budget = gp.Equation(m, "budget")
    budget[...] = fleet.cost <= (1 + BUDGET) * optimum
    distance = gp.Equation(m, "distance", domain=k)
    switched = gp.Sum([g, t], on[g, t] + ref_on[k, g, t] - 2 * ref_on[k, g, t] * on[g, t])
    rows = [budget, distance]

    if measure == "type":
        types = sorted({name.rstrip("0123456789") for name in fleet.units})
        c = gp.Set(m, "c", records=types, description="unit types")
        is_type = gp.Set(m, "is_type", domain=[g, c], records=[(u, u.rstrip("0123456789")) for u in fleet.units])
        dev = gp.Variable(m, "dev", type="positive", domain=[k, c, t], description="|units on - units on in the plan|")
        up = gp.Variable(m, "up", type="binary", domain=[k, c, t])
        change = gp.Sum(g.where[is_type[g, c]], on[g, t] - ref_on[k, g, t])
        width = 2 * gp.Sum(g.where[is_type[g, c]], 1)
        dev1 = gp.Equation(m, "dev1", domain=[k, c, t])
        dev1[found[k], c, t] = dev[k, c, t] <= change + width * up[k, c, t]
        dev2 = gp.Equation(m, "dev2", domain=[k, c, t])
        dev2[found[k], c, t] = dev[k, c, t] <= -change + width * (1 - up[k, c, t])
        distance[found[k]] = z <= gp.Sum([c, t], dev[k, c, t])
        rows += [dev1, dev2]
    elif measure == "output":
        dev = gp.Variable(m, "dev", type="positive", domain=[k, g, t], description="|output change| / pmax")
        up = gp.Variable(m, "up", type="binary", domain=[k, g, t])
        change = (p[g, t] - ref_p[k, g, t]) / pmax[g]
        dev1 = gp.Equation(m, "dev1", domain=[k, g, t])
        dev1[found[k], g, t] = dev[k, g, t] <= change + 2 * up[k, g, t]
        dev2 = gp.Equation(m, "dev2", domain=[k, g, t])
        dev2[found[k], g, t] = dev[k, g, t] <= -change + 2 * (1 - up[k, g, t])
        distance[found[k]] = z <= switched + gp.Sum([g, t], dev[k, g, t])
        rows += [dev1, dev2]
    else:
        distance[found[k]] = z <= switched

    distances = []
    for plan in k.toList():
        ref_on[plan, g, t] = gp.math.Round(on.l[g, t])
        ref_p[plan, g, t] = p.l[g, t]
        found[plan] = True
        if len(distances) == rounds - 1:
            break
        distances.append(fleet.optimize("diversity", z, rows, sense="max"))
    return optimum, distances


def solve():
    optimum, by_decision = alternatives("decision", rounds=6)
    _, by_type = alternatives("type", rounds=4)
    _, by_output = alternatives("output", rounds=2)
    return {
        "objective": optimum,
        "first_distance": {"decision": by_decision[0], "type": by_type[0], "output": by_output[0]},
        "distances": {"decision": by_decision, "type": by_type},
    }


if __name__ == "__main__":
    print(solve())
