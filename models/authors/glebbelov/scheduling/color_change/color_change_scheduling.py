"""Paintshop scheduling with colour changes (authors/glebbelov/scheduling/color_change/color_change_scheduling.ipynb).

The notebook uses integer variables with logical constraints. This is the equivalent MIP with a binary per slot and
pattern, colour or machine state. The random instance is stored in data/color_change.json.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[5] / "data" / "color_change.json"
MACHINES = 3
WAIT = 30  # slots a machine is blocked after a change of its colour


def solve():
    d = json.loads(DATA.read_text())
    n, patterns = len(d["skid_type"]), range(len(d["min_demand"]))
    m = gp.Container()
    s = gp.Set(m, "s", records=[f"s{k}" for k in range(1, n + 1)], description="slots")
    s1 = gp.Alias(m, "s1", s)
    p = gp.Set(m, "p", records=[f"p{k}" for k in patterns], description="patterns")
    c = gp.Set(m, "c", records=["c0", "c1"], description="categories of simple colours")
    k = gp.Set(m, "k", records=[f"k{q}" for q in range(7)], description="colours")
    e = gp.Set(m, "e", records=[f"e{q}" for q in range(MACHINES)], description="machines for the special colour")

    def by_pattern(name):
        return gp.Parameter(m, name, domain=p, records=[(f"p{q}", v) for q, v in enumerate(d[name])])

    min_demand, extra_demand = by_pattern("min_demand"), by_pattern("extra_demand")
    missing_cost, overuse_cost = by_pattern("missing_cost"), by_pattern("overuse_cost")
    allowed = [(f"s{a}", f"p{q}") for a, v in enumerate(d["skid_type"], 1) for q in d["patterns_of_skid_type"][v]]
    allowed = gp.Set(m, "allowed", domain=[s, p], records=allowed)
    simple = [(f"p{q}", f"c{a}", f"k{v}") for a, row in enumerate(d["color_simple"]) for q, v in enumerate(row)]
    simple = gp.Set(m, "simple", domain=[p, c, k], records=simple, description="simple colours of a pattern")
    special = [(f"p{q}", f"k{v}") for q, v in enumerate(d["color_max"]) if v >= 0]
    special = gp.Set(m, "special", domain=[p, k], records=special, description="special colour of a pattern")
    simple_cost = gp.Parameter(m, "simple_cost", domain=c, records=list(zip(["c0", "c1"], d["simple_change_cost"])))

    use = gp.Variable(m, "use", type="binary", domain=[s, p], description="pattern in slot; a slot may stay empty")
    use.up[s, p].where[~allowed[s, p]] = 0
    missing = gp.Variable(m, "missing", type="positive", domain=p)
    overuse = gp.Variable(m, "overuse", type="positive", domain=p)
    color = gp.Variable(m, "color", type="binary", domain=[s, c, k])
    change = gp.Variable(
        m, "change", type="positive", domain=[s, c], description="simple colour changes after the slot"
    )
    loaded = gp.Variable(m, "loaded", type="binary", domain=[s, e, k], description="colour in machine")
    available = gp.Variable(m, "available", type="binary", domain=[s, e])
    works = gp.Variable(m, "works", type="positive", domain=[s, e, k], description="machine paints the slot")
    reload = gp.Variable(m, "reload", type="binary", domain=[s, e], description="machine changes after the slot")

    one_pattern = gp.Equation(m, "one_pattern", domain=s)
    one_pattern[s] = gp.Sum(p, use[s, p]) <= 1
    minimum = gp.Equation(m, "minimum", domain=p)
    minimum[p] = gp.Sum(s, use[s, p]) >= min_demand[p]
    demand = gp.Equation(m, "demand", domain=p)
    demand[p] = min_demand[p] + extra_demand[p] + overuse[p] == gp.Sum(s, use[s, p]) + missing[p]
    one_color = gp.Equation(m, "one_color", domain=[s, c])
    one_color[s, c] = gp.Sum(k, color[s, c, k]) == 1
    paint = gp.Equation(m, "paint", domain=[s, c, k])
    paint[s, c, k] = gp.Sum(p.where[simple[p, c, k]], use[s, p]) <= color[s, c, k]
    changes = gp.Equation(m, "changes", domain=[s, c, k])
    changes[s, c, k].where[~s.last] = change[s, c] >= color[s, c, k] - color[s.lead(1), c, k]
    one_loaded = gp.Equation(m, "one_loaded", domain=[s, e])
    one_loaded[s, e] = gp.Sum(k, loaded[s, e, k]) == 1
    paint_special = gp.Equation(m, "paint_special", domain=[s, k])
    paint_special[s, k] = gp.Sum(p.where[special[p, k]], use[s, p]) <= gp.Sum(e, works[s, e, k])
    works1 = gp.Equation(m, "works1", domain=[s, e, k])
    works1[s, e, k] = works[s, e, k] <= loaded[s, e, k]
    works2 = gp.Equation(m, "works2", domain=[s, e, k])
    works2[s, e, k] = works[s, e, k] <= available[s, e]
    reloads = gp.Equation(m, "reloads", domain=[s, e, k])
    reloads[s, e, k].where[~s.last] = reload[s, e] >= loaded[s, e, k] - loaded[s.lead(1), e, k]
    blocked = gp.Equation(m, "blocked", domain=[s, s1, e])
    after = (s1.ord > s.ord) & (s1.ord <= s.ord + WAIT)
    blocked[s, s1, e].where[after] = available[s1, e] <= 1 - reload[s, e]

    costs = (
        gp.Sum(p, missing_cost[p] * missing[p] + overuse_cost[p] * overuse[p])
        + gp.Sum([s, c], simple_cost[c] * change[s, c])
        + d["max_change_cost"] * gp.Sum([s, e], reload[s, e])
    )
    model = gp.Model(m, "paintshop", equations=m.getEquations(), problem="MIP", sense="min", objective=costs)
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=300))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
