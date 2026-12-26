"""Moulding patterns and steam chamber of a concrete plant (authors/mikhail/Concrete_plant/Conveyor_curing.ipynb).

First model: column generation for the pallets (items in one row, at most ten
per pallet), then the integer problem over the generated patterns. Second model:
production mode of the steam chamber and pallets of each pattern per week. The
notebook draws the weekly demand at random and cannot solve the second model to
optimality in a minute. The demand of one draw (seed 1) and the patterns that
the notebook finds for it are in data/mikhail, and the second model is solved
for the first weeks of that demand only.

As in the notebook, the weekly limit "Pallet per week" is compared with the
number of items, and every week pays for all stored items minus the total demand.
"""

import json
import math
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "mikhail" / "concrete.json"
PALLET_WIDTH, PALLET_ITEMS = 12000, 10


def patterns_model(data):
    weeks = len(next(iter(data["demand"].values())))
    m = gp.Container()
    i = gp.Set(m, "i", records=[row[0] for row in data["items"]], description="items")
    p = gp.Set(m, "p", records=[f"p{n}" for n in range(1, 201)], description="patterns")
    known = gp.Set(m, "known", domain=p, description="generated patterns")
    t = gp.Set(m, "t", records=[f"w{n}" for n in range(1, weeks + 1)], description="weeks")
    tt = gp.Alias(m, "tt", t)
    width = gp.Parameter(m, "width", domain=i, records=[row[:2] for row in data["items"]])
    demand = gp.Parameter(
        m,
        "demand",
        domain=[i, t],
        records=[(n, f"w{w}", v) for n, row in data["demand"].items() for w, v in enumerate(row, 1)],
    )
    content = gp.Parameter(m, "content", domain=[i, p], description="items in a pattern")
    content[i, p].where[gp.Ord(i) == gp.Ord(p)] = gp.math.Min(gp.math.floor(PALLET_WIDTH / width[i]), PALLET_ITEMS)
    known[p] = gp.Ord(p) <= gp.Card(i)
    price = gp.Parameter(m, "price", domain=i)

    mold = gp.Variable(m, "mold", type="integer", domain=[p, t], description="pallets")
    mold.up[p, t] = 1000
    cover = gp.Equation(m, "cover", domain=[i, t], description="demand up to week t")
    cover[i, t] = gp.Sum(tt.where[gp.Ord(tt) <= gp.Ord(t)], gp.Sum(known[p], mold[p, tt] * content[i, p])) >= gp.Sum(
        tt.where[gp.Ord(tt) <= gp.Ord(t)], demand[i, tt]
    )
    pallets = gp.Sum([known[p], t], mold[p, t])
    relaxed = gp.Model(m, "relaxed", equations=[cover], problem="RMIP", sense="min", objective=pallets)
    master = gp.Model(m, "master", equations=[cover], problem="MIP", sense="min", objective=pallets)

    use = gp.Variable(m, "use", type="integer", domain=i)
    use.up[i] = PALLET_ITEMS
    row = gp.Equation(m, "row", description="the items fit in one row")
    row[...] = gp.Sum(i, width[i] * use[i]) <= PALLET_WIDTH
    count = gp.Equation(m, "count", description="items on a pallet")
    count[...] = gp.Sum(i, use[i]) <= PALLET_ITEMS
    pricing = gp.Model(
        m, "pricing", equations=[row, count], problem="MIP", sense="min", objective=1 - gp.Sum(i, price[i] * use[i])
    )

    exact = gp.Options(relative_optimality_gap=0)
    for new in p.toList()[len(i) :]:
        relaxed.solve()
        assert relaxed.status == gp.ModelStatus.OptimalGlobal
        price[i] = gp.Sum(t, cover.m[i, t])
        pricing.solve(options=exact, solver_options={"threads": 1})
        assert pricing.status == gp.ModelStatus.OptimalGlobal
        if pricing.objective_value > -1e-5:
            break
        content[i, new] = gp.math.Round(use.l[i])
        known[new] = True
    else:
        raise AssertionError("more patterns needed")
    bound = relaxed.objective_value
    master.solve(options=gp.Options(absolute_optimality_gap=0.99, time_limit=30), solver_options={"threads": 4})
    assert master.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return {"relaxation": bound, "pallets": round(master.objective_value)}


def chamber_model(data, weeks):
    patterns = data["patterns"]
    demands = {n: row[:weeks] for n, row in data["demand"].items()}
    pallets = sum(max(math.ceil(sum(demands[n]) / PALLET_ITEMS), 0) for n in demands)
    early = math.ceil(pallets / min(row[1] for row in data["modes"]))
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"w{n}" for n in range(1, early + weeks + 1)], description="weeks")
    i = gp.Set(m, "i", records=list(demands), description="items")
    p = gp.Set(m, "p", records=[f"p{n}" for n in range(1, len(patterns) + 1)], description="patterns")
    k = gp.Set(m, "k", records=[row[0] for row in data["modes"]], description="modes of the steam chamber")
    capacity = gp.Parameter(m, "capacity", domain=k, records=[row[:2] for row in data["modes"]])
    cost = gp.Parameter(m, "cost", domain=k, records=[(row[0], row[2]) for row in data["modes"]])
    content = gp.Parameter(
        m,
        "content",
        domain=[i, p],
        records=[(n, f"p{c}", v) for c, row in enumerate(patterns, 1) for n, v in row.items()],
    )
    demand = gp.Parameter(
        m,
        "demand",
        domain=[i, t],
        records=[(n, f"w{early + w}", v) for n, row in demands.items() for w, v in enumerate(row, 1)],
    )
    last = gp.Parameter(m, "last", domain=i, description="last week with demand")
    last[i] = gp.Smax(t.where[demand[i, t] > 0], gp.Ord(t))
    active = gp.Set(m, "active", domain=[i, t])
    active[i, t] = gp.Ord(t) <= last[i]

    mode = gp.Variable(m, "mode", type="binary", domain=[k, t])
    made = gp.Variable(m, "made", type="integer", domain=[p, t], description="pallets of a pattern")
    made.up[p, t] = 1000
    stock = gp.Variable(m, "stock", type="positive", domain=[i, t])
    one_mode = gp.Equation(m, "one_mode", domain=t)
    one_mode[t] = gp.Sum(k, mode[k, t]) <= 1
    limit = gp.Equation(m, "limit", domain=t)
    limit[t] = gp.Sum([i, p], made[p, t] * content[i, p]) <= gp.Sum(k, mode[k, t] * capacity[k])
    balance = gp.Equation(m, "balance", domain=[i, t], description="stock, not negative: demand is met")
    balance[active[i, t]] = stock[i, t] == stock[i, t.lag(1)] + gp.Sum(p, made[p, t] * content[i, p]) - demand[i, t]
    total = sum(sum(row) for row in demands.values())
    weekly = gp.Sum(k, mode[k, t] * cost[k]) + gp.Sum(active[i, t], stock[i, t]) - total
    chamber = gp.Model(
        m,
        "chamber",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(t, weekly * (1 + 0.05 / 52) ** (gp.Card(t) - gp.Ord(t))),
    )
    chamber.solve(options=gp.Options(relative_optimality_gap=1e-6, time_limit=100), solver_options={"threads": 4})
    assert chamber.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), chamber.status
    return {"objective": chamber.objective_value, "modes": [r[0] for r in mode.toList() if r[-1] > 0.5]}


def solve():
    data = json.loads(DATA.read_text())
    return {"patterns": patterns_model(data), "chamber": chamber_model(data, weeks=4)}


if __name__ == "__main__":
    print(solve())
