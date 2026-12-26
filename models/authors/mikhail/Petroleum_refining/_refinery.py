"""Model shared by the refinery notebooks.

Distillation, reforming, cracking and lubricating have the same structure (one
mode per period, a capacity that is reduced when a mode starts, yields and
costs per barrel of feed), so one block of equations covers the four units. The
`if` expressions of AMPL that detect the start of a mode become binary
variables. The pollutant emissions, which the notebooks only report, are left
out, and so is the constraint Distillation_Out, which the balance of the
intermediate products implies.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "mikhail" / "refinery.json"


def refinery(name, minimum_for_lube):
    data = json.loads(DATA.read_text())[name]
    periods = [f"t{n}" for n in range(1, 13)]

    m = gp.Container()
    t = gp.Set(m, "t", records=periods)
    tt = gp.Alias(m, "tt", t)
    s = gp.Set(m, "s", records=[f"step{n}" for n in range(1, len(data["price_steps"]) + 1)], description="price steps")
    unit = gp.Set(m, "unit", records=["distill", "reform", "crack", "lube"])
    k = gp.Set(m, "k", records=[row[1] for row in data["modes"]], description="operating modes")
    of = gp.Set(m, "of", domain=[k, unit], records=[(row[1], row[0]) for row in data["modes"]])
    materials = [*data["crude_max"], *data["octane"]]
    i = gp.Set(m, "i", records=materials, description="crude oils and intermediate products")
    o = gp.Alias(m, "o", i)
    crude = gp.Set(m, "crude", domain=i, records=list(data["crude_max"]))
    p = gp.Set(m, "p", records=[row[0] for row in data["products"]], description="products")
    blend = gp.Set(m, "blend", domain=[i, p], records=data["blending"])
    loan = gp.Set(m, "loan", records=[row[0] for row in data["loans"]])

    capacity, setup_time, setup_cost = (
        gp.Parameter(m, label, domain=k, records=[(row[1], row[c]) for row in data["modes"]])
        for label, c in (("capacity", 2), ("setup_time", 3), ("setup_cost", 4))
    )
    process_cost = gp.Parameter(m, "process_cost", domain=[k, i], records=[row[:3] for row in data["costs"]])
    waste_cost = gp.Parameter(m, "waste_cost", domain=[k, i], records=[[*row[:2], row[3]] for row in data["costs"]])
    yields = gp.Parameter(m, "yields", domain=[k, i, o], records=data["yields"])
    can = gp.Set(m, "can", domain=[k, i], records=[row[:2] for row in data["costs"]], description="feed of a mode")
    crude_max = gp.Parameter(m, "crude_max", domain=i, records=list(data["crude_max"].items()))
    crude_cost = gp.Parameter(
        m, "crude_cost", domain=[i, t], records=[(c, f"t{n}", v) for c, n, v in data["crude_cost"]]
    )
    octane = gp.Parameter(m, "octane", domain=i, records=list(data["octane"].items()))
    vapor = gp.Parameter(m, "vapor", domain=i, records=list(data["vapor"].items()))
    fuel_share = gp.Parameter(m, "fuel_share", domain=i, records=list(data["fuel_share"].items()))
    octane_min = gp.Parameter(m, "octane_min", domain=p, records=list(data["octane_min"].items()))
    vapor_max = gp.Parameter(m, "vapor_max", domain=p, records=list(data["vapor_max"].items()))
    blend_cost, store_max, store_cost, loss, delivery = (
        gp.Parameter(m, label, domain=p, records=[(row[0], row[c]) for row in data["products"]])
        for label, c in (("blend_cost", 1), ("store_max", 2), ("store_cost", 3), ("loss", 4), ("delivery", 5))
    )
    demand = gp.Parameter(m, "demand", domain=[p, t], records=[(q, f"t{n}", v) for q, n, v in data["demand"]])
    price = gp.Parameter(m, "price", domain=[p, t], records=[(q, f"t{n}", v) for q, n, v in data["price"]])
    price_step = gp.Parameter(m, "price_step", domain=s, records=list(zip(s.toList(), data["price_steps"])))
    demand_step = gp.Parameter(m, "demand_step", domain=s, records=list(zip(s.toList(), data["demand_steps"])))
    usable = gp.Set(m, "usable", domain=s, records=s.toList()[:-1])
    rate = gp.Parameter(m, "rate", domain=loan, records=[row[:2] for row in data["loans"]])

    working = gp.Variable(m, "working", type="binary", domain=t, description="0 in the period of the shutdown")
    feed = gp.Variable(m, "feed", type="positive", domain=[k, i, t], description="material processed in a mode")
    runs = gp.Variable(m, "runs", type="binary", domain=[k, t])
    starts = gp.Variable(m, "starts", type="binary", domain=[k, t], description="mode was not used one period before")
    mix = gp.Variable(m, "mix", type="positive", domain=[i, p, t], description="intermediate product used in a product")
    sales = gp.Variable(m, "sales", type="positive", domain=[p, t, s])
    level = gp.Variable(m, "level", type="binary", domain=[p, t, s], description="price step is chosen")
    storage = gp.Variable(m, "storage", type="positive", domain=[p, t])
    storage.up[p, t] = store_max[p]
    borrowed = gp.Variable(m, "borrowed", type="positive", domain=[loan, t])
    borrowed.up[loan, t] = gp.Parameter(m, "loan_max", domain=loan, records=[[r[0], r[2]] for r in data["loans"]])[loan]
    borrowed.fx[loan, periods[-1]] = 0
    cash = gp.Variable(m, "cash", domain=t, description="cash flow")

    crude_limit = gp.Equation(m, "crude_limit", domain=[i, t])
    crude_limit[crude[i], t] = gp.Sum(can[k, i], feed[k, i, t]) <= crude_max[i]
    def_start = gp.Equation(m, "def_start", domain=[k, t])
    def_start[k, t].where[gp.Ord(t) > 1] = starts[k, t] >= runs[k, t] - runs[k, t.lag(1)]
    capacity_limit = gp.Equation(m, "capacity_limit", domain=[k, t])
    capacity_limit[k, t] = gp.Sum(can[k, i], feed[k, i, t]) <= capacity[k] * (1 - setup_time[k] * starts[k, t])
    one_mode = gp.Equation(m, "one_mode", domain=[unit, t])
    one_mode[unit, t] = gp.Sum(of[k, unit], runs[k, t]) <= 1
    only_running = gp.Equation(m, "only_running", domain=[k, t])
    only_running[k, t] = gp.Sum(can[k, i], feed[k, i, t]) <= 1e6 * runs[k, t]
    lube_limit = gp.Equation(m, "lube_limit", domain=t)
    lube_limit[t] = gp.Sum([of[k, "lube"], can[k, i], o], feed[k, i, t] * yields[k, i, o]) <= data["lube_limit"]

    premium_ratio = gp.Equation(m, "premium_ratio", domain=t)
    premium_ratio[t] = (
        gp.Sum(blend[i, "Premium Gasoline"], mix[i, "Premium Gasoline", t])
        >= gp.Sum(blend[i, "Regular Gasoline"], mix[i, "Regular Gasoline", t]) * data["premium_share"]
    )
    octane_limit = gp.Equation(m, "octane_limit", domain=[p, t])
    octane_limit[p, t].where[octane_min[p]] = gp.Sum(blend[i, p], mix[i, p, t] * (octane[i] - octane_min[p])) >= 0
    vapor_limit = gp.Equation(m, "vapor_limit", domain=[p, t])
    vapor_limit[p, t].where[vapor_max[p]] = gp.Sum(blend[i, p], mix[i, p, t] * (vapor[i] - vapor_max[p])) <= 0
    fuel_oil = gp.Equation(m, "fuel_oil", domain=[i, t], description="fixed proportions")
    fuel_oil[i, t].where[blend[i, "Fuel Oil"]] = mix[i, "Fuel Oil", t] == fuel_share[i] * mix["Residuum", "Fuel Oil", t]
    balance = gp.Equation(m, "balance", domain=[i, t], description="intermediate products")
    balance[i, t].where[~crude[i]] = gp.Sum(blend[i, p], mix[i, p, t]) <= gp.Sum(
        can[k, o], feed[k, o, t] * yields[k, o, i]
    ) - gp.Sum(can[k, i], feed[k, i, t])

    def_storage = gp.Equation(m, "def_storage", domain=[p, t])
    def_storage[p, t] = storage[p, t] == (1 - loss[p]) * gp.Sum(
        tt.where[gp.Ord(tt) <= gp.Ord(t)], gp.Sum(blend[i, p], mix[i, p, tt]) - gp.Sum(usable[s], sales[p, tt, s])
    )
    one_price = gp.Equation(m, "one_price", domain=[p, t])
    one_price[p, t] = gp.Sum(usable[s], level[p, t, s]) == 1
    demand_min = gp.Equation(m, "demand_min", domain=[p, t, s])
    needs = gp.Set(m, "needs", domain=p, records=[q for q in p.toList() if minimum_for_lube or q != "Lube Oil"])
    demand_min[needs[p], t, usable[s]] = sales[p, t, s] >= level[p, t, s] * demand[p, t] * demand_step[s]
    demand_max = gp.Equation(m, "demand_max", domain=[p, t, s])
    demand_max[p, t, usable[s]] = sales[p, t, s] <= level[p, t, s] * demand[p, t] * demand_step[s.lead(1)]
    one_shutdown = gp.Equation(m, "one_shutdown")
    one_shutdown[...] = gp.Sum(t, working[t]) == gp.Card(t) - 1
    shutdown = gp.Equation(m, "shutdown", domain=t)
    shutdown[t] = gp.Sum([of[k, "distill"], can[k, i]], feed[k, i, t]) <= 1e6 * working[t]

    cash_flow = gp.Equation(m, "cash_flow", domain=t)
    cash_flow[t] = cash[t] == gp.Sum(
        [p, usable[s]], sales[p, t, s] * (price[p, t] * price_step[s] - delivery[p])
    ) - gp.Sum(
        can[k, i],
        feed[k, i, t] * (crude_cost[i, t] + process_cost[k, i] + (1 - gp.Sum(o, yields[k, i, o])) * waste_cost[k, i]),
    ) - gp.Sum(k, setup_cost[k] * starts[k, t]) - gp.Sum(blend[i, p], mix[i, p, t] * blend_cost[p]) - (
        1 - working[t]
    ) * data["shutdown_cost"] - gp.Sum(p, storage[p, t] * store_cost[p]) - data["fixed_cost"] + gp.Sum(
        loan, borrowed[loan, t] - (1 + rate[loan]) * borrowed[loan, t.lag(1)]
    )
    solvent = gp.Equation(m, "solvent", domain=t)
    solvent[t] = data["initial_cash"] + gp.Sum(tt.where[gp.Ord(tt) <= gp.Ord(t)], cash[tt]) >= 0

    model = gp.Model(
        m,
        "refining",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum(t, cash[t] / (1 + data["discount"]) ** gp.Ord(t)),
    )
    model.solve(options=gp.Options(relative_optimality_gap=1e-6, time_limit=100), solver_options={"threads": 4})
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), model.status
    assert model.solve_status == gp.SolveStatus.NormalCompletion
    closed = [label for label, value in working.toDict().items() if value < 0.5]
    return {"objective": model.objective_value, "shutdown": closed}
