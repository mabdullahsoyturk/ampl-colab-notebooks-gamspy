"""Batch process scheduling on a state-task network (authors/fdabrandao/cookbook/batch_processessing.ipynb).

Example of Kondili, Pantelides and Sargent (1993) with a horizon of 16 hours, the instance the notebook solves.
"""

import gamspy as gp

HORIZON = 16
STATES = {  # capacity, initial stock, price
    "Feed_A": (500, 500, 0),
    "Feed_B": (500, 500, 0),
    "Feed_C": (500, 500, 0),
    "Hot_A": (100, 0, -100),
    "Int_AB": (200, 0, -100),
    "Int_BC": (150, 0, -100),
    "Impure_E": (100, 0, -100),
    "Product_1": (500, 0, 10),
    "Product_2": (500, 0, 10),
}
INPUTS = [  # state, task, fraction of the batch
    ("Feed_A", "Heating", 1.0),
    ("Feed_B", "Reaction_1", 0.5),
    ("Feed_C", "Reaction_1", 0.5),
    ("Feed_C", "Reaction_3", 0.2),
    ("Hot_A", "Reaction_2", 0.4),
    ("Int_AB", "Reaction_3", 0.8),
    ("Int_BC", "Reaction_2", 0.6),
    ("Impure_E", "Separation", 1.0),
]
OUTPUTS = [  # task, state, duration, fraction of the batch
    ("Heating", "Hot_A", 1, 1.0),
    ("Reaction_2", "Product_1", 2, 0.4),
    ("Reaction_2", "Int_AB", 2, 0.6),
    ("Reaction_1", "Int_BC", 2, 1.0),
    ("Reaction_3", "Impure_E", 1, 1.0),
    ("Separation", "Int_AB", 2, 0.1),
    ("Separation", "Product_2", 1, 0.9),
]
REACTIONS = ["Reaction_1", "Reaction_2", "Reaction_3"]
MAX_BATCH = {("Heater", "Heating"): 100, ("Still", "Separation"): 200}
MAX_BATCH |= {(unit, task): 80 for unit in ("Reactor_1", "Reactor_2") for task in REACTIONS}
START_COST = 1


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=range(HORIZON + 1), description="time")
    t1 = gp.Alias(m, "t1", t)
    s = gp.Set(m, "s", records=list(STATES), description="states")
    i = gp.Set(m, "i", records=["Heating", *REACTIONS, "Separation"], description="tasks")
    j = gp.Set(m, "j", records=["Heater", "Reactor_1", "Reactor_2", "Still"], description="units")
    capacity, initial, price = (
        gp.Parameter(m, name, domain=s, records=[(k, v[n]) for k, v in STATES.items()])
        for n, name in enumerate(("capacity", "initial", "price"))
    )
    rho_in = gp.Parameter(m, "rho_in", domain=[s, i], records=INPUTS)
    rho_out = gp.Parameter(m, "rho_out", domain=[i, s], records=[(a, b, v) for a, b, _, v in OUTPUTS])
    delay = gp.Parameter(m, "delay", domain=[i, s], records=[(a, b, v) for a, b, v, _ in OUTPUTS])
    duration = gp.Parameter(m, "duration", domain=i)
    duration[i] = gp.Smax(s, delay[i, s])
    max_batch = gp.Parameter(m, "max_batch", domain=[j, i], records=[(*k, v) for k, v in MAX_BATCH.items()])
    can = gp.Set(m, "can", domain=[j, i], description="unit can do the task")
    can[j, i] = max_batch[j, i] > 0

    start = gp.Variable(m, "start", type="binary", domain=[i, j, t], description="task starts in unit")
    batch = gp.Variable(m, "batch", type="positive", domain=[i, j, t], description="size of the batch")
    stock = gp.Variable(m, "stock", type="positive", domain=[s, t])
    stock.up[s, t] = capacity[s]
    content = gp.Variable(m, "content", type="positive", domain=[j, t], description="material in the unit")
    content.fx[j, str(HORIZON)] = 0

    allocation = gp.Equation(m, "allocation", domain=[j, t], description="one task at a time")
    running = can[j, i] & (t1.val <= t.val) & (t1.val >= t.val - duration[i] + 1)
    allocation[j, t] = gp.Sum(gp.Domain(i, t1).where[running], start[i, j, t1]) <= 1
    delivered = rho_out[i, s] * batch[i, j, t.lag(delay[i, s])]
    state_balance = gp.Equation(m, "state_balance", domain=[s, t])
    state_balance[s, t] = stock[s, t] == stock[s, t.lag(1)] + initial[s].where[t.first] + gp.Sum(
        gp.Domain(i, j).where[can[j, i] & rho_out[i, s]], delivered
    ) - gp.Sum(can[j, i], rho_in[s, i] * batch[i, j, t])
    batch_max = gp.Equation(m, "batch_max", domain=[i, j, t])
    batch_max[i, j, t].where[can[j, i]] = batch[i, j, t] <= max_batch[j, i] * start[i, j, t]
    unit_balance = gp.Equation(m, "unit_balance", domain=[j, t])
    unit_balance[j, t] = content[j, t] == content[j, t.lag(1)] + gp.Sum(i.where[can[j, i]], batch[i, j, t]) - gp.Sum(
        gp.Domain(i, s).where[can[j, i] & rho_out[i, s]], delivered
    )

    value = gp.Sum(s, price[s] * stock[s, str(HORIZON)])
    cost = START_COST * gp.Sum(gp.Domain(j, i, t).where[can[j, i]], start[i, j, t])
    model = gp.Model(m, "batches", equations=m.getEquations(), problem="MIP", sense="max", objective=value - cost)
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
