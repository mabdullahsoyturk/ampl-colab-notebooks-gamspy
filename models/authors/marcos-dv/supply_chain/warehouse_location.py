"""Storage centers between farms and a plant (authors/marcos-dv/supply_chain/warehouse_location.ipynb).

The notebook draws new coordinates in every run; data/marcos-dv has one draw.
"""

import json
import math
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "marcos-dv" / "warehouse_location.json"
TRANSPORT, OPEN, CAPACITY, DEMAND = 3, 1000, 100, 300


def solve():
    data = json.loads(DATA.read_text())
    m = gp.Container()
    f = gp.Set(m, "f", records=list(data["farms"]), description="farms")
    s = gp.Set(m, "s", records=list(data["centers"]), description="storage centers")
    to_center = gp.Parameter(
        m,
        "to_center",
        domain=[f, s],
        records=[(a, b, math.dist(p, q)) for a, p in data["farms"].items() for b, q in data["centers"].items()],
    )
    to_plant = gp.Parameter(
        m, "to_plant", domain=s, records=[(b, math.dist(q, data["plant"])) for b, q in data["centers"].items()]
    )
    y = gp.Variable(m, "y", type="binary", domain=s, description="center is open")
    x_in = gp.Variable(m, "x_in", type="positive", domain=[f, s], description="farm to center")
    x_out = gp.Variable(m, "x_out", type="positive", domain=s, description="center to plant")

    one_center = gp.Equation(m, "one_center")
    one_center[...] = gp.Sum(s, y[s]) >= 1
    capacity = gp.Equation(m, "capacity", domain=f)
    capacity[f] = gp.Sum(s, x_in[f, s]) <= CAPACITY
    demand = gp.Equation(m, "demand")
    demand[...] = gp.Sum(s, x_out[s]) >= DEMAND
    flow = gp.Equation(m, "flow", domain=s)
    flow[s] = gp.Sum(f, x_in[f, s]) == x_out[s]
    open_in = gp.Equation(m, "open_in", domain=[f, s])
    open_in[f, s] = x_in[f, s] <= CAPACITY * y[s]
    open_out = gp.Equation(m, "open_out", domain=s)
    open_out[s] = x_out[s] <= DEMAND * y[s]

    location = gp.Model(
        m,
        "location",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=TRANSPORT * (gp.Sum([f, s], to_center[f, s] * x_in[f, s]) + gp.Sum(s, to_plant[s] * x_out[s]))
        + OPEN * gp.Sum(s, y[s]),
    )
    location.solve(options=gp.Options(relative_optimality_gap=0))
    assert location.status == gp.ModelStatus.OptimalGlobal
    return {"objective": location.objective_value, "open": [k for k, v in y.toDict().items() if v > 0.5]}


if __name__ == "__main__":
    print(solve())
