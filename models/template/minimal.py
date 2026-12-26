"""Power plant dispatch with reserve and ramp limits (template/minimal.ipynb).

Hours are numbered 0 to 23. As upstream, the ramp limit is not applied to the first two hours (t > 1), and the
absolute value of the output change is written as two linear constraints.
"""

import gamspy as gp
import pandas as pd

PLANTS = pd.DataFrame(
    {
        "capacity": [500, 600, 400, 450, 1000, 200, 300],
        "cost": [50, 55, 40, 42, 30, 0, 0],
        "ramp": [100, 120, 80, 90, 50, 300, 400],
    },
    index=["Coal_1", "Coal_2", "Gas_1", "Gas_2", "Nuclear_1", "Solar_1", "Wind_1"],
)
DEMAND = [800, 750, 700, 680, 660, 700, 850, 1000, 1200, 1300, 1400, 1350]
DEMAND += [1250, 1150, 1100, 1080, 1050, 1100, 1150, 1200, 1300, 1200, 1000, 900]


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=PLANTS.index, description="plants")
    t = gp.Set(m, "t", records=range(24), description="hours")
    capacity = gp.Parameter(m, "capacity", domain=p, records=PLANTS["capacity"].reset_index())
    cost = gp.Parameter(m, "cost", domain=p, records=PLANTS["cost"].reset_index())
    ramp = gp.Parameter(m, "ramp", domain=p, records=PLANTS["ramp"].reset_index())
    demand = gp.Parameter(m, "demand", domain=t, records=list(enumerate(DEMAND)))

    gen = gp.Variable(m, "gen", type="positive", domain=[p, t], description="output in MW")
    gen.up[p, t] = capacity[p]
    gen.up["Wind_1", t] = 300
    gen.fx["Solar_1", t].where[(t.val < 6) | (t.val > 18)] = 0

    meet_demand = gp.Equation(m, "meet_demand", domain=t, description="demand plus 10% spinning reserve")
    meet_demand[t] = gp.Sum(p, gen[p, t]) >= 1.1 * demand[t]
    ramp_up = gp.Equation(m, "ramp_up", domain=[p, t])
    ramp_up[p, t].where[t.val > 1] = gen[p, t] - gen[p, t.lag(1)] <= ramp[p]
    ramp_down = gp.Equation(m, "ramp_down", domain=[p, t])
    ramp_down[p, t].where[t.val > 1] = gen[p, t.lag(1)] - gen[p, t] <= ramp[p]

    model = gp.Model(
        m,
        "power",
        equations=m.getEquations(),
        problem="LP",
        sense="min",
        objective=gp.Sum([p, t], cost[p] * gen[p, t]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "gen": gen.toDict()}


if __name__ == "__main__":
    print(solve())
