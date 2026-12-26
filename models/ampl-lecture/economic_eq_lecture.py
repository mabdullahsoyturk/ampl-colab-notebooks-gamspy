"""Economic equilibrium as a cost minimising LP and as an MCP (ampl-lecture/economic_eq_lecture.ipynb)."""

import gamspy as gp
import numpy as np
import pandas as pd

COST = {"P1": 2450, "P1a": 1290, "P2": 1850, "P2a": 3700, "P2b": 2150, "P3": 2200, "P3c": 2370, "P4": 2170}
DEMAND = {"AA1": 70000, "AC1": 80000, "BC1": 90000, "BC2": 70000, "NA2": 400000, "NA3": 800000}
IO = pd.DataFrame(
    [
        [60, 8, 8, 40, 15, 70, 25, 60],
        [20, 0, 10, 40, 35, 30, 40, 20],
        [10, 20, 15, 35, 15, 15, 30, 15],
        [15, 20, 10, 10, 15, 15, 30, 10],
        [938, 1180, 945, 278, 1182, 896, 1029, 1397],
        [295, 770, 440, 430, 315, 400, 370, 450],
    ],
    index=list(DEMAND),
    columns=list(COST),
)


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(DEMAND), description="products")
    j = gp.Set(m, "j", records=list(COST), description="activities")
    cost = gp.Parameter(m, "cost", domain=j, records=np.array(list(COST.values())))
    demand = gp.Parameter(m, "demand", domain=i, records=np.array(list(DEMAND.values())))
    io = gp.Parameter(m, "io", domain=[i, j], records=IO, uels_on_axes=True, description="output per unit of activity")

    level = gp.Variable(m, "level", type="positive", domain=j, description="activity levels")
    price = gp.Variable(m, "price", type="positive", domain=i, description="product prices")

    # Cost minimisation. The marginals of the demand constraints are the equilibrium prices.
    meet_demand = gp.Equation(m, "meet_demand", domain=i)
    meet_demand[i] = gp.Sum(j, io[i, j] * level[j]) >= demand[i]
    no_profit = gp.Equation(m, "no_profit", domain=j)
    no_profit[j] = cost[j] >= gp.Sum(i, price[i] * io[i, j])

    lp = gp.Model(
        m, "econmin", equations=[meet_demand], problem="LP", sense="min", objective=gp.Sum(j, cost[j] * level[j])
    )
    lp.solve()
    assert lp.status == gp.ModelStatus.OptimalGlobal
    result = {"objective": lp.objective_value, "level": level.toDict(), "demand_dual": meet_demand.toDict("marginal")}

    # Equilibrium: production exceeds demand only at price zero, an activity runs only if it breaks even.
    level.l[j] = 0
    price.l[i] = 0
    mcp = gp.Model(m, "econ", problem="MCP", matches={meet_demand: price, no_profit: level})
    mcp.solve(solver="PATH")
    assert mcp.status == gp.ModelStatus.OptimalGlobal
    result["mcp_cost"] = float(gp.Sum(j, cost[j] * level.l[j]).toValue())
    result["mcp_level"] = level.toDict()
    result["mcp_price"] = price.toDict()
    return result


if __name__ == "__main__":
    print(solve())
