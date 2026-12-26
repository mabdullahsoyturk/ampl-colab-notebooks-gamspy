"""Activity analysis as LP and as complementarity problem (authors/marcos-dv/tutorials/PATH_solver_example.ipynb).

Upstream sends both to PATH on the NEOS server; here the LP is solved with
CPLEX and the equilibrium with PATH. The saved output of the LP in the notebook
is a useless point (all levels above 100000, zero duals): PATH ignores the
objective, and only finds a feasible point.
"""

import gamspy as gp

COST = {"P1": 2450, "P1a": 1290, "P2": 1850, "P2a": 3700, "P2b": 2150, "P3": 2200, "P3c": 2370, "P4": 2170}
DEMAND = {"AA1": 70000, "AC1": 80000, "BC1": 90000, "BC2": 70000, "NA2": 400000, "NA3": 800000}
IO = {
    "AA1": (60, 8, 8, 40, 15, 70, 25, 60),
    "AC1": (20, 0, 10, 40, 35, 30, 40, 20),
    "BC1": (10, 20, 15, 35, 15, 15, 30, 15),
    "BC2": (15, 20, 10, 10, 15, 15, 30, 10),
    "NA2": (938, 1180, 945, 278, 1182, 896, 1029, 1397),
    "NA3": (295, 770, 440, 430, 315, 400, 370, 450),
}


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(DEMAND), description="products")
    j = gp.Set(m, "j", records=list(COST), description="activities")
    cost = gp.Parameter(m, "cost", domain=j, records=list(COST.items()))
    demand = gp.Parameter(m, "demand", domain=i, records=list(DEMAND.items()))
    io = gp.Parameter(m, "io", domain=[i, j], records=[(p, a, v) for p, row in IO.items() for a, v in zip(COST, row)])

    level = gp.Variable(m, "level", type="positive", domain=j)
    price = gp.Variable(m, "price", type="positive", domain=i)
    meet = gp.Equation(m, "meet", domain=i, description="output meets demand, perpendicular to price")
    meet[i] = gp.Sum(j, io[i, j] * level[j]) >= demand[i]
    profit = gp.Equation(m, "profit", domain=j, description="no activity is profitable, perpendicular to level")
    profit[j] = cost[j] >= gp.Sum(i, price[i] * io[i, j])

    total = gp.Sum(j, cost[j] * level[j])
    minimum = gp.Model(m, "minimum", equations=[meet], problem="LP", sense="min", objective=total)
    minimum.solve()
    assert minimum.status == gp.ModelStatus.OptimalGlobal
    result = {
        "lp": {
            "objective": minimum.objective_value,
            "level": level.toDict(),
            "price": dict(meet.records[["i", "marginal"]].to_numpy()),
        }
    }

    level.l[j], price.l[i] = 0, 0
    equilibrium = gp.Model(m, "equilibrium", problem="MCP", matches={meet: price, profit: level})
    equilibrium.solve(solver="PATH")
    assert equilibrium.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal), equilibrium.status
    spent = gp.Parameter(m, "spent")
    spent[...] = gp.Sum(j, cost[j] * level.l[j])
    result["equilibrium"] = {"cost": float(spent.toValue()), "level": level.toDict(), "price": price.toDict()}
    return result


if __name__ == "__main__":
    print(solve())
