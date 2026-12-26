"""Find an irreducible infeasible subset of a diet problem (authors/marcos-dv/tutorials/diagnose_infeasibility.ipynb).

The notebook asks Gurobi for the subset (iisfind=1). Here a deletion filter
finds it with a series of LPs: a bound or constraint is dropped for good if the
rest is still infeasible without it.
"""

import gamspy as gp

NUTRIENTS = {  # bounds and content of the foods
    "A": (700, 20000, 60, 8, 8, 40, 15, 70, 25, 60),
    "C": (700, 20000, 20, 0, 10, 40, 35, 30, 50, 20),
    "B1": (700, 20000, 10, 20, 15, 35, 15, 15, 25, 15),
    "B2": (700, 20000, 15, 20, 10, 10, 15, 15, 15, 10),
    "NA": (0, 40000, 938, 2180, 945, 278, 1182, 896, 1329, 1397),
    "CAL": (16000, 24000, 295, 770, 440, 430, 315, 400, 370, 450),
}
COST = {"BEEF": 3.19, "CHK": 2.59, "FISH": 2.29, "HAM": 2.89, "MCH": 1.89, "MTL": 1.99, "SPG": 1.99, "TUR": 2.49}


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(NUTRIENTS), description="nutrients")
    j = gp.Set(m, "j", records=list(COST), description="foods")
    side = gp.Set(m, "side", records=["lower", "upper"])
    cost = gp.Parameter(m, "cost", domain=j, records=list(COST.items()))
    n = gp.Parameter(
        m,
        "n",
        domain=[i, side],
        records=[(k, s, v) for k, row in NUTRIENTS.items() for s, v in zip(["lower", "upper"], row)],
    )
    amount = gp.Parameter(
        m, "amount", domain=[i, j], records=[(k, f, v) for k, r in NUTRIENTS.items() for f, v in zip(COST, r[2:])]
    )
    f = gp.Parameter(m, "f", domain=side, records=[("lower", 2), ("upper", 10)], description="bounds of all foods")
    diet_on = gp.Set(m, "diet_on", domain=[i, side], description="constraints that are kept")
    diet_on[i, side] = True
    food_on = gp.Set(m, "food_on", domain=[j, side], description="bounds that are kept")
    food_on[j, side] = True

    buy = gp.Variable(m, "buy", domain=j)
    diet_lower = gp.Equation(m, "diet_lower", domain=i)
    diet_lower[i].where[diet_on[i, "lower"]] = gp.Sum(j, amount[i, j] * buy[j]) >= n[i, "lower"]
    diet_upper = gp.Equation(m, "diet_upper", domain=i)
    diet_upper[i].where[diet_on[i, "upper"]] = gp.Sum(j, amount[i, j] * buy[j]) <= n[i, "upper"]
    food_lower = gp.Equation(m, "food_lower", domain=j)
    food_lower[j].where[food_on[j, "lower"]] = buy[j] >= f["lower"]
    food_upper = gp.Equation(m, "food_upper", domain=j)
    food_upper[j].where[food_on[j, "upper"]] = buy[j] <= f["upper"]
    diet = gp.Model(
        m, "diet", equations=m.getEquations(), problem="LP", sense="min", objective=gp.Sum(j, cost[j] * buy[j])
    )

    def infeasible():
        diet.solve(solver="CPLEX", solver_options={"preind": 0})
        return diet.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.InfeasibleNoSolution)

    assert infeasible()
    subset = {"Diet": [], "Buy": []}
    for name, members, kept in (("Diet", i, diet_on), ("Buy", j, food_on)):
        for element in members.toList():
            for s in ("upper", "lower"):
                kept[element, s] = False
                if not infeasible():
                    kept[element, s] = True
                    subset[name].append(f"{element} {s}")
    return {"infeasible_subset": subset}


if __name__ == "__main__":
    print(solve())
