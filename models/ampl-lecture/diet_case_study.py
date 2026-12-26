"""Diet case study: explicit LP, general model, infeasible data and whole packages (ampl-lecture/diet_case_study.ipynb).

The explicit model diet0 of the notebook is the general model without upper limits; it is solved here with the general
model by leaving the limits at infinity. The second data set is infeasible with the original sodium limit.
"""

import gamspy as gp
import numpy as np
import pandas as pd

FOOD = ["BEEF", "CHK", "FISH", "HAM", "MCH", "MTL", "SPG", "TUR"]
COST = [3.19, 2.59, 2.29, 2.89, 1.89, 1.99, 1.99, 2.49]
AMOUNT = pd.DataFrame(
    [
        [60, 8, 8, 40, 15, 70, 25, 60],
        [20, 0, 10, 40, 35, 30, 50, 20],
        [10, 20, 15, 35, 15, 15, 25, 15],
        [15, 20, 10, 10, 15, 15, 15, 10],
        [928, 2180, 945, 278, 1182, 896, 1329, 1397],
        [295, 770, 440, 430, 315, 400, 370, 450],
    ],
    index=["A", "C", "B1", "B2", "NA", "CAL"],
    columns=FOOD,
)
VITAMINS = ["A", "C", "B1", "B2"]
DIET_1 = {k: (700, 10000) for k in VITAMINS}
DIET_2 = {**{k: (700, 20000) for k in VITAMINS}, "NA": (0, 40000), "CAL": (16000, 24000)}
DIET_2A = {**DIET_2, "NA": (0, 50000)}


def solve_diet(nutrients, f_min=0, f_max=np.inf, integer=False):
    m = gp.Container()
    food = gp.Set(m, "food", records=FOOD)
    nutr = gp.Set(m, "nutr", records=list(nutrients))
    cost = gp.Parameter(m, "cost", domain=food, records=np.array(COST))
    n_min = gp.Parameter(m, "n_min", domain=nutr, records=[(k, v[0]) for k, v in nutrients.items()])
    n_max = gp.Parameter(m, "n_max", domain=nutr, records=[(k, v[1]) for k, v in nutrients.items()])
    amt = gp.Parameter(m, "amt", domain=[nutr, food], records=AMOUNT.loc[list(nutrients)], uels_on_axes=True)

    buy = gp.Variable(m, "buy", type="integer" if integer else "positive", domain=food)
    buy.lo[food] = f_min
    buy.up[food] = f_max

    diet_min = gp.Equation(m, "diet_min", domain=nutr)
    diet_min[nutr] = gp.Sum(food, amt[nutr, food] * buy[food]) >= n_min[nutr]
    diet_max = gp.Equation(m, "diet_max", domain=nutr)
    diet_max[nutr] = gp.Sum(food, amt[nutr, food] * buy[food]) <= n_max[nutr]

    model = gp.Model(
        m,
        "diet",
        equations=m.getEquations(),
        problem="MIP" if integer else "LP",
        sense="min",
        objective=gp.Sum(food, cost[food] * buy[food]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    if model.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.InfeasibleNoSolution):
        return "infeasible"
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    no_limit = {k: (700, np.inf) for k in VITAMINS}
    return {
        "diet0": solve_diet(no_limit),
        "diet": solve_diet(DIET_1, 0, 100),
        "diet2": solve_diet(DIET_2, 2, 10),
        "diet2a": solve_diet(DIET_2A, 2, 10),
        "diet2a_integer": solve_diet(DIET_2A, 2, 10, integer=True),
    }


if __name__ == "__main__":
    print(solve())
