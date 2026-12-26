"""Diet problem of the AMPL book, chapter 2 (ampl-book/diet.ipynb)."""

import gamspy as gp
import pandas as pd

FOOD = pd.DataFrame(
    {"cost": [3.19, 2.59, 2.29, 2.89, 1.89, 1.99, 1.99, 2.49], "f_min": 0, "f_max": 100},
    index=["BEEF", "CHK", "FISH", "HAM", "MCH", "MTL", "SPG", "TUR"],
)
NUTR = pd.DataFrame({"n_min": 700, "n_max": 10000}, index=["A", "C", "B1", "B2"])
AMOUNT = pd.DataFrame(
    [
        [60, 8, 8, 40, 15, 70, 25, 60],
        [20, 0, 10, 40, 35, 30, 50, 20],
        [10, 20, 15, 35, 15, 15, 25, 15],
        [15, 20, 10, 10, 15, 15, 15, 10],
    ],
    index=NUTR.index,
    columns=FOOD.index,
)


def solve():
    m = gp.Container()
    food = gp.Set(m, "food", records=FOOD.index)
    nutr = gp.Set(m, "nutr", records=NUTR.index)
    cost = gp.Parameter(m, "cost", domain=food, records=FOOD["cost"].reset_index())
    f_min = gp.Parameter(m, "f_min", domain=food, records=FOOD["f_min"].reset_index())
    f_max = gp.Parameter(m, "f_max", domain=food, records=FOOD["f_max"].reset_index())
    n_min = gp.Parameter(m, "n_min", domain=nutr, records=NUTR["n_min"].reset_index())
    n_max = gp.Parameter(m, "n_max", domain=nutr, records=NUTR["n_max"].reset_index())
    amt = gp.Parameter(m, "amt", domain=[nutr, food], records=AMOUNT, uels_on_axes=True)

    buy = gp.Variable(m, "buy", type="positive", domain=food, description="packages of each food to buy")
    buy.lo[food] = f_min[food]
    buy.up[food] = f_max[food]

    diet_min = gp.Equation(m, "diet_min", domain=nutr)
    diet_min[nutr] = gp.Sum(food, amt[nutr, food] * buy[food]) >= n_min[nutr]
    diet_max = gp.Equation(m, "diet_max", domain=nutr)
    diet_max[nutr] = gp.Sum(food, amt[nutr, food] * buy[food]) <= n_max[nutr]

    model = gp.Model(
        m,
        "diet",
        equations=m.getEquations(),
        problem="LP",
        sense="min",
        objective=gp.Sum(food, cost[food] * buy[food]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "buy": buy.toDict()}


if __name__ == "__main__":
    print(solve())
