"""Diet problem re-solved with changed food prices (authors/fdabrandao/quick-start/nativediet.ipynb).

The same model and data are used by quick-start/pandasdiet, examples/quickstart and template/colab; the marginals of the
diet constraints after the first price change come from examples/quickstart.
"""

import gamspy as gp
import numpy as np
import pandas as pd

FOOD = ["BEEF", "CHK", "FISH", "HAM", "MCH", "MTL", "SPG", "TUR"]
COST = [3.59, 2.59, 2.29, 2.89, 1.89, 1.99, 1.99, 2.49]
NUTRIENTS = {  # minimum, maximum
    "A": (700, 20000),
    "C": (700, 20000),
    "B1": (700, 20000),
    "B2": (700, 20000),
    "NA": (0, 50000),
    "CAL": (16000, 24000),
}
AMOUNT = pd.DataFrame(
    [
        [60, 8, 8, 40, 15, 70, 25, 60],
        [20, 0, 10, 40, 35, 30, 50, 20],
        [10, 20, 15, 35, 15, 15, 25, 15],
        [15, 20, 10, 10, 15, 15, 15, 10],
        [928, 2180, 945, 278, 1182, 896, 1329, 1397],
        [295, 770, 440, 430, 315, 400, 379, 450],
    ],
    index=list(NUTRIENTS),
    columns=FOOD,
)


def solve():
    m = gp.Container()
    food = gp.Set(m, "food", records=FOOD)
    nutr = gp.Set(m, "nutr", records=list(NUTRIENTS))
    cost = gp.Parameter(m, "cost", domain=food, records=np.array(COST))
    n_min = gp.Parameter(m, "n_min", domain=nutr, records=[(k, v[0]) for k, v in NUTRIENTS.items()])
    n_max = gp.Parameter(m, "n_max", domain=nutr, records=[(k, v[1]) for k, v in NUTRIENTS.items()])
    amt = gp.Parameter(m, "amt", domain=[nutr, food], records=AMOUNT, uels_on_axes=True)

    buy = gp.Variable(m, "buy", type="positive", domain=food)
    buy.lo[food] = 2
    buy.up[food] = 10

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
    result = {}

    def resolve(name):
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        result[name] = model.objective_value

    resolve("objective")

    cost["BEEF"] = 5.01
    cost["HAM"] = 4.55
    resolve("dearer_beef_and_ham")
    low, high = diet_min.toDict("marginal"), diet_max.toDict("marginal")
    result["diet_dual"] = {k: low[k] + high[k] for k in NUTRIENTS}

    cost.setRecords(np.array([3, 5, 5, 6, 1, 2, 5.01, 4.55]))
    resolve("all_prices_changed")
    result["buy"] = buy.toDict()
    return result


if __name__ == "__main__":
    print(solve())
