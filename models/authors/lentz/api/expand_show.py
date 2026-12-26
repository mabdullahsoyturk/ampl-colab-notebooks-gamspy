"""Diet problem with a look at the generated equations (authors/lentz/api/expand_show.ipynb).

The equation listing of GAMS plays the role of AMPL's `expand`.
"""

import gamspy as gp

FOODS = {  # food: (cost, vitamins A, B1, B2, C per package)
    "BEEF": (3.19, 60, 10, 15, 20),
    "CHK": (2.59, 8, 20, 20, 0),
    "FISH": (2.29, 8, 15, 10, 10),
    "HAM": (2.89, 40, 35, 10, 40),
    "MCH": (1.89, 15, 15, 15, 35),
    "MTL": (1.99, 70, 15, 15, 30),
    "SPG": (1.99, 25, 25, 15, 50),
    "TUR": (2.49, 60, 15, 10, 20),
}
NUTRIENTS = ["A", "B1", "B2", "C"]


def solve():
    m = gp.Container()
    j = gp.Set(m, "food", records=list(FOODS))
    i = gp.Set(m, "nutr", records=NUTRIENTS, description="nutrients")
    cost = gp.Parameter(m, "cost", domain=j, records=[(f, v[0]) for f, v in FOODS.items()])
    amt = gp.Parameter(
        m, "amt", domain=[i, j], records=[(n, f, v) for f, row in FOODS.items() for n, v in zip(NUTRIENTS, row[1:])]
    )
    n_min = gp.Parameter(m, "n_min", domain=i, records=[(n, 700) for n in NUTRIENTS])
    n_max = gp.Parameter(m, "n_max", domain=i, records=[(n, 10000) for n in NUTRIENTS])

    buy = gp.Variable(m, "buy", type="positive", domain=j, description="packages of each food")
    buy.up[j] = 100
    diet_min = gp.Equation(m, "diet_min", domain=i)
    diet_min[i] = gp.Sum(j, amt[i, j] * buy[j]) >= n_min[i]
    diet_max = gp.Equation(m, "diet_max", domain=i)
    diet_max[i] = gp.Sum(j, amt[i, j] * buy[j]) <= n_max[i]

    diet = gp.Model(
        m,
        "diet",
        equations=[diet_min, diet_max],
        problem="LP",
        sense="min",
        objective=gp.Sum(j, cost[j] * buy[j]),
    )
    diet.solve(options=gp.Options(equation_listing_limit=10))
    assert diet.status == gp.ModelStatus.OptimalGlobal
    return {"objective": diet.objective_value, "buy": buy.toDict(), "listing": diet.getEquationListing()}


if __name__ == "__main__":
    result = solve()
    print(result.pop("listing"))
    print(result)
