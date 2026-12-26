"""Continuous lemonade stand (authors/gomfy/ampl-lecture/plot_feasible_region.ipynb).

Only the model is translated, the figure of the feasible region is left out.
"""

import gamspy as gp

PROFIT = {"lemonade": 1.5, "iced_tea": 1.0}
LIMIT = {"lemon": 10, "tea_bag": 8, "sugar": 20}
USAGE = [("lemon", "lemonade", 1), ("tea_bag", "iced_tea", 1), ("sugar", "lemonade", 2), ("sugar", "iced_tea", 1)]


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=list(PROFIT), description="products")
    i = gp.Set(m, "i", records=list(LIMIT), description="ingredients")
    profit = gp.Parameter(m, "profit", domain=j, records=list(PROFIT.items()))
    limit = gp.Parameter(m, "limit", domain=i, records=list(LIMIT.items()))
    usage = gp.Parameter(m, "usage", domain=[i, j], records=USAGE)

    make = gp.Variable(m, "make", type="positive", domain=j)
    ingredients = gp.Equation(m, "ingredients", domain=i)
    ingredients[i] = gp.Sum(j, usage[i, j] * make[j]) <= limit[i]

    model = gp.Model(
        m, "lemonade", equations=[ingredients], problem="LP", sense="max", objective=gp.Sum(j, profit[j] * make[j])
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "make": make.toDict()}


if __name__ == "__main__":
    print(solve())
