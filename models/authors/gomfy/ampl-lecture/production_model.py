"""Generic production model for two stands and two seasons (authors/gomfy/ampl-lecture/production_model.ipynb).

The single season stands are the seasonal model with one season.
"""

import gamspy as gp

FEE = 2
LEMONADE = {
    "profit": {("lemonade", "all"): 1.5, ("iced_tea", "all"): 1.0},
    "limit": {"lemon": 10, "tea_bag": 8, "sugar": 20},
}
MULLED_WINE = {
    "profit": {("mulled_wine", "all"): 2.0, ("hot_tea", "all"): 1.5},
    "limit": {"spice": 12, "tea_bag": 8, "sugar": 30, "wine": 15},
}
TWO_SEASONS = {
    "profit": {
        ("lemonade", "winter"): 0.5,
        ("lemonade", "summer"): 1.5,
        ("iced_tea", "winter"): 0.75,
        ("iced_tea", "summer"): 1.0,
        ("mulled_wine", "winter"): 2,
        ("mulled_wine", "summer"): 0.25,
        ("hot_tea", "winter"): 1.5,
        ("hot_tea", "summer"): 0.75,
    },
    "limit": {"lemon": 10, "sugar": 50, "tea_bag": 16, "spice": 12, "wine": 15},
}
USAGE = {
    ("lemon", "lemonade"): 1,
    ("sugar", "lemonade"): 2,
    ("tea_bag", "iced_tea"): 1,
    ("sugar", "iced_tea"): 1,
    ("spice", "mulled_wine"): 2,
    ("sugar", "mulled_wine"): 4,
    ("wine", "mulled_wine"): 2,
    ("tea_bag", "hot_tea"): 1,
    ("sugar", "hot_tea"): 2,
}


def solve_production(data, cup_cost=0.0):
    products = list(dict.fromkeys(p for p, _ in data["profit"]))
    m = gp.Container()
    p = gp.Set(m, "p", records=products, description="products")
    s = gp.Set(m, "s", records=list(dict.fromkeys(s for _, s in data["profit"])), description="seasons")
    i = gp.Set(m, "i", records=list(data["limit"]), description="ingredients")
    profit = gp.Parameter(m, "profit", domain=[p, s], records=[(*k, v) for k, v in data["profit"].items()])
    limit = gp.Parameter(m, "limit", domain=i, records=list(data["limit"].items()))
    usage = gp.Parameter(m, "usage", domain=[i, p], records=[(*k, v) for k, v in USAGE.items() if k[1] in products])

    make = gp.Variable(m, "make", type="integer", domain=[p, s])
    ingredients = gp.Equation(m, "ingredients", domain=i)
    ingredients[i] = gp.Sum([p, s], usage[i, p] * make[p, s]) <= limit[i]

    model = gp.Model(
        m,
        "production",
        equations=[ingredients],
        problem="MIP",
        sense="max",
        objective=gp.Sum([p, s], (profit[p, s] - cup_cost) * make[p, s]) - FEE,
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    return {
        "lemonade": solve_production(LEMONADE),
        "mulled_wine": solve_production(MULLED_WINE),
        "two_seasons": solve_production(TWO_SEASONS),
        "two_seasons_with_cups": solve_production(TWO_SEASONS, cup_cost=0.1),
    }


if __name__ == "__main__":
    print(solve())
