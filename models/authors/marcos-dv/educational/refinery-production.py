"""Refinery production with shadow prices (authors/marcos-dv/educational/refinery-production.ipynb)."""

import gamspy as gp

PRODUCTS = {"gasoline": (24000, 108), "kerosine": (2000, 72), "fuel oil": (6000, 63), "residual": (2500, 30)}
CRUDES = {"crude 1": (28000, 72, 1.5), "crude 2": (15000, 45, 3)}  # available, price, process cost
YIELDS = {"crude 1": (80, 5, 10, 5), "crude 2": (44, 10, 36, 10)}  # percent, in the order of PRODUCTS


def solve():
    m = gp.Container()
    c = gp.Set(m, "c", records=list(CRUDES), description="crudes")
    p = gp.Set(m, "p", records=list(PRODUCTS), description="products")
    capacity = gp.Parameter(m, "capacity", domain=p, records=[(k, v[0]) for k, v in PRODUCTS.items()])
    price = gp.Parameter(m, "price", domain=p, records=[(k, v[1]) for k, v in PRODUCTS.items()])
    available = gp.Parameter(m, "available", domain=c, records=[(k, v[0]) for k, v in CRUDES.items()])
    crude_cost = gp.Parameter(
        m,
        "crude_cost",
        domain=c,
        records=[(k, v[1] + v[2]) for k, v in CRUDES.items()],
        description="price + processing",
    )
    yields = gp.Parameter(
        m, "yields", domain=[p, c], records=[(q, k, v) for k, row in YIELDS.items() for q, v in zip(PRODUCTS, row)]
    )

    x = gp.Variable(m, "x", type="positive", domain=c, description="crude consumption")
    y = gp.Variable(m, "y", type="positive", domain=p, description="production")
    balance = gp.Equation(m, "balance", domain=p)
    balance[p] = y[p] == gp.Sum(c, yields[p, c] * x[c]) / 100
    feed_limit = gp.Equation(m, "feed_limit", domain=c)
    feed_limit[c] = x[c] <= available[c]
    cap_limit = gp.Equation(m, "cap_limit", domain=p)
    cap_limit[p] = y[p] <= capacity[p]

    refinery = gp.Model(
        m,
        "refinery",
        equations=[balance, feed_limit, cap_limit],
        problem="LP",
        sense="max",
        objective=gp.Sum(p, price[p] * y[p]) - gp.Sum(c, crude_cost[c] * x[c]),
    )
    refinery.solve()
    assert refinery.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": refinery.objective_value,
        "consumption": x.toDict(),
        "production": y.toDict(),
        "capacity_price": cap_limit.toDict("marginal"),
        "feed_price": feed_limit.toDict("marginal"),
    }


if __name__ == "__main__":
    print(solve())
