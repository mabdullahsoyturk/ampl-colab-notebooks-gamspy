"""Production model with bounded variables, AMPL book chapter 1 (ampl-book/steel.ipynb)."""

import gamspy as gp

PRODUCTS = {"bands": (200, 25, 6000), "coils": (140, 30, 4000)}  # tons per hour, profit per ton, market
AVAILABLE = 40


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=list(PRODUCTS), description="products")
    rate = gp.Parameter(m, "rate", domain=p, records=[(k, v[0]) for k, v in PRODUCTS.items()])
    profit = gp.Parameter(m, "profit", domain=p, records=[(k, v[1]) for k, v in PRODUCTS.items()])
    market = gp.Parameter(m, "market", domain=p, records=[(k, v[2]) for k, v in PRODUCTS.items()])

    make = gp.Variable(m, "make", type="positive", domain=p, description="tons produced")
    make.up[p] = market[p]

    time = gp.Equation(m, "time")
    time[...] = gp.Sum(p, (1 / rate[p]) * make[p]) <= AVAILABLE

    model = gp.Model(m, "steel", equations=[time], problem="LP", sense="max", objective=gp.Sum(p, profit[p] * make[p]))
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "make": make.toDict()}


if __name__ == "__main__":
    print(solve())
