"""Production model with explicit limit constraints, AMPL book chapter 1 (ampl-book/prod.ipynb)."""

import gamspy as gp

PRODUCTS = {"bands": (200, 25, 6000), "coils": (140, 30, 4000)}  # tons per hour, profit per ton, maximum tons
HOURS = 40


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=list(PRODUCTS), description="products")
    a = gp.Parameter(m, "a", domain=j, records=[(k, v[0]) for k, v in PRODUCTS.items()], description="tons per hour")
    c = gp.Parameter(m, "c", domain=j, records=[(k, v[1]) for k, v in PRODUCTS.items()], description="profit per ton")
    u = gp.Parameter(m, "u", domain=j, records=[(k, v[2]) for k, v in PRODUCTS.items()], description="maximum tons")

    x = gp.Variable(m, "x", domain=j, description="tons made")

    time = gp.Equation(m, "time")
    time[...] = gp.Sum(j, (1 / a[j]) * x[j]) <= HOURS
    limit_low = gp.Equation(m, "limit_low", domain=j)
    limit_low[j] = x[j] >= 0
    limit_up = gp.Equation(m, "limit_up", domain=j)
    limit_up[j] = x[j] <= u[j]

    model = gp.Model(
        m, "production", equations=m.getEquations(), problem="LP", sense="max", objective=gp.Sum(j, c[j] * x[j])
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "x": x.toDict()}


if __name__ == "__main__":
    print(solve())
