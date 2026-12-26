"""Production for a demand predicted by linear regression (authors/marcos-dv/miscellaneous/predict_demand_simple.ipynb).

Upstream fits the regression with scikit-learn; here it is a least squares
model as well.
"""

import gamspy as gp

HISTORY = [
    (10, 1000, 120),
    (12, 1500, 115),
    (14, 800, 90),
    (13, 1200, 110),
    (11, 1100, 118),
]  # price, marketing, demand
PRICE, MARKETING, UNIT_COST, CAPACITY = 13, 1300, 5, 150


def predict_demand():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(HISTORY) + 1), description="observations")
    f = gp.Set(m, "f", records=["intercept", "price", "marketing"], description="features")
    a = gp.Parameter(m, "a", domain=[i, f])
    a.setRecords(
        [(n, k, v) for n, row in enumerate(HISTORY, 1) for k, v in zip(f.toList(), (1, row[0], row[1] / 1000))]
    )
    demand = gp.Parameter(m, "demand", domain=i, records=[(n, row[2]) for n, row in enumerate(HISTORY, 1)])
    new = gp.Parameter(
        m, "new", domain=f, records=[("intercept", 1), ("price", PRICE), ("marketing", MARKETING / 1000)]
    )

    beta = gp.Variable(m, "beta", domain=f)
    error = gp.Variable(m, "error", domain=i)
    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = error[i] == gp.Sum(f, a[i, f] * beta[f]) - demand[i]
    fit = gp.Model(
        m, "fit", equations=[residual], problem="QCP", sense="min", objective=gp.Sum(i, gp.math.sqr(error[i]))
    )
    fit.solve(solver="CONOPT")
    assert fit.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal)
    prediction = gp.Parameter(m, "prediction")
    prediction[...] = gp.Sum(f, new[f] * beta.l[f])
    return float(prediction.toValue())


def solve():
    demand = predict_demand()
    m = gp.Container()
    quantity = gp.Variable(m, "quantity", type="positive")
    quantity.up = CAPACITY
    demand_limit = gp.Equation(m, "demand_limit")
    demand_limit[...] = quantity <= demand
    production = gp.Model(
        m,
        "production",
        equations=[demand_limit],
        problem="LP",
        sense="max",
        objective=(PRICE - UNIT_COST) * quantity,
    )
    production.solve()
    assert production.status == gp.ModelStatus.OptimalGlobal
    return {"objective": production.objective_value, "predicted_demand": demand}


if __name__ == "__main__":
    print(solve())
