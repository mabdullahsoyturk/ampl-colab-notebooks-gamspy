"""Regularised logistic regression, direct and conic (authors/glebbelov/conic/logistic_regression.ipynb).

Data: the 67 training points of the Banknote Authentication data (V. Lohweg, UCI Machine Learning Repository, CC BY 4.0)
that the notebook draws with a fixed seed, features scaled by their largest absolute value. The first data set of the
notebook (microchips) is left out because its licence is unclear. Both formulations are convex.
"""

from pathlib import Path

import gamspy as gp
import gamspy.math as gpm
import pandas as pd

DATA = Path(__file__).resolve().parents[4] / "data" / "banknotes_train.csv"
DEGREE = 6


def lifted_features(points):
    """The 28 features x^i + y^(i-j) of the notebook (a sum, although its text speaks of monomials)."""
    x, y = points["variance"], points["skewness"]
    return pd.DataFrame({f"V{i}{i - j}": x**i + y ** (i - j) for i in range(DEGREE + 1) for j in range(i + 1)})


def solve():
    points = pd.read_csv(DATA, dtype={"point": str}).set_index("point")
    features = lifted_features(points)

    m = gp.Container()
    i = gp.Set(m, "i", records=features.index, description="points")
    d = gp.Set(m, "d", records=features.columns, description="features")
    genuine = gp.Set(
        m, "genuine", domain=i, records=points.index[points["label"] == 1], description="points of class 1"
    )
    x = gp.Parameter(m, "x", domain=[i, d], records=features, uels_on_axes=True)
    lambd = gp.Parameter(m, "lambd", description="regularisation")

    theta = gp.Variable(m, "theta", domain=d)
    r = gp.Variable(m, "r", type="positive", description="norm of theta")
    t = gp.Variable(m, "t", domain=i, description="loss of a point")
    u = gp.Variable(m, "u", type="positive", domain=i)
    v = gp.Variable(m, "v", type="positive", domain=i)

    margin = gp.Sum(d, theta[d] * x[i, d]) * (1 - 2 * gp.Number(1).where[genuine[i]])
    norm = gp.Equation(m, "norm")
    norm[...] = gpm.sqr(r) >= gp.Sum(d, gpm.sqr(theta[d]))
    softplus1 = gp.Equation(m, "softplus1", domain=i)
    softplus1[i] = u[i] + v[i] <= 1
    softplus2 = gp.Equation(m, "softplus2", domain=i)
    softplus2[i] = u[i] >= gpm.exp(margin - t[i])
    softplus3 = gp.Equation(m, "softplus3", domain=i)
    softplus3[i] = v[i] >= gpm.exp(-t[i])

    # -log(h) = log(1 + exp(margin)) for a point of class 1 and -log(1 - h) for a point of class 0.
    logit = gp.Model(
        m,
        "logit",
        equations=[norm],
        problem="NLP",
        sense="min",
        objective=gp.Sum(i, gpm.log(1 + gpm.exp(margin))) + lambd * r,
    )
    conic = gp.Model(
        m,
        "logit_conic",
        equations=[norm, softplus1, softplus2, softplus3],
        problem="NLP",
        sense="min",
        objective=gp.Sum(i, t[i]) + lambd * r,
    )
    result = {}
    for name, model in {"logit": logit, "conic": conic}.items():
        result[name] = {}
        for value in (0.1, 1, 10):
            lambd.setRecords(value)
            theta.l[d] = 0.0001
            r.l[...] = 0.01
            t.l[i], u.l[i], v.l[i] = 0.7, 0.5, 0.5
            model.solve(solver="CONOPT")
            assert model.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal)
            result[name][str(value).replace(".", "_")] = model.objective_value
    return result


if __name__ == "__main__":
    print(solve())
