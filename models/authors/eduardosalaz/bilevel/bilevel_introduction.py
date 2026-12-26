"""Toy Stackelberg game as an MPEC (authors/eduardosalaz/bilevel/bilevel_introduction.ipynb).

The leader minimises x^2 + (y - 10)^2, the follower answers with the y >= 0 closest to x. The follower's problem is
replaced by its KKT conditions. The MPEC solver returns a local solution; it is the global optimum of the notebook.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    x = gp.Variable(m, "x", description="decision of the leader")
    y = gp.Variable(m, "y", type="positive", description="answer of the follower")
    multiplier = gp.Variable(m, "multiplier")

    stationarity = gp.Equation(m, "stationarity")
    stationarity[...] = 2 * (y - x) - multiplier == gp.Number(0)
    dual = gp.Equation(m, "dual", description="complementary to y >= 0")
    dual[...] = multiplier >= gp.Number(0)

    model = gp.Model(
        m,
        "stackelberg",
        equations=[stationarity],
        problem="MPEC",
        sense="min",
        objective=gp.math.sqr(x) + gp.math.sqr(y - 10),
        matches={dual: y},
    )
    x.l[...], y.l[...] = 1, 1
    model.solve(solver="NLPEC")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"objective": model.objective_value, "x": x.toValue(), "y": y.toValue(), "multiplier": multiplier.toValue()}


if __name__ == "__main__":
    print(solve())
