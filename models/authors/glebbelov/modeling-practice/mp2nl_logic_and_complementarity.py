"""Small model with a counting constraint and complementarity
(authors/glebbelov/modeling-practice/mp2nl_logic_and_complementarity.ipynb).

Without the counting constraint the model is an MPEC, given to GAMS as such (NLPEC, local). With "at most two x are at
least 1" it is a MIQP: binaries select these x, the others are limited to 1 - 1e-4, the tolerance of the AMPL driver for
a strict inequality, and binaries also choose the active side of each complementarity.
"""

import gamspy as gp

EPS = 1e-4


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 5))
    x = gp.Variable(m, "x", type="positive", domain=i)
    y = gp.Variable(m, "y", type="positive", domain=i)
    x.up[i] = 10
    deviation = gp.Sum(i, gp.math.sqr(x[i] - i.val) + y[i])

    slack = gp.Equation(m, "slack", domain=i)
    slack[i] = y[i] - x[i] + 2 >= gp.Number(0)

    mpec = gp.Model(m, "mpec", problem="MPEC", sense="min", objective=deviation, matches={slack: y})
    x.l[i] = i.val
    mpec.solve(solver="NLPEC")
    assert mpec.status == gp.ModelStatus.OptimalLocal
    result = {"without_pick": mpec.objective_value}

    y.up[i] = 10
    large = gp.Variable(m, "large", type="binary", domain=i, description="1 if x may be at least 1")
    active = gp.Variable(m, "active", type="binary", domain=i, description="1 if y may be positive")
    at_most_two = gp.Equation(m, "at_most_two")
    at_most_two[...] = gp.Sum(i, large[i]) <= 2
    small = gp.Equation(m, "small", domain=i)
    small[i] = x[i] <= 1 - EPS + (9 + EPS) * large[i]
    y_zero = gp.Equation(m, "y_zero", domain=i)
    y_zero[i] = y[i] <= 10 * active[i]
    slack_zero = gp.Equation(m, "slack_zero", domain=i)
    slack_zero[i] = y[i] - x[i] + 2 <= 12 * (1 - active[i])
    miqp = gp.Model(
        m,
        "miqp",
        equations=[slack, at_most_two, small, y_zero, slack_zero],
        problem="MIQCP",
        sense="min",
        objective=deviation,
    )
    miqp.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=0))
    assert miqp.status == gp.ModelStatus.OptimalGlobal
    return {**result, "objective": miqp.objective_value, "x": x.toDict(), "y": y.toDict()}


if __name__ == "__main__":
    print(solve())
