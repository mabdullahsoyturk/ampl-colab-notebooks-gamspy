"""Discontinuous objective and the strict comparison tolerance (authors/glebbelov/miscellaneous/sol-check.ipynb).

minimize if 2x + 3y > 5 then 2x + 3y - 3b - 25 else 2x + 3y - 3b. The strict comparison is written as >= 5 + eps. The
expression cannot exceed 5, so the first branch is out of reach unless eps = 0, which gives a wrong optimum.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    eps = gp.Parameter(m, "tolerance", description="tolerance of the strict comparison")
    x = gp.Variable(m, "x", type="positive")
    y = gp.Variable(m, "y", type="positive")
    x.up[...], y.up[...] = 1, 1
    b = gp.Variable(m, "b", type="binary")
    above = gp.Variable(m, "above", type="binary", description="1 if 2x + 3y > 5")

    total = 2 * x + 3 * y
    implication = gp.Equation(m, "implication")
    implication[...] = total <= 5  # b = 1 implies this; the bounds of x and y imply it for b = 0 as well
    strict = gp.Equation(m, "strict")
    strict[...] = total >= (5 + eps) * above
    otherwise = gp.Equation(m, "otherwise", description="above = 0 implies 2x + 3y <= 5; redundant here")
    otherwise[...] = total <= 5 + eps * above

    model = gp.Model(
        m, "jump", equations=m.getEquations(), problem="MIP", sense="min", objective=total - 3 * b - 25 * above
    )
    result = {}
    for name, value in {"objective": 1e-4, "objective_without_tolerance": 0}.items():
        eps.setRecords(value)
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        result[name] = model.objective_value
    return result


if __name__ == "__main__":
    print(solve())
