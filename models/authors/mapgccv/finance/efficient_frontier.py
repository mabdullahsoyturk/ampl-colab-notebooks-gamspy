"""Efficient frontier of a mean-variance portfolio (authors/mapgccv/finance/efficient_frontier.ipynb).

The notebook reads the covariances and returns from an online spreadsheet. The
data here are synthetic (twelve assets, a factor model of similar magnitude).
The variances are scaled by 1e4 and the returns by 1e3, for the tolerances of the solver.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "mapgccv" / "frontier.json"
POINTS, SCALE, UNIT = 20, 1e4, 1e3


def solve():
    data = json.loads(DATA.read_text())
    names = [f"asset{n}" for n in range(1, len(data["mu"]) + 1)]
    m = gp.Container()
    i = gp.Set(m, "i", records=names, description="assets")
    j = gp.Alias(m, "j", i)
    mu = gp.Parameter(m, "mu", domain=i, records=list(zip(names, data["mu"])), description="expected return")
    cov = gp.Parameter(
        m, "cov", domain=[i, j], records=[(a, b, v) for a, row in zip(names, data["cov"]) for b, v in zip(names, row)]
    )
    target = gp.Parameter(m, "target", records=-1)

    w = gp.Variable(m, "w", type="positive", domain=i, description="weights")
    total = gp.Equation(m, "total")
    total[...] = gp.Sum(i, w[i]) == 1
    enough = gp.Equation(m, "enough")
    enough[...] = UNIT * gp.Sum(i, mu[i] * w[i]) >= UNIT * target
    risk = SCALE * gp.Sum([i, j], cov[i, j] * w[i] * w[j])
    low = gp.Model(m, "low", equations=[total, enough], problem="QCP", sense="min", objective=risk)
    best = gp.Model(m, "best", equations=[total], problem="LP", sense="max", objective=gp.Sum(i, mu[i] * w[i]))
    expected = gp.Parameter(m, "expected")

    def least_risk():
        low.solve(solver="CPLEX", solver_options={"qpmethod": 4, "barepcomp": 1e-12})
        assert low.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal), low.status
        expected[...] = gp.Sum(i, mu[i] * w.l[i])
        return expected.toValue(), low.objective_value / SCALE

    frontier = [least_risk()]
    best.solve()
    assert best.status == gp.ModelStatus.OptimalGlobal
    step = (best.objective_value - frontier[0][0]) / POINTS
    for n in range(1, POINTS + 1):
        target[...] = min(frontier[0][0] + n * step, best.objective_value)
        frontier.append(least_risk())
    return {"returns": [float(r) for r, _ in frontier], "variances": [float(v) for _, v in frontier]}


if __name__ == "__main__":
    print(solve())
