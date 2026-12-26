"""Mean-variance portfolios of ETFs (authors/mukeshwaran/Notebook_3_Porfolio_Optimization_Sector_ETF.ipynb).

Return and covariance matrix come from the synthetic prices that the notebook
offers as a replacement for the live download from Yahoo Finance.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data" / "mukeshwaran" / "notebook_3.json"


def solve():
    data = json.loads(DATA.read_text())
    m = gp.Container()
    a = gp.Set(m, "a", records=data["tickers"], description="assets")
    b = gp.Alias(m, "b", a)
    mu = gp.Parameter(m, "mu", domain=a, records=list(zip(data["tickers"], data["mean"])))
    s = gp.Parameter(m, "s", domain=[a, b])
    s.setRecords(
        [(i, j, v) for i, row in zip(data["tickers"], data["covariance"]) for j, v in zip(data["tickers"], row)]
    )
    w = gp.Variable(m, "w", type="positive", domain=a, description="weights")
    w.up[a] = 1
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(a, w[a]) == 1
    variance = gp.Sum([a, b], w[a] * s[a, b] * w[b])
    risk = gp.Equation(m, "risk")
    risk[...] = variance <= 0.01

    result = {}
    for name, equations, sense, objective in (
        ("minimum_variance", [budget], "min", 1e4 * variance),  # scaled, daily variances are about 1e-4
        ("mean_variance", [budget, risk], "max", gp.Sum(a, mu[a] * w[a])),
    ):
        model = gp.Model(m, name, equations=equations, problem="QCP", sense=sense, objective=objective)
        model.solve(solver="CPLEX")
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal), model.status
        result[name] = {"objective": model.objective_value, "weights": w.toDict()}
    result["minimum_variance"]["objective"] /= 1e4
    return result


if __name__ == "__main__":
    print(solve())
