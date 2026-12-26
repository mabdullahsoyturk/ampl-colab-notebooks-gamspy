"""Portfolio of commodities and an index (authors/mukeshwaran/Notebook_1_Portfolio_Optimization_Commodities.ipynb).

Return and covariance matrix come from the synthetic prices that the notebook
offers as a replacement for the live download from Yahoo Finance.
The model called risk parity in the notebook minimizes the variance divided by
a constant, so its solution is the minimum variance portfolio.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data" / "mukeshwaran" / "notebook_1.json"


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
    w.up[a], w.l[a] = 1, 1 / len(data["tickers"])
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(a, w[a]) == 1
    variance = gp.Sum([a, b], w[a] * s[a, b] * w[b])
    expected = gp.Sum(a, mu[a] * w[a])
    risk = gp.Equation(m, "risk")
    risk[...] = variance <= 0.01
    # sqrt(mu' S mu), the "total volatility" of the notebook
    scale = gp.Parameter(m, "scale")
    scale[...] = gp.math.sqrt(gp.Sum([a, b], mu[a] * s[a, b] * mu[b]))

    result = {}
    for name, equations, problem, sense, objective, solver in (
        ("mean_variance", [budget, risk], "QCP", "max", expected, "CPLEX"),
        ("risk_parity", [budget], "QCP", "min", variance / scale, "CPLEX"),
        # the Sharpe ratio is not concave where the return is below the risk-free rate of 0.02
        ("max_sharpe", [budget], "NLP", "max", (expected - 0.02) / gp.math.sqrt(variance), "SCIP"),
    ):
        model = gp.Model(m, name, equations=equations, problem=problem, sense=sense, objective=objective)
        model.solve(solver=solver, options=gp.Options(relative_optimality_gap=1e-7))
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal), model.status
        result[name] = {"objective": model.objective_value, "weights": w.toDict()}
    return result


if __name__ == "__main__":
    print(solve())
