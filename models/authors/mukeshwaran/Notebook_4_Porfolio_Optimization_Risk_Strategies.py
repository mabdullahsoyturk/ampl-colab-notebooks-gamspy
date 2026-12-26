"""Semivariance, CVaR and CDaR portfolios (authors/mukeshwaran/Notebook_4_Porfolio_Optimization_Risk_Strategies.ipynb).

The daily returns come from the synthetic prices that the notebook offers as a
replacement for the live download from Yahoo Finance. The first model of the
notebook minimizes the mean of the shortfall, not of its square, so it is an
LP; the port keeps that.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data" / "mukeshwaran" / "notebook_4.json"
TARGET, BETA = 0.15 / 252, 0.95


def solve():
    data = json.loads(DATA.read_text())
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(len(data["returns"]))], description="days")
    a = gp.Set(m, "a", records=data["tickers"], description="assets")
    tt = gp.Alias(m, "tt", t)
    r = gp.Parameter(m, "r", domain=[t, a], description="daily return")
    r.setRecords([(d, i, v) for d, row in zip(t.toList(), data["returns"]) for i, v in zip(data["tickers"], row)])
    mu = gp.Parameter(m, "mu", domain=a, description="annual return")
    mu[a] = 252 * gp.Sum(t, r[t, a]) / gp.Card(t)
    total = gp.Parameter(m, "total", domain=[t, a], description="cumulative return")
    total[t, a] = gp.Product(tt.where[gp.Ord(tt) <= gp.Ord(t)], 1 + r[tt, a]) - 1

    w = gp.Variable(m, "w", type="positive", domain=a, description="weights")
    w.up[a] = 1
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(a, w[a]) == 1
    target = gp.Equation(m, "target")
    target[...] = gp.Sum(a, mu[a] * w[a]) >= TARGET
    common = [budget, target]

    shortfall = gp.Variable(m, "shortfall", type="positive", domain=t)
    excess = gp.Variable(m, "excess", type="positive", domain=t)
    split = gp.Equation(m, "split", domain=t)
    split[t] = gp.Sum(a, r[t, a] * w[a]) - excess[t] + shortfall[t] == 0

    alpha = gp.Variable(m, "alpha", description="value at risk")
    tail = gp.Variable(m, "tail", type="positive", domain=t)
    loss_tail = gp.Equation(m, "loss_tail", domain=t)
    loss_tail[t] = tail[t] >= -gp.Sum(a, r[t, a] * w[a]) - alpha

    drawdown = gp.Variable(m, "drawdown", type="positive", domain=t)
    drawdown.fx["t0"] = 0
    later = gp.Ord(t) > 1
    drawdown_tail = gp.Equation(m, "drawdown_tail", domain=t)
    drawdown_tail[t].where[later] = tail[t] >= drawdown[t] - alpha
    peak = gp.Equation(m, "peak", domain=t)
    peak[t].where[later] = drawdown[t] >= drawdown[t.lag(1)] - gp.Sum(a, (total[t, a] - total[t.lag(1), a]) * w[a])

    result = {}
    for name, equations, objective in (
        ("semivariance", [split], gp.Sum(t, shortfall[t]) / gp.Card(t)),
        ("cvar", [loss_tail], alpha + gp.Sum(t, tail[t]) / (gp.Card(t) * (1 - BETA))),
        ("cdar", [drawdown_tail, peak], alpha + gp.Sum(t.where[later], tail[t]) / ((gp.Card(t) - 1) * (1 - BETA))),
    ):
        model = gp.Model(m, name, equations=[*common, *equations], problem="LP", sense="min", objective=objective)
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        result[name] = {"objective": model.objective_value, "weights": w.toDict()}
    return result


if __name__ == "__main__":
    print(solve())
