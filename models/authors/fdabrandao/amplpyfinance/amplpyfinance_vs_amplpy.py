"""Seven mean-variance portfolio models (authors/fdabrandao/amplpyfinance/amplpyfinance_vs_amplpy.ipynb).

Expected returns and covariances come from the synthetic prices that the notebook generates when no market data is
downloaded (COLAB_SYNTHETIC_DATA); they are stored in data/amplpyfinance.json.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "amplpyfinance.json"
TARGET_VOLATILITY, TARGET_RETURN = 0.15, 0.07
RISK_FREE_RATE, RISK_AVERSION = 0.02, 2
MAX_ASSETS = 3
SECTOR = {
    "MSFT": "Tech",
    "AMZN": "Consumer Discretionary",
    "KO": "Consumer Staples",
    "MA": "Financial Services",
    "COST": "Consumer Staples",
    "LUV": "Aerospace",
    "XOM": "Energy",
    "PFE": "Healthcare",
    "JPM": "Financial Services",
    "UNH": "Healthcare",
    "ACN": "Misc",
    "DIS": "Media",
    "GILD": "Healthcare",
    "F": "Auto",
    "TSLA": "Auto",
}
SECTOR_LOWER = {"Consumer Staples": 0.1, "Tech": 0.05}
SECTOR_UPPER = {"Tech": 0.2, "Aerospace": 0.1, "Energy": 0.1, "Auto": 0.15}


def solve():
    data = json.loads(DATA.read_text())
    tickers = data["tickers"]
    m = gp.Container()
    i = gp.Set(m, "i", records=tickers, description="assets")
    j = gp.Alias(m, "j", i)
    c = gp.Set(m, "c", records=sorted(set(SECTOR.values())), description="sectors")
    member = gp.Set(m, "member", domain=[i, c], records=list(SECTOR.items()))
    mu = gp.Parameter(m, "mu", domain=i, records=list(zip(tickers, data["mu"])))
    rows = [(a, b, v) for a, row in zip(tickers, data["S"]) for b, v in zip(tickers, row)]
    cov = gp.Parameter(m, "cov", domain=[i, j], records=rows)
    lower = gp.Parameter(m, "lower", domain=c, records=list(SECTOR_LOWER.items()))
    upper = gp.Parameter(m, "upper", domain=c, records=list(SECTOR_UPPER.items()))

    w = gp.Variable(m, "w", domain=i, description="weights")
    y = gp.Variable(m, "y", type="binary", domain=i, description="asset is used")
    k = gp.Variable(m, "k", type="positive", description="scale of the weights in the Sharpe model")
    total = gp.Parameter(m, "total", records=1, description="sum of the weights, 0 if market neutral")
    portfolio_return = gp.Sum(i, mu[i] * w[i])
    variance = gp.Sum([i, j], w[i] * cov[i, j] * w[j])

    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, w[i]) == total
    risk = gp.Equation(m, "risk")
    risk[...] = variance <= TARGET_VOLATILITY**2
    earn = gp.Equation(m, "earn")
    earn[...] = portfolio_return >= TARGET_RETURN
    excess = gp.Equation(m, "excess")
    excess[...] = gp.Sum(i, (mu[i] - RISK_FREE_RATE) * w[i]) == 1
    scale = gp.Equation(m, "scale")
    scale[...] = gp.Sum(i, w[i]) == k
    sector_lower = gp.Equation(m, "sector_lower", domain=c)
    sector_lower[c].where[lower[c]] = gp.Sum(member[i, c], w[i]) >= lower[c]
    sector_upper = gp.Equation(m, "sector_upper", domain=c)
    sector_upper[c].where[upper[c]] = gp.Sum(member[i, c], w[i]) <= upper[c]
    link = gp.Equation(m, "link", domain=i)
    link[i] = w[i] <= y[i]
    cardinality = gp.Equation(m, "cardinality")
    cardinality[...] = gp.Sum(i, y[i]) <= MAX_ASSETS

    def optimize(name, equations, objective, sense, problem="QCP", bounds=(0, 1)):
        w.lo[i], w.up[i] = bounds
        model = gp.Model(m, name, equations=equations, problem=problem, sense=sense, objective=objective)
        model.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=1e-9, threads=2))
        assert model.solve_status == gp.SolveStatus.NormalCompletion
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal, gp.ModelStatus.Integer)
        return model.objective_value

    utility = portfolio_return - 0.5 * RISK_AVERSION * variance
    sectors = [budget, risk, sector_lower, sector_upper]
    result = {
        "min_volatility": optimize("min_volatility", [budget], variance, "min"),
        "efficient_risk": optimize("efficient_risk", [budget, risk], portfolio_return, "max"),
        "max_sharpe": optimize("max_sharpe", [excess, scale], variance, "min", bounds=(0, float("inf"))),
        "quadratic_utility": optimize("quadratic_utility", [budget], utility, "max"),
        "sector_constraints": optimize("sector_constraints", sectors, portfolio_return, "max"),
        "cardinality": optimize("few_assets", [budget, risk, link, cardinality], portfolio_return, "max", "MIQCP"),
    }
    total.setRecords(0)
    result["market_neutral"] = optimize("market_neutral", [budget, earn], variance, "min", bounds=(-1, 1))
    return result


if __name__ == "__main__":
    print(solve())
