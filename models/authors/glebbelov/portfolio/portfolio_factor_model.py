"""Portfolio with a factor risk model (authors/glebbelov/portfolio/portfolio_factor_model.ipynb).

The first instance of the notebook's benchmark (100 assets, 72 factors) with the full covariance matrix and with the
factor exposures as variables; both models have the same optimum. The larger instances, which compare solution times,
are left out. The random data is stored in data/portfolio_factor_model.json.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).resolve().parents[4] / "data" / "portfolio_factor_model.json"


def solve():
    data = {k: np.array(v) if isinstance(v, list) else v for k, v in json.loads(DATA.read_text()).items()}
    loadings = data["loadings"] * np.sqrt(data["factor_variance"])  # the factors are uncorrelated
    n, k = loadings.shape
    covariance = loadings @ loadings.T + np.diag(data["specific_risk"])

    m = gp.Container()
    i = gp.Set(m, "i", records=[f"a{a}" for a in range(1, n + 1)], description="assets")
    j = gp.Alias(m, "j", i)
    f = gp.Set(m, "f", records=[f"f{a}" for a in range(1, k + 1)], description="factors")
    mu = gp.Parameter(m, "mu", domain=i, records=data["mu"])
    specific = gp.Parameter(m, "specific", domain=i, records=data["specific_risk"])
    loading = gp.Parameter(m, "loading", domain=[i, f], records=loadings)
    cov = gp.Parameter(m, "cov", domain=[i, j], records=covariance)
    half_gamma = data["gamma"] / 2

    w = gp.Variable(m, "w", type="positive", domain=i, description="weights")
    w.up[i] = 1
    exposure = gp.Variable(m, "exposure", domain=f)
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, w[i]) == 1
    exposure_def = gp.Equation(m, "exposure_def", domain=f)
    exposure_def[f] = exposure[f] == gp.Sum(i, w[i] * loading[i, f])

    portfolio_return = gp.Sum(i, mu[i] * w[i])
    full_risk = gp.Sum([i, j], cov[i, j] * w[i] * w[j])
    factor_risk = gp.Sum(f, gp.math.sqr(exposure[f])) + gp.Sum(i, specific[i] * gp.math.sqr(w[i]))
    result = {}
    for name, equations, risk in (
        ("covariance_model", [budget], full_risk),
        ("factor_model", [budget, exposure_def], factor_risk),
    ):
        model = gp.Model(
            m,
            name,
            equations=equations,
            problem="QCP",
            sense="max",
            objective=portfolio_return - half_gamma * risk,
        )
        model.solve(solver="CPLEX")
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)
        result[name] = model.objective_value
    return result


if __name__ == "__main__":
    print(solve())
