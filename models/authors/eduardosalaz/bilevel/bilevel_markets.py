"""Strategic bidding in an electricity market (authors/eduardosalaz/bilevel/bilevel_markets.ipynb).

One generator chooses its bid, the market operator then dispatches at least cost; the dispatch problem is replaced by
its KKT conditions. Complementarity is written with binaries: all variables of the notebook are bounded, so the bounds
serve as big-M constants. The revenue price * output keeps the model a nonconvex MIQCP, solved globally.
"""

import gamspy as gp

GENERATORS = {"Coal": (10, 0.1, 50), "Gas": (15, 0.2, 40), "Peaker": (25, 0.3, 30)}  # cost, quadratic cost, capacity
STRATEGIC = ["Coal"]
PRICE_CAP = 30


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(GENERATORS), description="generators")
    s = gp.Set(m, "s", domain=i, records=STRATEGIC, description="generators that bid strategically")
    c = gp.Parameter(m, "c", domain=i, records=[(g, v[0]) for g, v in GENERATORS.items()])
    q = gp.Parameter(m, "q", domain=i, records=[(g, v[1]) for g, v in GENERATORS.items()])
    pmax = gp.Parameter(m, "pmax", domain=i, records=[(g, v[2]) for g, v in GENERATORS.items()])
    demand = gp.Parameter(m, "demand")

    p = gp.Variable(m, "p", type="positive", domain=i, description="dispatch (MW)")
    p.up[i] = pmax[i]
    price = gp.Variable(m, "price", type="positive", description="multiplier of the power balance")
    price.up[...] = PRICE_CAP
    bid = gp.Variable(m, "bid", domain=i)
    bid.lo[s[i]], bid.up[s[i]] = c[i], PRICE_CAP
    bid.fx[i].where[~s[i]] = c[i]
    mu_lower = gp.Variable(m, "mu_lower", type="positive", domain=i)
    mu_upper = gp.Variable(m, "mu_upper", type="positive", domain=i)
    at_zero = gp.Variable(m, "at_zero", type="binary", domain=i)
    at_capacity = gp.Variable(m, "at_capacity", type="binary", domain=i)

    balance = gp.Equation(m, "balance")
    balance[...] = gp.Sum(i, p[i]) == demand
    stationarity = gp.Equation(m, "stationarity", domain=i)
    stationarity[i] = bid[i] - price - mu_lower[i] + mu_upper[i] == 0
    lower1 = gp.Equation(m, "lower1", domain=i)
    lower1[i] = mu_lower[i] <= PRICE_CAP * at_zero[i]
    lower2 = gp.Equation(m, "lower2", domain=i)
    lower2[i] = p[i] <= pmax[i] * (1 - at_zero[i])
    upper1 = gp.Equation(m, "upper1", domain=i)
    upper1[i] = mu_upper[i] <= PRICE_CAP * at_capacity[i]
    upper2 = gp.Equation(m, "upper2", domain=i)
    upper2[i] = pmax[i] - p[i] <= pmax[i] * (1 - at_capacity[i])

    market = gp.Model(
        m,
        "market",
        equations=m.getEquations(),
        problem="MIQCP",
        sense="max",
        objective=gp.Sum(s[i], price * p[i] - c[i] * p[i] - q[i] * gp.math.sqr(p[i])),
    )
    profit, prices = {}, {}
    for value in range(60, 121, 10):
        demand.setRecords(value)
        market.solve(solver="SCIP", options=gp.Options(relative_optimality_gap=0))
        assert market.status == gp.ModelStatus.OptimalGlobal
        profit[str(value)], prices[str(value)] = market.objective_value, price.toValue()
    return {"profit": profit, "price": prices}


if __name__ == "__main__":
    print(solve())
