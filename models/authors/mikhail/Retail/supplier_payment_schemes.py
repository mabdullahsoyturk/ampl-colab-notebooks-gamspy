"""Purchases of a retail chain with three payment schemes (authors/mikhail/Retail/supplier_payment_schemes.ipynb).

solve() uses the 50 products and 27 weeks of the notebook, and a smaller
instance that can be compared with AMPL. As in the notebook, a purchase is paid
only in a week in which there is demand for the product.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "mikhail" / "retail.json"
SCHEMES = {"A": (1, 0), "B": (0.5, 4), "C": (0, 4)}  # share paid at once, weeks until the rest is paid
STORAGE_COST, MARKUP, WEEKLY_RATE, BIG_M = 0.1, 0.25, 0.05 / 52, 10e4


def retail(products, weeks, start_money, warehouse, gap):
    data = json.loads(DATA.read_text())
    prices = dict(list(data["prices"].items())[:products])

    m = gp.Container()
    t = gp.Set(m, "t", records=[f"w{n}" for n in range(1, weeks + 1)], description="weeks")
    tt = gp.Alias(m, "tt", t)
    p = gp.Set(m, "p", records=list(prices), description="products")
    s = gp.Set(m, "s", records=list(SCHEMES), description="payment schemes")
    cost = gp.Parameter(
        m, "cost", domain=[p, s], records=[(k, x, v) for k, row in prices.items() for x, v in zip("ABC", row)]
    )
    rows = [(k, f"w{w}", v) for k, w, v in data["demand"] if k in prices and w <= weeks]
    demand = gp.Parameter(m, "demand", domain=[p, t], records=rows)
    asked = gp.Set(m, "asked", domain=[p, t], records=[row[:2] for row in rows])
    now = gp.Parameter(m, "now", domain=s, records=[(k, v[0]) for k, v in SCHEMES.items()])
    delay = gp.Parameter(m, "delay", domain=s, records=[(k, v[1]) for k, v in SCHEMES.items()])

    buy = gp.Variable(m, "buy", type="positive", domain=[p, t, s])
    choose = gp.Variable(m, "choose", type="binary", domain=[p, t, s])
    sell = gp.Variable(m, "sell", type="positive", domain=[p, t, s])
    sell.fx[p, t, s].where[~asked[p, t]] = 0
    stock = gp.Variable(m, "stock", domain=[p, t, s])
    cash = gp.Variable(m, "cash", type="positive", domain=t)

    stock_balance = gp.Equation(m, "stock_balance", domain=[p, t, s])
    stock_balance[p, t, s] = stock[p, t, s] == stock[p, t.lag(1), s] + buy[p, t, s] - sell[p, t, s]
    cash_balance = gp.Equation(m, "cash_balance", domain=t)
    cash_balance[t] = cash[t] == start_money * gp.Number(1).where[gp.Ord(t) == 1] + cash[t.lag(1)] + gp.Sum(
        [asked[p, t], s],
        cost[p, s]
        * (
            sell[p, t, s] * (1 + MARKUP)
            - buy[p, t, s] * now[s]
            - gp.Sum(tt.where[gp.Ord(tt) == gp.Ord(t) - delay[s]], buy[p, tt, s] * (1 - now[s]))
        ),
    ) - STORAGE_COST * gp.Sum([p, s], stock[p, t, s])
    one_scheme = gp.Equation(m, "one_scheme", domain=[p, t])
    one_scheme[p, t] = gp.Sum(s, choose[p, t, s]) == 1
    space = gp.Equation(m, "space", domain=t)
    space[t] = gp.Sum([p, s], stock[p, t, s]) <= warehouse
    enough = gp.Equation(m, "enough", domain=[p, t])
    enough[asked[p, t]] = gp.Sum(s, sell[p, t, s]) <= demand[p, t]
    affordable = gp.Equation(m, "affordable", domain=t)
    affordable[t] = gp.Sum([p, s], buy[p, t, s] * cost[p, s]) <= cash[t]
    in_stock = gp.Equation(m, "in_stock", domain=[p, t, s])
    in_stock[asked[p, t], s] = sell[p, t, s] <= stock[p, t.lag(1), s]
    chosen = gp.Equation(m, "chosen", domain=[p, t, s])
    chosen[p, t, s] = buy[p, t, s] <= BIG_M * choose[p, t, s]

    profit = gp.Sum([asked[p, t], s], sell[p, t, s] * cost[p, s] * MARKUP / (1 + WEEKLY_RATE) ** gp.Ord(t)) - gp.Sum(
        [p, t, s], stock[p, t, s] * STORAGE_COST / (1 + WEEKLY_RATE) ** gp.Ord(t)
    )
    chain = gp.Model(m, "chain", equations=m.getEquations(), problem="MIP", sense="max", objective=profit)
    chain.solve(options=gp.Options(relative_optimality_gap=gap, time_limit=100), solver_options={"threads": 4})
    assert chain.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), chain.status
    return {"objective": chain.objective_value}


def solve():
    return {
        "small": retail(products=6, weeks=12, start_money=400, warehouse=40, gap=1e-7),
        "full": retail(products=50, weeks=27, start_money=15000, warehouse=2000, gap=1e-4),
    }


if __name__ == "__main__":
    print(solve())
