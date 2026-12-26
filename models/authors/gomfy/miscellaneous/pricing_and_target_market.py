"""Fixed fee and unit price for three client types (authors/gomfy/miscellaneous/pricing_and_target_market.ipynb).

The indicator constraints of the AMPL model (s = 1 implies y = F + p q, s = 0 implies y = 0) are written with big-M
terms. A client is only served at a price within its willingness to pay w, so F and p q never have to exceed the largest
w, which bounds both variables without cutting off an optimal solution.
"""

import gamspy as gp

CLIENTS = {"genx": (5, 40), "geny": (10, 45), "genz": (20, 25)}  # quantity, willingness to pay


def solve():
    top = max(w for _, w in CLIENTS.values())
    price_cap = top / min(q for q, _ in CLIENTS.values())
    m = gp.Container()
    i = gp.Set(m, "i", records=list(CLIENTS), description="client types")
    q = gp.Parameter(m, "q", domain=i, records=[(k, v[0]) for k, v in CLIENTS.items()])
    w = gp.Parameter(m, "w", domain=i, records=[(k, v[1]) for k, v in CLIENTS.items()])

    price = gp.Variable(m, "price", type="positive", description="price per unit")
    fee = gp.Variable(m, "fee", type="positive", description="fixed fee")
    sell = gp.Variable(m, "sell", type="binary", domain=i)
    y = gp.Variable(m, "y", type="positive", domain=i, description="revenue from the client")
    price.up[...] = price_cap
    fee.up[...] = top

    no_sale = gp.Equation(m, "no_sale", domain=i)
    no_sale[i] = y[i] <= w[i] * sell[i]
    sale_max = gp.Equation(m, "sale_max", domain=i)
    sale_max[i] = y[i] <= fee + price * q[i]
    sale_min = gp.Equation(m, "sale_min", domain=i)
    sale_min[i] = y[i] >= fee + price * q[i] - (top + price_cap * q[i]) * (1 - sell[i])

    model = gp.Model(m, "pricing", equations=m.getEquations(), problem="MIP", sense="max", objective=gp.Sum(i, y[i]))
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "price": float(price.toValue()),
        "fee": float(fee.toValue()),
        "target_market": sorted(k for k, v in sell.toDict().items() if v > 0.5),
    }


if __name__ == "__main__":
    print(solve())
