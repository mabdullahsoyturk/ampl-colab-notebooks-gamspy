"""Bond dedication for six years of liabilities (authors/marcos-dv/finance/finance_opt_example_3_1.ipynb).

Example 3.1 of Cornuejols and Tutuncu, Optimization Methods in Finance. The
marginals of the liability constraints give the term structure of interest rates.
"""

import gamspy as gp

REQUIRED = [100, 200, 800, 100, 800, 1200]
BONDS = [  # price, coupon, final payment, maturity
    (109, 10, 110, 6),
    (94.8, 7, 107, 6),
    (99.5, 8, 108, 6),
    (93.1, 6, 106, 5),
    (97.2, 7, 107, 5),
    (92.9, 5, 105, 4),
    (110, 10, 110, 3),
    (104, 8, 108, 3),
    (102, 7, 107, 2),
    (95.2, 0, 100, 1),
]


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"y{n}" for n in range(1, 7)], description="years")
    j = gp.Set(m, "j", records=[f"b{n}" for n in range(1, 11)], description="bonds")
    price = gp.Parameter(m, "price", domain=j, records=[(f"b{n}", b[0]) for n, b in enumerate(BONDS, 1)])
    required = gp.Parameter(m, "required", domain=t, records=[(f"y{n}", v) for n, v in enumerate(REQUIRED, 1)])
    coupon = gp.Parameter(m, "coupon", domain=j, records=[(f"b{n}", b[1]) for n, b in enumerate(BONDS, 1)])
    final = gp.Parameter(m, "final", domain=j, records=[(f"b{n}", b[2]) for n, b in enumerate(BONDS, 1)])
    maturity = gp.Parameter(m, "maturity", domain=j, records=[(f"b{n}", b[3]) for n, b in enumerate(BONDS, 1)])
    flow = gp.Parameter(m, "flow", domain=[t, j], description="cash flow of a bond")
    flow[t, j] = coupon[j].where[gp.Ord(t) < maturity[j]] + final[j].where[gp.Ord(t) == maturity[j]]

    x = gp.Variable(m, "x", type="positive", domain=j, description="bonds bought")
    s = gp.Variable(m, "s", type="positive", domain=t, description="surplus cash")
    liability = gp.Equation(m, "liability", domain=t)
    liability[t] = gp.Sum(j, flow[t, j] * x[j]) + s[t.lag(1)] - s[t] == required[t]

    dedication = gp.Model(
        m, "dedication", equations=[liability], problem="LP", sense="min", objective=gp.Sum(j, price[j] * x[j])
    )
    dedication.solve()
    assert dedication.status == gp.ModelStatus.OptimalGlobal
    dual = list(liability.toDict("marginal").values())
    return {
        "objective": dedication.objective_value,
        "bonds": x.toDict(),
        "dual": dual,
        "rate": [value ** (-1 / n) - 1 for n, value in enumerate(dual, 1)],
    }


if __name__ == "__main__":
    print(solve())
