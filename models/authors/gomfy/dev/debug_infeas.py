"""Debugging an infeasible portfolio trade (authors/gomfy/dev/debug_infeas.ipynb).

Upstream uses AMPL's presolve to find that the lower bounds of finalbounds violate numbuys. Here the model is solved
once more with penalised slacks: the total violation is the distance reported by AMPL (5 - 4 = 1).
"""

import gamspy as gp

COMP1 = {"MSFT": (3, 4), "AAPL": (2, 3), "NVDA": (0, 2), "AMZN": (0, 2), "TSLA": (0, 2)}  # bounds on the final amount
COMP2 = ["META"]
BOUNDED = ["MSFT", "AAPL"]
MAX_BUYS = 4


def solve():
    m = gp.Container()
    c1 = gp.Set(m, "c1", records=list(COMP1))
    c2 = gp.Set(m, "c2", records=COMP2)
    bounded = gp.Set(m, "bounded", domain=c1, records=BOUNDED)
    low = gp.Parameter(m, "low", domain=c1, records=[(k, v[0]) for k, v in COMP1.items()])
    high = gp.Parameter(m, "high", domain=c1, records=[(k, v[1]) for k, v in COMP1.items()])

    final = gp.Variable(m, "final", type="positive", domain=c1)
    buy = gp.Variable(m, "buy", type="positive", domain=c2)
    slack_low = gp.Variable(m, "slack_low", type="positive", domain=c1)
    slack_buys = gp.Variable(m, "slack_buys", type="positive")

    final_low = gp.Equation(m, "final_low", domain=c1)
    final_low[bounded[c1]] = final[c1] + slack_low[c1] >= low[c1]
    final_high = gp.Equation(m, "final_high", domain=c1)
    final_high[bounded[c1]] = final[c1] <= high[c1]
    numbuys = gp.Equation(m, "numbuys")
    numbuys[...] = gp.Sum(c1, final[c1]) + gp.Sum(c2, buy[c2]) <= MAX_BUYS + slack_buys

    model = gp.Model(
        m,
        "infeas",
        equations=m.getEquations(),
        problem="LP",
        sense="min",
        objective=gp.Sum(bounded, slack_low[bounded]) + slack_buys,
    )
    # The upstream model has no slacks.
    slack_low.fx[c1] = 0
    slack_buys.fx[...] = 0
    model.solve()
    infeasible = model.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.InfeasibleNoSolution)

    slack_low.up[c1] = float("inf")
    slack_buys.up[...] = float("inf")
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"infeasible": infeasible, "violation": model.objective_value}


if __name__ == "__main__":
    print(solve())
