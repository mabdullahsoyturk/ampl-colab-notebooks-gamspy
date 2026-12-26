"""Roll cutting by column generation (authors/fdabrandao/examples/pattern_generation.ipynb).

The LP master supplies prices for the widths, an integer knapsack proposes the most valuable new pattern. The final
patterns are used once more in an integer master, which is a heuristic: enumeration of all patterns gives 18 rolls.
"""

from math import floor

import gamspy as gp
from _rolls import ORDERS, ROLL_WIDTH, solve_cutting


def best_pattern(prices):
    m = gp.Container()
    w = gp.Set(m, "w", records=list(ORDERS), description="finished widths")
    v = gp.Parameter(m, "v", domain=w, records=list(prices.items()))
    x = gp.Variable(m, "x", type="integer", domain=w)
    capacity = gp.Equation(m, "capacity")
    capacity[...] = gp.Sum(w, w.val * x[w]) <= ROLL_WIDTH
    model = gp.Model(m, "knapsack", equations=[capacity], problem="MIP", sense="max", objective=gp.Sum(w, v[w] * x[w]))
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value, tuple(round(value) for value in x.toDict().values())


def solve():
    patterns = [tuple(floor(ROLL_WIDTH / width) if width == own else 0 for width in ORDERS) for own in ORDERS]
    while True:
        lp_objective, _, prices = solve_cutting(patterns, overrun=6, relax=True)
        profit, pattern = best_pattern(prices)
        if profit <= 1.000001:
            break
        patterns.append(pattern)
    objective, cut, _ = solve_cutting(patterns, overrun=6)
    return {"lp_objective": lp_objective, "objective": objective, "patterns": patterns, "cut": cut}


if __name__ == "__main__":
    print(solve())
