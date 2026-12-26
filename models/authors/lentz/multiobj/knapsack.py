"""Knapsack with two lexicographic objectives (authors/lentz/multiobj/knapsack.ipynb).

Upstream sets objective priorities by suffix and lets the AMPL driver emulate
the lexicographic order. Here the second solve fixes the value of the first
one. The time limit and gap that upstream attaches to the first objective are
not needed on five items.
"""

import gamspy as gp

ITEMS = {"item1": (2, 3), "item2": (3, 4), "item3": (4, 8), "item4": (5, 8), "item5": (9, 10)}  # weight, value
CAPACITY = 10


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(ITEMS), description="items")
    weight = gp.Parameter(m, "weight", domain=i, records=[(k, v[0]) for k, v in ITEMS.items()])
    value = gp.Parameter(m, "value", domain=i, records=[(k, v[1]) for k, v in ITEMS.items()])
    best_value = gp.Parameter(m, "best_value")
    x = gp.Variable(m, "x", type="binary", domain=i)

    capacity = gp.Equation(m, "capacity")
    capacity[...] = gp.Sum(i, weight[i] * x[i]) <= CAPACITY
    total_value = gp.Sum(i, value[i] * x[i])
    keep_value = gp.Equation(m, "keep_value")
    keep_value[...] = total_value >= best_value

    first = gp.Model(m, "first", equations=[capacity], problem="MIP", sense="max", objective=total_value)
    second = gp.Model(
        m, "second", equations=[capacity, keep_value], problem="MIP", sense="min", objective=gp.Sum(i, x[i])
    )
    for model in (first, second):
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        if model is first:
            best_value[...] = first.objective_value
    return {
        "total_value": first.objective_value,
        "n_items": second.objective_value,
        "selected": [k for k, v in x.toDict().items() if v > 0.5],
    }


if __name__ == "__main__":
    print(solve())
