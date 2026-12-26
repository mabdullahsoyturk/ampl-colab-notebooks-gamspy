"""Small 0-1 knapsack (authors/fdabrandao/examples/magics.ipynb)."""

import gamspy as gp

VALUE = {5: 10, 4: 40, 6: 30, 3: 50}  # value of an item, by size
CAPACITY = 10


def solve():
    m = gp.Container()
    s = gp.Set(m, "s", records=list(VALUE), description="items, named by their size")
    value = gp.Parameter(m, "value", domain=s, records=list(VALUE.items()))
    qty = gp.Variable(m, "qty", type="binary", domain=s)
    cap = gp.Equation(m, "cap")
    cap[...] = gp.Sum(s, s.val * qty[s]) <= CAPACITY
    model = gp.Model(m, "knapsack", equations=[cap], problem="MIP", sense="max", objective=gp.Sum(s, value[s] * qty[s]))
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "chosen": sorted(int(k) for k, v in qty.toDict().items() if v > 0.5)}


if __name__ == "__main__":
    print(solve())
