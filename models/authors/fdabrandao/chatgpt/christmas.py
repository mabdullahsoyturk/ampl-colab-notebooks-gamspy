"""Christmas gifts within a budget (authors/fdabrandao/chatgpt/christmas.ipynb)."""

import gamspy as gp
import pandas as pd

COST = {"Book": 10, "Toy": 20, "Chocolate": 5, "Wine": 15, "Flowers": 7}
HAPPINESS = pd.DataFrame(
    {
        "Book": [3, 2, 5, 1, 4],
        "Toy": [5, 2, 4, 3, 1],
        "Chocolate": [1, 3, 4, 5, 2],
        "Wine": [2, 5, 3, 4, 1],
        "Flowers": [4, 3, 1, 2, 5],
    },
    index=["Alice", "Bob", "Carol", "Dave", "Eve"],
)


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=HAPPINESS.index, description="people")
    g = gp.Set(m, "g", records=list(COST), description="gifts")
    cost = gp.Parameter(m, "cost", domain=g, records=list(COST.items()))
    happiness = gp.Parameter(m, "happiness", domain=[p, g], records=HAPPINESS, uels_on_axes=True)
    budget = gp.Parameter(m, "budget")

    x = gp.Variable(m, "x", type="binary", domain=[p, g], description="1 if person p receives gift g")

    within_budget = gp.Equation(m, "within_budget")
    within_budget[...] = gp.Sum([p, g], cost[g] * x[p, g]) <= budget
    one_gift = gp.Equation(m, "one_gift", domain=p)
    one_gift[p] = gp.Sum(g, x[p, g]) == 1

    model = gp.Model(
        m,
        "christmas",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum([p, g], happiness[p, g] * x[p, g]),
    )
    result = {}
    for amount in (50, 100, 30):
        budget.setRecords(amount)
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        result[f"budget_{amount}"] = model.objective_value
        if amount == 100:
            result["gifts_100"] = {person: gift for (person, gift), v in x.toDict().items() if v > 0.5}
    return result


if __name__ == "__main__":
    print(solve())
