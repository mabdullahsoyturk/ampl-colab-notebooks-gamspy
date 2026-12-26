"""Transportation model used for shipping steel and for assigning offices (ampl-lecture/transp_lecture.ipynb)."""

import gamspy as gp
import pandas as pd

SUPPLY = {"GARY": 1400, "CLEV": 2600, "PITT": 2900}
DEMAND = {"FRA": 900, "DET": 1200, "LAN": 600, "WIN": 400, "STL": 1700, "FRE": 1100, "LAF": 1000}
COST = pd.DataFrame(
    [[39, 14, 11, 14, 16, 82, 8], [27, 9, 12, 9, 26, 95, 17], [24, 14, 17, 13, 28, 99, 20]],
    index=list(SUPPLY),
    columns=list(DEMAND),
)
PREFERENCE = pd.DataFrame(
    {
        "Coullard": [6, 9, 8, 7, 11, 10, 4, 5, 3, 2, 1],
        "Daskin": [11, 8, 7, 6, 9, 10, 1, 5, 4, 2, 3],
        "Hazen": [9, 10, 11, 1, 5, 6, 2, 7, 8, 3, 4],
        "Hopp": [11, 9, 8, 10, 6, 5, 1, 7, 4, 2, 3],
        "Iravani": [3, 2, 8, 9, 10, 11, 1, 5, 4, 6, 7],
        "Linetsky": [11, 9, 10, 5, 3, 4, 6, 7, 8, 1, 2],
        "Mehrotra": [6, 11, 10, 9, 8, 7, 1, 2, 5, 4, 3],
        "Nelson": [11, 5, 4, 6, 7, 8, 1, 9, 10, 2, 3],
        "Smilowitz": [11, 9, 10, 8, 6, 5, 7, 3, 4, 1, 2],
        "Tamhane": [5, 6, 9, 8, 4, 3, 7, 10, 11, 2, 1],
        "White": [11, 9, 8, 4, 6, 5, 3, 10, 7, 2, 1],
    },
    index=["C118", "C138", "C140", "C246", "C250", "C251", "D237", "D239", "D241", "M233", "M239"],
).T


def solve_transportation(supplies, demands, costs):
    m = gp.Container()
    i = gp.Set(m, "i", records=list(supplies), description="origins")
    j = gp.Set(m, "j", records=list(demands), description="destinations")
    supply = gp.Parameter(m, "supply", domain=i, records=list(supplies.items()))
    demand = gp.Parameter(m, "demand", domain=j, records=list(demands.items()))
    cost = gp.Parameter(m, "cost", domain=[i, j], records=costs, uels_on_axes=True)

    trans = gp.Variable(m, "trans", type="positive", domain=[i, j], description="units shipped")

    supply_balance = gp.Equation(m, "supply_balance", domain=i)
    supply_balance[i] = gp.Sum(j, trans[i, j]) == supply[i]
    demand_balance = gp.Equation(m, "demand_balance", domain=j)
    demand_balance[j] = gp.Sum(i, trans[i, j]) == demand[j]

    model = gp.Model(
        m,
        "transp",
        equations=m.getEquations(),
        problem="LP",
        sense="min",
        objective=gp.Sum([i, j], cost[i, j] * trans[i, j]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value, trans.toDict()


def solve():
    cost, trans = solve_transportation(SUPPLY, DEMAND, COST)
    ranks, assigned = solve_transportation(dict.fromkeys(PREFERENCE.index, 1), dict.fromkeys(PREFERENCE, 1), PREFERENCE)
    return {
        "objective": cost,
        "trans": trans,
        "assignment_objective": ranks,
        "assignment": {person: office for (person, office), v in assigned.items() if v > 0.5},
    }


if __name__ == "__main__":
    print(solve())
