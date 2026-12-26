"""Steel production with plate, minimum production and two stages (ampl-lecture/steel_lecture.ipynb)."""

import gamspy as gp
import pandas as pd

COLUMNS = ["profit", "commit", "market"]
STEEL = pd.DataFrame([[25, 0, 6000], [30, 0, 4000]], index=["bands", "coils"], columns=COLUMNS)
STEEL2 = pd.DataFrame([[25, 0, 6000], [30, 0, 4000], [29, 0, 3500]], index=["bands", "coils", "plate"], columns=COLUMNS)
STEEL3 = STEEL2.assign(commit=[1000, 500, 750])
ROLL = pd.DataFrame({"roll": [200, 140, 160]}, index=["bands", "coils", "plate"])
TWO_STAGES = pd.DataFrame({"reheat": [200, 200, 200], "roll": [200, 140, 160]}, index=["bands", "coils", "plate"])


def solve_steel(products, rates, available):
    """products: profit, commit and market per product; rates: tons per hour in each stage; available: hours."""
    m = gp.Container()
    p = gp.Set(m, "p", records=products.index, description="products")
    s = gp.Set(m, "s", records=list(available), description="stages")
    rate = gp.Parameter(m, "rate", domain=[p, s], records=rates.loc[products.index], uels_on_axes=True)
    avail = gp.Parameter(m, "avail", domain=s, records=list(available.items()))
    profit = gp.Parameter(m, "profit", domain=p, records=products["profit"].reset_index())
    commit = gp.Parameter(m, "commit", domain=p, records=products["commit"].reset_index())
    market = gp.Parameter(m, "market", domain=p, records=products["market"].reset_index())

    make = gp.Variable(m, "make", type="positive", domain=p, description="tons produced")
    make.lo[p] = commit[p]
    make.up[p] = market[p]

    time = gp.Equation(m, "time", domain=s)
    time[s] = gp.Sum(p, (1 / rate[p, s]) * make[p]) <= avail[s]

    model = gp.Model(m, "steel", equations=[time], problem="LP", sense="max", objective=gp.Sum(p, profit[p] * make[p]))
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "make": make.toDict(),
        "time_dual": time.toDict("marginal"),
        "make_reduced_cost": make.toDict("marginal"),
    }


def solve():
    return {
        "steel": solve_steel(STEEL, ROLL, {"roll": 40}),
        "steel2": solve_steel(STEEL2, ROLL, {"roll": 40}),
        "steel3": solve_steel(STEEL3, ROLL, {"roll": 40}),
        "steel4": solve_steel(STEEL3, TWO_STAGES, {"reheat": 35, "roll": 40}),
    }


if __name__ == "__main__":
    print(solve())
