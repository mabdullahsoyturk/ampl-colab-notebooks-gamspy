"""Capacity expansion of power generation in three stages (authors/gomfy/energy/capacity_expansion.ipynb)."""

import gamspy as gp
import pandas as pd

STAGES = ["2030", "2040", "2050"]
RESOURCES = ["hydro", "nuclear", "coal"]
VAR_COST = pd.DataFrame([[0.01, 0.01, 0.8], [0.011, 0.013, 1.9], [0.012, 0.014, 2.7]], STAGES, RESOURCES)
FIX_COST = pd.DataFrame([[25, 10, 1], [28, 11, 2.3], [25, 11.5, 3.8]], STAGES, RESOURCES)
CAP_UB = pd.DataFrame([[300, 12, 20], [290, 15, 21], [280, 18, 20]], STAGES, RESOURCES)
DEMAND = {"2030": 500, "2040": 1000, "2050": 1105}


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=STAGES)
    tt = gp.Alias(m, "tt", t)
    i = gp.Set(m, "i", records=RESOURCES)
    var_cost = gp.Parameter(m, "var_cost", domain=[t, i], records=VAR_COST, uels_on_axes=True)
    fix_cost = gp.Parameter(m, "fix_cost", domain=[t, i], records=FIX_COST, uels_on_axes=True)
    cap_ub = gp.Parameter(m, "cap_ub", domain=[t, i], records=CAP_UB, uels_on_axes=True)
    demand = gp.Parameter(m, "demand", domain=t, records=list(DEMAND.items()))

    # As upstream, cap_dec has no sign restriction of its own: cap_bound and cap_exp >= 0 imply cap_dec >= 0.
    cap_exp = gp.Variable(m, "cap_exp", type="positive", domain=[t, i], description="capacity added")
    cap_dec = gp.Variable(m, "cap_dec", type="integer", domain=[t, i], description="units added")

    cap_bound = gp.Equation(m, "cap_bound", domain=[t, i])
    cap_bound[t, i] = cap_exp[t, i] <= cap_ub[t, i] * cap_dec[t, i]
    satisfy_demand = gp.Equation(m, "satisfy_demand", domain=t)
    satisfy_demand[t] = gp.Sum([tt, i], cap_exp[tt, i].where[tt.ord <= t.ord]) >= demand[t]
    one_hydro = gp.Equation(m, "one_hydro")
    one_hydro[...] = gp.Sum(t, cap_dec[t, "hydro"]) <= 1

    model = gp.Model(
        m,
        "cap_ef",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum([t, i], var_cost[t, i] * cap_exp[t, i] + fix_cost[t, i] * cap_dec[t, i]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "units": cap_dec.toDict()}


if __name__ == "__main__":
    print(solve())
