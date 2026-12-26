"""Infeasible unit commitment and its conflict (authors/glebbelov/solver-features/iis_unit_commitment.ipynb).

The notebook asks the solver for an irreducible infeasible subsystem and gets the demand and the reserve of period 10.
Here that subsystem is checked: together with the variable bounds the two rows are infeasible, each alone is feasible.
"""

import sys
from pathlib import Path

import gamspy as gp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _uc_fleet import Fleet  # noqa: E402


def feasible(fleet, name, equations):
    model = gp.Model(
        fleet.m,
        name,
        equations=equations,
        problem="MIP",
        sense="min",
        objective=gp.Sum([fleet.g, fleet.t], fleet.on[fleet.g, fleet.t]),
    )
    model.solve()
    if model.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.IntegerInfeasible):
        return False
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return True


def solve():
    base = Fleet(reserve_fraction=0.08)
    cost = base.optimize("all_units", base.cost)

    outage = Fleet(reserve_fraction=0.15, without=["NUKE1"])
    infeasible = outage.optimize("outage", outage.cost) is None
    m, g, period = outage.m, outage.g, "t10"
    demand = gp.Equation(m, "demand_10")
    demand[...] = gp.Sum(g, outage.p[g, period]) == m["demand"][period]
    reserve = gp.Equation(m, "reserve_10")
    reserve[...] = gp.Sum(g, outage.pmax[g] * outage.on[g, period] - outage.p[g, period]) >= m["reserve"][period]
    return {
        "objective": cost,
        "outage_infeasible": infeasible,
        "demand_and_reserve_feasible": feasible(outage, "both", [demand, reserve]),
        "demand_feasible": feasible(outage, "demand_only", [demand]),
        "reserve_feasible": feasible(outage, "reserve_only", [reserve]),
    }


if __name__ == "__main__":
    print(solve())
