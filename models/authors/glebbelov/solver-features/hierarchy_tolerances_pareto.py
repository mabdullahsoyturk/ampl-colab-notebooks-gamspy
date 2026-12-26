"""Cost, emissions and starts of a unit commitment in lexicographic order
(authors/glebbelov/solver-features/hierarchy_tolerances_pareto.ipynb).

The objective hierarchy of the AMPL drivers is written as a sequence of solves: each goal is bounded by its optimum
times (1 + tolerance) before the next goal is optimised.
"""

import sys
from pathlib import Path

import gamspy as gp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _uc_fleet import Fleet  # noqa: E402

TOLERANCES = (0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10)
HOLD = 1e-6  # tolerance on emissions in the last pass that makes a point efficient


def solve():
    fleet = Fleet(reserve_fraction=0.08)
    m = fleet.m
    cost_cap = gp.Parameter(m, "cost_cap")
    emission_cap = gp.Parameter(m, "emission_cap")
    cost_row = gp.Equation(m, "cost_row")
    cost_row[...] = fleet.cost <= cost_cap
    emission_row = gp.Equation(m, "emission_row")
    emission_row[...] = fleet.emissions <= emission_cap

    cheapest = fleet.optimize("cheapest", fleet.cost)
    result = {"cheapest": cheapest, "cleanest": fleet.optimize("cleanest", fleet.emissions)}

    front = {}
    for tolerance in TOLERANCES:
        cost_cap.setRecords(cheapest * (1 + tolerance))
        emissions = fleet.optimize("low_emissions", fleet.emissions, [cost_row])
        emission_cap.setRecords(emissions * (1 + HOLD))
        cost = fleet.optimize("efficient", fleet.cost, [cost_row, emission_row])
        front[str(tolerance).replace(".", "_")] = {"emissions": emissions, "cost": cost}

    cost_cap.setRecords(cheapest * 1.02)
    emission_cap.setRecords(front["0_02"]["emissions"] * 1.05)
    starts = fleet.optimize("few_starts", fleet.starts, [cost_row, emission_row])
    return {**result, "front": front, "starts": starts}


if __name__ == "__main__":
    print(solve())
