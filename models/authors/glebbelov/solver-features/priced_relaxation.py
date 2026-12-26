"""Priced violations of an infeasible unit commitment (authors/glebbelov/solver-features/priced_relaxation.ipynb).

The feasibility relaxation, a solver feature in the notebook, is written with slack variables: first the cheapest
violation of demand, reserve and inertia, then the cheapest plan with that violation.
"""

import sys
from pathlib import Path

import gamspy as gp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _uc_fleet import Fleet  # noqa: E402

PRICES = {"balance": 5000, "excess": 5000, "reserve": 300, "inertia": 1000}  # $ per unit of violation


def price_curve(fleet, prices):
    """Cost and missing reserve when each MW of missing reserve has a price."""
    short, t = fleet.short["reserve"], fleet.t
    short.up[t] = float("inf")
    price = gp.Parameter(fleet.m, "price")
    curve = {}
    for value in prices:
        price.setRecords(value)
        total = fleet.optimize("priced", fleet.cost + price * gp.Sum(t, short[t]))
        missing = sum(short.toDict().values())
        curve[str(value)] = {"cost": total - value * missing, "short": missing}
    return curve


def solve():
    fleet = Fleet(reserve_fraction=0.15, without=["NUKE1"])
    m, t = fleet.m, fleet.t
    for slack in fleet.short.values():
        slack.up[t] = float("inf")
    penalty = sum(price * gp.Sum(t, fleet.short[name][t]) for name, price in PRICES.items())
    violation = fleet.optimize("least_violation", penalty)
    keep = gp.Equation(m, "keep_violation")
    keep[...] = penalty <= violation
    cost = fleet.optimize("cheapest_plan", fleet.cost, [keep])
    missing = {k: v for k, v in fleet.short["reserve"].toDict().items() if v > 1e-6}

    outage = Fleet(reserve_fraction=0.15, without=["NUKE1"])
    full = Fleet(reserve_fraction=0.30)
    return {
        "relaxation": {"violation": violation, "cost": cost, "reserve_short": missing},
        "outage_curve": price_curve(outage, (10, 30, 100, 300, 1000)),
        "full_fleet_curve": price_curve(full, (10, 20, 30, 50, 100, 200, 300, 1000)),
    }


if __name__ == "__main__":
    print(solve())
