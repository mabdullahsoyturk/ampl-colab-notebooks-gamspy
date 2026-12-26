"""Stochastic facility location by Benders decomposition (authors/gomfy/dev/3_benders_stoch_floc.ipynb).

The notebooks 4 to 6 of the series run the same algorithm on the same data with the loop written in Python, with threads
and through a solver callback interface. Upstream also has feasibility cuts, which never occur: the first solve has all
facilities open and the master always buys enough capacity.
"""

from _floc import FACILITIES, PROBABILITY, Benders

EPSILON = 1e-5


def solve():
    benders = Benders()
    facility_open = dict.fromkeys(FACILITIES.index, 1)
    bound = dict.fromkeys(PROBABILITY, 0.0)
    objective, iteration = None, 0
    while True:
        iteration += 1
        violated = False
        operating_cost = {}
        for scenario in PROBABILITY:
            cost, customer_price, facility_price = benders.solve_sub(scenario, facility_open)
            operating_cost[scenario] = cost
            if cost > bound[scenario] + EPSILON:
                benders.add_cut(iteration, scenario, customer_price, facility_price)
                violated = True
        if not violated:
            break
        objective, facility_open, bound = benders.solve_master()
    return {
        "objective": objective,
        "iterations": iteration,
        "open": sorted(k for k, v in facility_open.items() if v),
        "operating_cost": operating_cost,
    }


if __name__ == "__main__":
    print(solve())
