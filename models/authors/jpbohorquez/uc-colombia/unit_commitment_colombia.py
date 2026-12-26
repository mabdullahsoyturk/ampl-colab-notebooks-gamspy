"""Colombian unit commitment with reserve (authors/jpbohorquez/uc-colombia/unit_commitment_colombia.ipynb).

The port has the formulation of the last part of the notebook, in which only
plants with the respective data have start-ups, ramps and minimum times. In the
first formulation every plant has all constraints, and missing ramps count as 0,
so that those plants cannot change their output while they are on. solve()
returns the day of the notebook, with and without the reserve, and an instance
with eleven plants and a fifth of the demand.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "jpbohorquez" / "colombia.json"
DEFICIT_COST, DEFAULT_PRICE = 24595, 85
SMALL = ["MIELI", "ALBAN", "CHIVOR", "PORCEII"]  # hydro plants with reserve
SMALL += ["BARRANQUILLA3", "FLORES4CC", "GECELCA-32", "GUAJIRA1", "GUAJIRA2", "PAIPA1", "PAIPA2"]


def unit_commitment(reserve, plants=None, scale=1.0, gap=1e-6):
    data = json.loads(DATA.read_text())
    if plants:
        data = {k: {p: row[p] for p in plants if p in row} if isinstance(row, dict) else row for k, row in data.items()}
    hours = range(1, 25)

    m = gp.Container()
    t = gp.Set(m, "t", records=[f"h{n}" for n in hours], description="hours")
    tt = gp.Alias(m, "tt", t)
    p = gp.Set(m, "p", records=list(data["output"]), description="plants")
    costly = gp.Set(m, "costly", domain=p, records=list(data["start_cost"]), description="plants with a start-up cost")
    ramped = gp.Set(m, "ramped", domain=p, records=list(data["ramps"]), description="plants with ramps")
    timed = gp.Set(m, "timed", domain=p, records=list(data["times"]), description="plants with minimum times")

    def hourly(name, rows):
        return gp.Parameter(
            m, name, domain=[p, t], records=[(k, f"h{n}", v) for k, r in rows.items() for n, v in zip(hours, r)]
        )

    def single(name, rows, column=None):
        return gp.Parameter(
            m, name, domain=p, records=[(k, r if column is None else r[column]) for k, r in rows.items()]
        )

    demand, requirement = (
        gp.Parameter(m, name, domain=t, records=[(f"h{n}", v * scale) for n, v in zip(hours, data[name])])
        for name in ("demand", "requirement")
    )
    most, most_reserve = hourly("most", data["output"]), hourly("most_reserve", data["reserve"])
    least = gp.Parameter(m, "least", domain=[p, t], description="0 in the first hour, because of the ramps")
    least[p, t].where[gp.Ord(t) > 1] = single("min_output", data["min_output"])[p]
    price = single("price", {k: data["price"].get(k, DEFAULT_PRICE) for k in data["output"]})
    start_cost = single("start_cost", data["start_cost"])
    was_on, hours_on, hours_off, power = (
        single(name, data["initial"], c) for c, name in enumerate(("was_on", "hours_on", "hours_off", "power"))
    )
    ramp_up, ramp_down = (single(name, data["ramps"], c) for c, name in enumerate(("ramp_up", "ramp_down")))
    min_up, min_down = (single(name, data["times"], c) for c, name in enumerate(("min_up", "min_down")))

    generation = gp.Variable(m, "generation", type="positive", domain=[p, t], description="MW")
    on = gp.Variable(m, "on", type="binary", domain=[p, t])
    start = gp.Variable(m, "start", type="binary", domain=[p, t])
    stop = gp.Variable(m, "stop", type="binary", domain=[p, t])
    deficit = gp.Variable(m, "deficit", type="positive", domain=t)
    up = gp.Variable(m, "up", type="positive", domain=[p, t], description="upward reserve")
    down = gp.Variable(m, "down", type="positive", domain=[p, t], description="downward reserve")
    up.up[p, t] = down.up[p, t] = most_reserve[p, t] * int(reserve)
    first = gp.Number(1).where[gp.Ord(t) == 1]
    on_before = on[p, t.lag(1)] + was_on[p] * first
    before = generation[p, t.lag(1)] + power[p] * first

    balance = gp.Equation(m, "balance", domain=t)
    balance[t] = gp.Sum(p, generation[p, t]) + deficit[t] == demand[t]
    lower = gp.Equation(m, "lower", domain=[p, t])
    lower[p, t] = generation[p, t] - down[p, t] >= least[p, t] * on[p, t]
    upper = gp.Equation(m, "upper", domain=[p, t])
    upper[p, t] = generation[p, t] + up[p, t] <= most[p, t] * on[p, t]
    states = gp.Equation(m, "states", domain=[p, t])
    states[costly[p], t] = on[p, t] - on_before == start[p, t] - stop[p, t]
    not_both = gp.Equation(m, "not_both", domain=[p, t])
    not_both[costly[p], t] = start[p, t] + stop[p, t] <= 1
    faster = gp.Equation(m, "faster", domain=[p, t])
    faster[ramped[p], t] = generation[p, t] - before <= ramp_up[p] * on_before + most[p, t] * start[p, t]
    slower = gp.Equation(m, "slower", domain=[p, t])
    slower[ramped[p], t] = (
        before - generation[p, t] <= ramp_down[p] * on[p, t] + (power[p] * first + most[p, t.lag(1)]) * stop[p, t]
    )
    age = gp.Ord(tt) - gp.Ord(t)
    stay_on = gp.Equation(m, "stay_on", domain=[p, t])
    stay_on[timed[p], t] = gp.Sum(tt.where[(age >= 0) & (age < min_up[p])], on[p, tt] - start[p, t]) >= 0
    stay_off = gp.Equation(m, "stay_off", domain=[p, t])
    stay_off[timed[p], t] = gp.Sum(tt.where[(age >= 0) & (age < min_down[p])], 1 - on[p, tt] - stop[p, t]) >= 0
    on.fx[timed[p], t].where[was_on[p] & (gp.Ord(t) <= min_up[p] - hours_on[p])] = 1
    on.fx[timed[p], t].where[~was_on[p] & (gp.Ord(t) <= min_down[p] - hours_off[p])] = 0
    equations = [balance, lower, upper, states, not_both, faster, slower, stay_on, stay_off]
    if reserve:
        up_balance = gp.Equation(m, "up_balance", domain=t)
        up_balance[t] = gp.Sum(p, up[p, t]) >= requirement[t]
        down_balance = gp.Equation(m, "down_balance", domain=t)
        down_balance[t] = gp.Sum(p, down[p, t]) >= requirement[t]
        equations += [up_balance, down_balance]

    cost = (
        gp.Sum([p, t], price[p] * (generation[p, t] + up[p, t] + down[p, t]))
        + gp.Sum([costly[p], t], start_cost[p] * (start[p, t] + stop[p, t]))
        + DEFICIT_COST * gp.Sum(t, deficit[t])
    )
    market = gp.Model(m, "market", equations=equations, problem="MIP", sense="min", objective=cost)
    market.solve(options=gp.Options(relative_optimality_gap=gap, time_limit=100), solver_options={"threads": 4})
    assert market.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), market.status
    assert market.solve_status == gp.SolveStatus.NormalCompletion, market.solve_status
    return {"objective": market.objective_value}


def solve():
    return {
        "energy": unit_commitment(reserve=False),
        "energy_and_reserve": unit_commitment(reserve=True),
        "small_energy": unit_commitment(reserve=False, plants=SMALL, scale=0.2),
        "small_energy_and_reserve": unit_commitment(reserve=True, plants=SMALL, scale=0.2),
    }


if __name__ == "__main__":
    print(solve())
