"""Unit commitment for cost, then emissions (authors/marcos-dv/energy/unit_commitment_minlp_mp2nl.ipynb).

Upstream writes the on/off and start-up logic with AMPL's logical operators and
solves both objectives with Knitro. Here the logic is written with linear
constraints, which makes the problem a convex MIQCP that CPLEX solves to
optimality: first the cost, then the emissions with at most 10 % extra cost
(the value in the code; the text of the notebook says 5 %). The default is the
first 12 of the 72 hours; the full horizon is still 0.1 % from proven optimality
after a minute, at a cost of 194114 against about 225702 in the notebook, where
Knitro returns a local solution.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "marcos-dv" / "unit_commitment.json"
FIELDS = ["min_output", "max_output", "ramp_up_limit", "linear_cost", "quadratic_cost", "startup_cost", "emission_rate"]


def solve(periods=12):
    data = json.loads(DATA.read_text())["small"]
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(1, periods + 1)], description="hours")
    g = gp.Set(m, "g", records=list(data["generators"]), description="generators")
    demand = gp.Parameter(
        m, "demand", domain=t, records=[(f"t{n}", v) for n, v in enumerate(data["demand"][:periods], 1)]
    )
    p_min, p_max, ramp, linear, quadratic, start_cost, emission = (
        gp.Parameter(m, name, domain=g, records=[(k, row[name]) for k, row in data["generators"].items()])
        for name in FIELDS
    )

    on = gp.Variable(m, "on", type="binary", domain=[g, t])
    start = gp.Variable(m, "start", type="binary", domain=[g, t])
    power = gp.Variable(m, "power", type="positive", domain=[g, t])

    meet_demand = gp.Equation(m, "meet_demand", domain=t)
    meet_demand[t] = gp.Sum(g, power[g, t]) >= demand[t]
    at_least = gp.Equation(m, "at_least", domain=[g, t])
    at_least[g, t] = power[g, t] >= p_min[g] * on[g, t]
    at_most = gp.Equation(m, "at_most", domain=[g, t])
    at_most[g, t] = power[g, t] <= p_max[g] * on[g, t]
    # start = on and not on in the previous hour; units are off before the first hour
    start_if = gp.Equation(m, "start_if", domain=[g, t])
    start_if[g, t] = start[g, t] >= on[g, t] - on[g, t.lag(1)]
    start_on = gp.Equation(m, "start_on", domain=[g, t])
    start_on[g, t] = start[g, t] <= on[g, t]
    start_off = gp.Equation(m, "start_off", domain=[g, t])
    start_off[g, t].where[gp.Ord(t) > 1] = start[g, t] <= 1 - on[g, t.lag(1)]
    ramp_up = gp.Equation(m, "ramp_up", domain=[g, t])
    ramp_up[g, t].where[gp.Ord(t) > 1] = power[g, t] - power[g, t.lag(1)] <= ramp[g]
    ramp_down = gp.Equation(m, "ramp_down", domain=[g, t])
    ramp_down[g, t].where[gp.Ord(t) > 1] = power[g, t.lag(1)] - power[g, t] <= ramp[g]
    equations = [meet_demand, at_least, at_most, start_if, start_on, start_off, ramp_up, ramp_down]

    cost = gp.Sum(
        [g, t], linear[g] * power[g, t] + quadratic[g] * gp.math.sqr(power[g, t]) + start_cost[g] * start[g, t]
    )
    emissions = gp.Sum([g, t], emission[g] * power[g, t])
    cost_bound = gp.Parameter(m, "cost_bound")
    keep_cost = gp.Equation(m, "keep_cost")
    keep_cost[...] = cost <= cost_bound

    cheapest = gp.Model(m, "cheapest", equations=equations, problem="MIQCP", sense="min", objective=cost)
    cleanest = gp.Model(
        m, "cleanest", equations=[*equations, keep_cost], problem="MIQCP", sense="min", objective=emissions
    )
    options = gp.Options(relative_optimality_gap=1e-6, time_limit=300)
    for model in (cheapest, cleanest):
        model.solve(solver="CPLEX", options=options)
        assert model.solve_status == gp.SolveStatus.NormalCompletion, model.solve_status
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), model.status
        cost_bound[...] = 1.1 * cheapest.objective_value
    return {"cost": cheapest.objective_value, "emissions": cleanest.objective_value}


if __name__ == "__main__":
    print(solve())
