"""Cost, then emissions of a unit commitment (authors/marcos-dv/miscellaneous/emulate_multiobjective.ipynb).

The first optimum becomes a bound for the second model (with 1e-6 relative slack,
because no point is feasible within the tolerances at the exact value). Upstream uses Knitro,
which finds local optima; here the logical conditions are linear and CPLEX
solves the convex MIQCPs to optimality. The default is the first 8 of the 72 hours.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "marcos-dv" / "unit_commitment.json"


def solve(periods=8):
    data = json.loads(DATA.read_text())["small"]
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(1, periods + 1)], description="hours")
    g = gp.Set(m, "g", records=list(data["generators"]), description="generators")
    demand = gp.Parameter(
        m, "demand", domain=t, records=[(f"t{n}", v) for n, v in enumerate(data["demand"][:periods], 1)]
    )
    p_min, p_max, up, down, linear, quadratic, start_cost, emission = (
        gp.Parameter(m, name, domain=g, records=[(k, row[name]) for k, row in data["generators"].items()])
        for name in data["generators"]["G1"]
    )

    on = gp.Variable(m, "on", type="binary", domain=[g, t])
    start = gp.Variable(m, "start", type="binary", domain=[g, t])
    power = gp.Variable(m, "power", type="positive", domain=[g, t])
    total_cost = gp.Variable(m, "total_cost")
    total_emissions = gp.Variable(m, "total_emissions")

    meet_demand = gp.Equation(m, "meet_demand", domain=t)
    meet_demand[t] = gp.Sum(g, power[g, t]) >= demand[t]
    at_least = gp.Equation(m, "at_least", domain=[g, t])
    at_least[g, t] = power[g, t] >= p_min[g] * on[g, t]
    at_most = gp.Equation(m, "at_most", domain=[g, t])
    at_most[g, t] = power[g, t] <= p_max[g] * on[g, t]
    start_if = gp.Equation(m, "start_if", domain=[g, t], description="units are off before the first hour")
    start_if[g, t] = start[g, t] >= on[g, t] - on[g, t.lag(1)]
    start_on = gp.Equation(m, "start_on", domain=[g, t])
    start_on[g, t] = start[g, t] <= on[g, t]
    start_off = gp.Equation(m, "start_off", domain=[g, t])
    start_off[g, t].where[gp.Ord(t) > 1] = start[g, t] <= 1 - on[g, t.lag(1)]
    ramp_up = gp.Equation(m, "ramp_up", domain=[g, t])
    ramp_up[g, t].where[gp.Ord(t) > 1] = power[g, t] - power[g, t.lag(1)] <= up[g]
    ramp_down = gp.Equation(m, "ramp_down", domain=[g, t])
    ramp_down[g, t].where[gp.Ord(t) > 1] = power[g, t.lag(1)] - power[g, t] <= down[g]
    define_cost = gp.Equation(m, "define_cost")
    define_cost[...] = total_cost >= gp.Sum(
        [g, t], linear[g] * power[g, t] + quadratic[g] * gp.math.sqr(power[g, t]) + start_cost[g] * start[g, t]
    )
    define_emissions = gp.Equation(m, "define_emissions")
    define_emissions[...] = total_emissions == gp.Sum([g, t], emission[g] * power[g, t])

    result = {}
    for name, objective in (("cost", total_cost), ("emissions", total_emissions)):
        model = gp.Model(
            m, f"min_{name}", equations=m.getEquations(), problem="MIQCP", sense="min", objective=objective
        )
        model.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=1e-7, time_limit=300))
        assert model.solve_status == gp.SolveStatus.NormalCompletion, model.solve_status
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), model.status
        result[name] = model.objective_value
        objective.up = (1 + 1e-6) * model.objective_value
    return result


if __name__ == "__main__":
    print(solve())
