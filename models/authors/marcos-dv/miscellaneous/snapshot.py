"""Warm start of a unit commitment from a stored solution (authors/marcos-dv/miscellaneous/snapshot.ipynb).

Upstream stops Gurobi after 45 seconds, writes the AMPL session with `snapshot`,
and continues from it in a new session. Here the first solve stops at a loose
gap, the container is written to a GDX file, and a new container reads the
levels back and passes them to CPLEX with `mipstart`. The default is the first
3 of the 1200 hours, for which the optimum is known.
"""

import json
import tempfile
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "marcos-dv" / "unit_commitment.json"


def build(periods):
    data = json.loads(DATA.read_text())["large"]
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(1, periods + 1)], description="hours")
    g = gp.Set(m, "g", records=list(data["generators"]), description="generators")
    demand = gp.Parameter(
        m, "demand", domain=t, records=[(f"t{n}", v) for n, v in enumerate(data["demand"][:periods], 1)]
    )
    p_min, p_max, up, down, linear, quadratic, start_cost, _ = (
        gp.Parameter(m, name, domain=g, records=[(k, row[name]) for k, row in data["generators"].items()])
        for name in data["generators"]["G1"]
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

    cost = gp.Sum(
        [g, t], linear[g] * power[g, t] + quadratic[g] * gp.math.sqr(power[g, t]) + start_cost[g] * start[g, t]
    )
    return m, gp.Model(m, "commitment", equations=m.getEquations(), problem="MIQCP", sense="min", objective=cost)


def solve(periods=3):
    m, commitment = build(periods)
    commitment.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=0.05))
    assert commitment.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    first = commitment.objective_value
    names = ["on", "start", "power"]
    with tempfile.TemporaryDirectory() as folder:
        snapshot = str(Path(folder) / "snapshot.gdx")
        m.write(snapshot, names)
        m, commitment = build(periods)
        m.loadRecordsFromGdx(snapshot, names)
    commitment.solve(
        solver="CPLEX",
        options=gp.Options(relative_optimality_gap=1e-7, time_limit=300),
        solver_options={"mipstart": 1},
    )
    assert commitment.solve_status == gp.SolveStatus.NormalCompletion, commitment.solve_status
    assert commitment.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), commitment.status
    return {"objective": commitment.objective_value, "first": first}


if __name__ == "__main__":
    print(solve())
