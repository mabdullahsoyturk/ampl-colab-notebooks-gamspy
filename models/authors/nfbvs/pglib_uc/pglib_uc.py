"""Unit commitment model of the Power Grid Library (authors/nfbvs/pglib_uc/pglib_uc.ipynb).

The notebook downloads the instance rts_gmlc/2020-02-09 (73 thermal units, 81
renewable units, 48 hours). data/nfbvs has an unchanged copy, from
https://github.com/power-grid-lib/pglib-uc (data licence CC BY 4.0), and a
small instance cut from it: 10 thermal units, 2 wind farms, 12 hours, demand
and reserves scaled. The numbers of the equations are those of the notebook.
solve() runs the small one. solve(full=True) needs about two minutes more and
found 2167849.377, the value that the notebook prints for Gurobi.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "nfbvs"
FIELDS = """must_run power_output_minimum power_output_maximum ramp_up_limit ramp_down_limit ramp_startup_limit
ramp_shutdown_limit time_up_minimum time_down_minimum power_output_t0 unit_on_t0 time_down_t0 time_up_t0""".split()


def solve_instance(name, gap):
    data = json.loads((DATA / f"{name}.json").read_text())
    thermal, renewable = data["thermal_generators"], data["renewable_generators"]
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(1, data["time_periods"] + 1)], description="hours")
    g = gp.Set(m, "g", records=list(thermal), description="thermal units")
    w = gp.Set(m, "w", records=list(renewable), description="renewable units")
    s = gp.Set(m, "s", records=[f"s{n}" for n in range(1, 1 + max(len(r["startup"]) for r in thermal.values()))])
    point = gp.Set(
        m,
        "point",
        records=[f"point{n}" for n in range(1, 1 + max(len(r["piecewise_production"]) for r in thermal.values()))],
    )
    tt = gp.Alias(m, "tt", t)

    demand, reserves = (
        gp.Parameter(m, k, domain=t, records=list(zip(t.toList(), data[k]))) for k in ("demand", "reserves")
    )
    unit = {k: gp.Parameter(m, k, domain=g, records=[(u, row[k]) for u, row in thermal.items()]) for k in FIELDS}
    p_min, p_max, on0 = unit["power_output_minimum"], unit["power_output_maximum"], unit["unit_on_t0"]
    p0 = gp.Parameter(m, "p0", domain=g, description="initial power above the minimum")
    p0[g] = on0[g] * (unit["power_output_t0"][g] - p_min[g])
    lag, start_cost = (
        gp.Parameter(
            m,
            f"startup_{k}",
            domain=[g, s],
            records=[(u, f"s{n}", c[k]) for u, row in thermal.items() for n, c in enumerate(row["startup"], 1)],
        )
        for k in ("lag", "cost")
    )
    point_mw, point_cost = (
        gp.Parameter(
            m,
            f"point_{k}",
            domain=[g, point],
            records=[
                (u, f"point{n}", c[k])
                for u, row in thermal.items()
                for n, c in enumerate(row["piecewise_production"], 1)
            ],
        )
        for k in ("mw", "cost")
    )
    category = gp.Set(
        m,
        "category",
        domain=[g, s],
        records=[(u, f"s{n + 1}") for u, r in thermal.items() for n in range(len(r["startup"]))],
    )
    segment = gp.Set(
        m,
        "segment",
        domain=[g, point],
        records=[(u, f"point{n + 1}") for u, r in thermal.items() for n in range(len(r["piecewise_production"]))],
    )
    # time_up = 0 or 1 counts the current hour only
    up_time, down_time = gp.Parameter(m, "up_time", domain=g), gp.Parameter(m, "down_time", domain=g)
    up_time[g] = gp.math.Min(unit["time_up_minimum"][g], gp.Card(t))
    down_time[g] = gp.math.Min(unit["time_down_minimum"][g], gp.Card(t))

    cost = gp.Variable(m, "cost", domain=[g, t], description="cost above the minimum output")
    p = gp.Variable(m, "p", type="positive", domain=[g, t], description="power above the minimum output")
    r = gp.Variable(m, "r", type="positive", domain=[g, t], description="spinning reserve")
    pw = gp.Variable(m, "pw", type="positive", domain=[w, t], description="renewable power")
    on = gp.Variable(m, "on", type="binary", domain=[g, t])
    start = gp.Variable(m, "start", type="binary", domain=[g, t])
    stop = gp.Variable(m, "stop", type="binary", domain=[g, t])
    start_type = gp.Variable(m, "start_type", type="binary", domain=[g, s, t])
    weight = gp.Variable(m, "weight", type="positive", domain=[g, point, t], description="weights of the cost points")
    for k, bound in (("minimum", pw.lo), ("maximum", pw.up)):  # (24)
        values = gp.Parameter(
            m,
            f"renewable_{k}",
            domain=[w, t],
            records=[
                (u, f"t{n}", v) for u, row in renewable.items() for n, v in enumerate(row[f"power_output_{k}"], 1)
            ],
        )
        bound[w, t] = values[w, t]

    # initial conditions (4), (5), (7) and must-run units (11)
    remaining = gp.Parameter(m, "remaining", domain=g, description="hours the initial state must be kept")
    remaining[g] = gp.math.Max(0, unit["time_up_minimum"][g] - unit["time_up_t0"][g]).where[on0[g] == 1]
    on.lo[g, t].where[(gp.Ord(t) <= remaining[g]) | unit["must_run"][g]] = 1
    remaining[g] = gp.math.Max(0, unit["time_down_minimum"][g] - unit["time_down_t0"][g]).where[on0[g] == 0]
    on.up[g, t].where[gp.Ord(t) <= remaining[g]] = 0
    start_type.up[g, s, t].where[
        category[g, s.lead(1)]
        & (gp.Ord(t) >= gp.math.Max(1, lag[g, s.lead(1)] - unit["time_down_t0"][g] + 1))
        & (gp.Ord(t) < lag[g, s.lead(1)])
    ] = 0

    first, last = gp.Ord(t) == 1, gp.Ord(t) == gp.Card(t)
    balance = gp.Equation(m, "balance", domain=t)  # (2)
    balance[t] = gp.Sum(g, p[g, t] + p_min[g] * on[g, t]) + gp.Sum(w, pw[w, t]) == demand[t]
    reserve = gp.Equation(m, "reserve", domain=t)  # (3)
    reserve[t] = gp.Sum(g, r[g, t]) >= reserves[t]
    logical = gp.Equation(m, "logical", domain=[g, t])  # (6), (12)
    logical[g, t] = on[g, t] - on[g, t.lag(1)] - on0[g].where[first] == start[g, t] - stop[g, t]
    ramp_up = gp.Equation(m, "ramp_up", domain=[g, t])  # (8), (19)
    ramp_up[g, t] = p[g, t] + r[g, t] - p[g, t.lag(1)] - p0[g].where[first] <= unit["ramp_up_limit"][g]
    ramp_down = gp.Equation(m, "ramp_down", domain=[g, t])  # (9), (20)
    ramp_down[g, t] = p[g, t.lag(1)] + p0[g].where[first] - p[g, t] <= unit["ramp_down_limit"][g]
    stop_first = gp.Equation(m, "stop_first", domain=[g, t])  # (10)
    stop_first[g, t].where[first] = (
        p0[g] <= on0[g] * (p_max[g] - p_min[g]) - gp.math.Max(p_max[g] - unit["ramp_shutdown_limit"][g], 0) * stop[g, t]
    )
    min_up = gp.Equation(m, "min_up", domain=[g, t])  # (13)
    min_up[g, t].where[gp.Ord(t) >= up_time[g]] = (
        gp.Sum(tt.where[(gp.Ord(tt) > gp.Ord(t) - up_time[g]) & (gp.Ord(tt) <= gp.Ord(t))], start[g, tt]) <= on[g, t]
    )
    min_down = gp.Equation(m, "min_down", domain=[g, t])  # (14)
    min_down[g, t].where[gp.Ord(t) >= down_time[g]] = (
        gp.Sum(tt.where[(gp.Ord(tt) > gp.Ord(t) - down_time[g]) & (gp.Ord(tt) <= gp.Ord(t))], stop[g, tt])
        <= 1 - on[g, t]
    )
    warm_start = gp.Equation(m, "warm_start", domain=[g, s, t])  # (15)
    warm_start[g, s, t].where[category[g, s.lead(1)] & (gp.Ord(t) >= lag[g, s.lead(1)])] = start_type[
        g, s, t
    ] <= gp.Sum(
        tt.where[(gp.Ord(t) - gp.Ord(tt) >= lag[g, s]) & (gp.Ord(t) - gp.Ord(tt) < lag[g, s.lead(1)])],
        stop[g, tt],
    )
    one_type = gp.Equation(m, "one_type", domain=[g, t])  # (16)
    one_type[g, t] = start[g, t] == gp.Sum(category[g, s], start_type[g, s, t])
    max_start = gp.Equation(m, "max_start", domain=[g, t])  # (17)
    max_start[g, t] = (
        p[g, t] + r[g, t]
        <= (p_max[g] - p_min[g]) * on[g, t] - gp.math.Max(p_max[g] - unit["ramp_startup_limit"][g], 0) * start[g, t]
    )
    max_stop = gp.Equation(m, "max_stop", domain=[g, t])  # (18)
    max_stop[g, t].where[~last] = (
        p[g, t] + r[g, t]
        <= (p_max[g] - p_min[g]) * on[g, t]
        - gp.math.Max(p_max[g] - unit["ramp_shutdown_limit"][g], 0) * stop[g, t.lead(1)]
    )
    power_points = gp.Equation(m, "power_points", domain=[g, t])  # (21)
    power_points[g, t] = p[g, t] == gp.Sum(
        segment[g, point], (point_mw[g, point] - point_mw[g, "point1"]) * weight[g, point, t]
    )
    cost_points = gp.Equation(m, "cost_points", domain=[g, t])  # (22)
    cost_points[g, t] = cost[g, t] == gp.Sum(
        segment[g, point], (point_cost[g, point] - point_cost[g, "point1"]) * weight[g, point, t]
    )
    weights = gp.Equation(m, "weights", domain=[g, t])  # (23)
    weights[g, t] = on[g, t] == gp.Sum(segment[g, point], weight[g, point, t])

    commitment = gp.Model(
        m,
        "commitment",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum([g, t], cost[g, t] + point_cost[g, "point1"] * on[g, t])  # (1)
        + gp.Sum([category[g, s], t], start_cost[g, s] * start_type[g, s, t]),
    )
    commitment.solve(
        solver="CPLEX", options=gp.Options(relative_optimality_gap=gap, time_limit=300), solver_options={"threads": 4}
    )
    assert commitment.solve_status == gp.SolveStatus.NormalCompletion, commitment.solve_status
    assert commitment.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), commitment.status
    return {"objective": commitment.objective_value}


def solve(full=False):
    result = {"small": solve_instance("pglib_uc_small", 0)}
    if full:
        result["rts_gmlc"] = solve_instance("rts_gmlc_2020-02-09", 1e-3)
    return result


if __name__ == "__main__":
    print(solve())
