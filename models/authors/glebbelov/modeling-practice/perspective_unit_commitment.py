"""Unit commitment with and without perspective cuts
(authors/glebbelov/modeling-practice/perspective_unit_commitment.ipynb).

The convex piecewise-linear cost is written as max-of-affine rows (binary_epigraph) and with the intercepts multiplied
by the on/off binary (binary_perspective). The AMPL variants binary_pl (<<breakpoints; slopes>> syntax) and
semicontinuous_perspective (domain {0} union [pmin, pmax] with if-then intercepts) describe the same two polyhedra and
have the same bounds upstream, so they are not repeated.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "perspective_unit_commitment.json"


def solve_instance(data):
    n_seg, periods, units = data["n_seg"], len(data["dem"]), len(data["pmin"])
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(1, periods + 1)], description="periods")
    u = gp.Set(m, "u", records=[f"u{n}" for n in range(units)], description="units")
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(1, n_seg + 1)], description="cost segments")
    kk = gp.Alias(m, "kk", k)

    def by_unit(name):
        return gp.Parameter(m, name, domain=u, records=[(f"u{n}", v) for n, v in enumerate(data[name])])

    pmin, pmax, fix, su = (by_unit(name) for name in ("pmin", "pmax", "fix", "su"))
    dem = gp.Parameter(m, "dem", domain=t, records=[(f"t{n}", v) for n, v in enumerate(data["dem"], 1)])

    def by_segment(name):
        rows = [(f"u{a}", f"k{b}", v) for a, row in enumerate(data[name]) for b, v in enumerate(row, 1)]
        return gp.Parameter(m, name, domain=[u, k], records=rows)

    slope, brk = by_segment("slope"), by_segment("brk")
    intercept = gp.Parameter(m, "intercept", domain=[u, k])
    intercept[u, k] = gp.Sum(kk.where[kk.ord < k.ord], (slope[u, kk] - slope[u, kk.lead(1)]) * brk[u, kk])

    start = gp.Variable(m, "start", type="binary", domain=[u, t])
    on = gp.Variable(m, "on", type="binary", domain=[u, t])
    p = gp.Variable(m, "p", type="positive", domain=[u, t], description="output")
    cost = gp.Variable(m, "cost", type="positive", domain=[u, t], description="fuel cost")

    low = gp.Equation(m, "low", domain=[u, t])
    low[u, t] = p[u, t] >= pmin[u] * on[u, t]
    high = gp.Equation(m, "high", domain=[u, t])
    high[u, t] = p[u, t] <= pmax[u] * on[u, t]
    demand = gp.Equation(m, "demand", domain=t)
    demand[t] = gp.Sum(u, p[u, t]) >= dem[t]
    start_def = gp.Equation(m, "start_def", domain=[u, t])
    start_def[u, t].where[~t.first] = start[u, t] >= on[u, t] - on[u, t.lag(1)]
    epigraph = gp.Equation(m, "epigraph", domain=[u, t, k])
    epigraph[u, t, k] = cost[u, t] >= slope[u, k] * p[u, t] + intercept[u, k]
    perspective = gp.Equation(m, "perspective", domain=[u, t, k])
    perspective[u, t, k] = cost[u, t] >= slope[u, k] * p[u, t] + intercept[u, k] * on[u, t]

    result = {}
    for name, cost_rows in {"binary_epigraph": epigraph, "binary_perspective": perspective}.items():
        result[name] = {}
        for key, problem in {"root_bound": "RMIP", "optimum": "MIP"}.items():
            model = gp.Model(
                m,
                f"{name}_{problem}",
                equations=[low, high, demand, start_def, cost_rows],
                problem=problem,
                sense="min",
                objective=gp.Sum([u, t], cost[u, t] + fix[u] * on[u, t] + su[u] * start[u, t]),
            )
            model.solve(options=gp.Options(relative_optimality_gap=1e-7, threads=4))
            assert model.status == gp.ModelStatus.OptimalGlobal
            result[name][key] = model.objective_value
    return result


def solve():
    return {name: solve_instance(data) for name, data in json.loads(DATA.read_text()).items()}


if __name__ == "__main__":
    print(solve())
