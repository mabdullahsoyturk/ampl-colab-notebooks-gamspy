"""Hydrothermal scheduling as a second-order cone model (authors/glebbelov/conic/hydrothermal.ipynb)."""

import gamspy as gp

LOAD = [1200, 1500, 1100, 1800, 950, 1300]  # MW in each 12 hour period
HOURS = 12
LOSS_COEFFICIENT = 0.00008
VOLUME = (60e3, 120e3)
START_VOLUME = 100e3
THERMAL = (150, 1500)
HYDRO_MAX = 1000


def solve():
    m = gp.Container()
    tt = gp.Set(m, "tt", records=range(len(LOAD) + 1), description="time points")
    t = gp.Set(m, "t", domain=tt, records=range(1, len(LOAD) + 1), description="periods")
    load = gp.Parameter(m, "load", domain=tt, records=list(enumerate(LOAD, 1)))

    cost_sqr = gp.Variable(m, "cost_sqr", type="positive", domain=tt, description="quadratic term of the costs")
    thermal = gp.Variable(m, "thermal", domain=tt, description="output of the steam plant (MW)")
    hydro = gp.Variable(m, "hydro", type="positive", domain=tt, description="output of the hydro plant (MW)")
    loss = gp.Variable(m, "loss", type="positive", domain=tt, description="loss (MW)")
    q = gp.Variable(m, "q", type="positive", domain=tt, description="hydro flow rate (acre-ft per hour)")
    v = gp.Variable(m, "v", domain=tt, description="reservoir volume at the end of the period")
    thermal.lo[t], thermal.up[t] = THERMAL
    hydro.up[t] = HYDRO_MAX
    v.lo[tt], v.up[tt] = VOLUME
    v.fx["0"] = START_VOLUME

    cost_cone = gp.Equation(m, "cost_cone", domain=tt)
    cost_cone[t[tt]] = cost_sqr[tt] >= 0.0016 * gp.math.sqr(thermal[tt])
    loss_cone = gp.Equation(m, "loss_cone", domain=tt)
    loss_cone[t[tt]] = loss[tt] >= LOSS_COEFFICIENT * gp.math.sqr(hydro[tt])
    demand = gp.Equation(m, "demand", domain=tt)
    demand[t[tt]] = thermal[tt] + hydro[tt] == load[tt] + loss[tt]
    flow = gp.Equation(m, "flow", domain=tt)
    flow[t[tt]] = v[tt] == v[tt.lag(1)] + (2000 - q[tt]) * HOURS
    discharge = gp.Equation(m, "discharge", domain=tt)
    discharge[t[tt]] = q[tt] == 330 + 4.97 * hydro[tt]

    model = gp.Model(
        m,
        "hydrothermal",
        equations=m.getEquations(),
        problem="QCP",
        sense="min",
        objective=1.15 * HOURS * len(LOAD) * gp.Sum(t, 500 + 8 * thermal[t] + cost_sqr[t]),
    )
    model.solve(solver="CONOPT")  # convex, so the local solution is the global one
    assert model.status == gp.ModelStatus.OptimalLocal
    return {
        "objective": model.objective_value,
        "thermal": {k: x for k, x in thermal.toDict().items() if k != "0"},
        "hydro": {k: x for k, x in hydro.toDict().items() if k != "0"},
    }


if __name__ == "__main__":
    print(solve())
