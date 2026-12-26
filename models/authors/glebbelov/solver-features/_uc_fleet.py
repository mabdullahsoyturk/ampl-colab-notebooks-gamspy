"""Unit commitment of a small thermal fleet, shared by the four notebooks of authors/glebbelov/solver-features."""

import gamspy as gp

UNITS = ["NUKE1", "COAL1", "CCGT1", "GT1", "NUKE2", "COAL2", "CCGT2"]
UNIT_DATA = {
    "pmin": [300, 120, 80, 20, 300, 120, 80],  # MW
    "pmax": [500, 350, 250, 100, 500, 350, 250],  # MW
    "ramp": [60, 80, 120, 100, 60, 80, 120],  # MW per period
    "minup": [12, 6, 2, 1, 12, 6, 2],  # periods
    "mindn": [12, 5, 2, 1, 12, 5, 2],  # periods
    "fuel": [9, 24, 38, 75, 9, 25, 39],  # $/MWh
    "noload": [800, 500, 300, 100, 800, 500, 300],  # $/h while on
    "startcost": [9000, 6000, 2000, 400, 9000, 6000, 2000],  # $ per start
    "emis": [0, 0.95, 0.37, 0.55, 0, 0.969, 0.3774],  # t CO2 per MWh
    "on0": [1, 1, 0, 0, 1, 1, 0],  # on before the horizon
    "p0": [400, 200, 0, 0, 400, 200, 0],  # MW before the horizon
}
DEMAND = [1027, 960, 1093, 1325, 1557, 1490, 1027, 960, 1557, 1656, 1457, 1093]  # MW
HOURS_PER_PERIOD = 2
MIN_ONLINE = 2


class Fleet:
    """Symbols of the model. The slacks of demand, reserve and inertia are fixed to 0 until a caller frees them."""

    def __init__(self, reserve_fraction, without=()):
        self.units = [name for name in UNITS if name not in without]
        self.periods = [f"t{n}" for n in range(1, len(DEMAND) + 1)]
        self.m = m = gp.Container()
        self.t = t = gp.Set(m, "t", records=self.periods, description="periods")
        s = gp.Alias(m, "s", t)
        self.g = g = gp.Set(m, "g", records=self.units, description="units")
        data = {
            name: gp.Parameter(m, name, domain=g, records=[r for r in zip(UNITS, values) if r[0] in self.units])
            for name, values in UNIT_DATA.items()
        }
        self.pmax = pmax = data["pmax"]
        demand = gp.Parameter(m, "demand", domain=t, records=list(zip(self.periods, DEMAND)))
        reserve = [(name, round(reserve_fraction * d)) for name, d in zip(self.periods, DEMAND)]
        reserve = gp.Parameter(m, "reserve", domain=t, records=reserve)

        self.on = on = gp.Variable(m, "on", type="binary", domain=[g, t])
        self.start = start = gp.Variable(m, "start", type="positive", domain=[g, t])
        stop = gp.Variable(m, "stop", type="positive", domain=[g, t])
        self.p = p = gp.Variable(m, "p", type="positive", domain=[g, t], description="output (MW)")
        start.up[g, t], stop.up[g, t], p.up[g, t] = 1, 1, pmax[g]
        self.short = {
            name: gp.Variable(m, f"short_{name}", type="positive", domain=t)
            for name in ("balance", "excess", "reserve", "inertia")
        }
        for slack in self.short.values():
            slack.up[t] = 0

        output_lo = gp.Equation(m, "output_lo", domain=[g, t])
        output_lo[g, t] = p[g, t] >= data["pmin"][g] * on[g, t]
        output_up = gp.Equation(m, "output_up", domain=[g, t])
        output_up[g, t] = p[g, t] <= pmax[g] * on[g, t]
        balance = gp.Equation(m, "balance", domain=t)
        balance[t] = gp.Sum(g, p[g, t]) + self.short["balance"][t] - self.short["excess"][t] == demand[t]
        spinning = gp.Equation(m, "spinning_reserve", domain=t)
        spinning[t] = gp.Sum(g, pmax[g] * on[g, t] - p[g, t]) + self.short["reserve"][t] >= reserve[t]
        inertia = gp.Equation(m, "inertia", domain=t)
        inertia[t] = gp.Sum(g, on[g, t]) + self.short["inertia"][t] >= MIN_ONLINE
        on_before = on[g, t.lag(1)] + data["on0"][g].where[t.first]
        switch = gp.Equation(m, "switch", domain=[g, t])
        switch[g, t] = start[g, t] - stop[g, t] == on[g, t] - on_before
        p_before = p[g, t.lag(1)] + data["p0"][g].where[t.first]
        ramp_up = gp.Equation(m, "ramp_up", domain=[g, t])
        ramp_up[g, t] = p[g, t] - p_before <= data["ramp"][g] + pmax[g] * start[g, t]
        ramp_down = gp.Equation(m, "ramp_down", domain=[g, t])
        ramp_down[g, t] = p_before - p[g, t] <= data["ramp"][g] + pmax[g] * stop[g, t]
        min_up = gp.Equation(m, "min_up", domain=[g, t])
        window = (s.ord <= t.ord) & (s.ord > t.ord - data["minup"][g])
        min_up[g, t] = gp.Sum(s.where[window], start[g, s]) <= on[g, t]
        min_down = gp.Equation(m, "min_down", domain=[g, t])
        window = (s.ord <= t.ord) & (s.ord > t.ord - data["mindn"][g])
        min_down[g, t] = gp.Sum(s.where[window], stop[g, s]) <= 1 - on[g, t]
        self.balance, self.spinning = balance, spinning
        self.equations = m.getEquations()

        running = HOURS_PER_PERIOD * (data["fuel"][g] * p[g, t] + data["noload"][g] * on[g, t])
        self.cost = gp.Sum([g, t], running + data["startcost"][g] * start[g, t])
        self.emissions = gp.Sum([g, t], HOURS_PER_PERIOD * data["emis"][g] * p[g, t])
        self.starts = gp.Sum([g, t], start[g, t])

    def optimize(self, name, objective, extra=(), sense="min"):
        """Solve to optimality and return the objective value, or None if the model is infeasible."""
        model = gp.Model(
            self.m, name, equations=[*self.equations, *extra], problem="MIP", sense=sense, objective=objective
        )
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=300))
        if model.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.IntegerInfeasible):
            return None
        assert model.status == gp.ModelStatus.OptimalGlobal
        return model.objective_value

    def commitment(self):
        """On/off string of each unit."""
        on = self.on.toDict()
        return {g: "".join(str(round(on.get((g, t), 0))) for t in self.periods) for g in self.units}
