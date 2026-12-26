"""Optimal power flow of the MATPOWER case9 in three forms (authors/marcos-dv/energy/ampl_power.ipynb).

The notebook calls the package amplpower, whose AMPL file opf.mod holds the
models: DC approximation, AC in rectangular and AC in polar coordinates.
All branches of case9 are on, without tap changers and phase shifters.
"""

import math

import gamspy as gp

BASE = 100  # MVA
LOAD = {5: (90, 30), 7: (100, 35), 9: (125, 50)}
GENERATOR = {  # real power bounds, cost coefficients; reactive power is within -300 and 300
    1: (10, 250, 0.11, 5, 150),
    2: (10, 300, 0.085, 1.2, 600),
    3: (10, 270, 0.1225, 1, 335),
}
BRANCH = [  # from, to, resistance, reactance, charging susceptance, rating
    (1, 4, 0, 0.0576, 0, 250),
    (4, 5, 0.017, 0.092, 0.158, 250),
    (5, 6, 0.039, 0.17, 0.358, 150),
    (3, 6, 0, 0.0586, 0, 300),
    (6, 7, 0.0119, 0.1008, 0.209, 150),
    (7, 8, 0.0085, 0.072, 0.149, 250),
    (8, 2, 0, 0.0625, 0, 250),
    (8, 9, 0.032, 0.161, 0.306, 250),
    (9, 4, 0.01, 0.085, 0.176, 250),
]


class Case:
    """Data and the equations that the three models share."""

    def __init__(self):
        self.m = m = gp.Container()
        self.n = n = gp.Set(m, "n", records=range(1, 10), description="buses")
        self.k = k = gp.Alias(m, "k", n)
        self.a = a = gp.Set(m, "a", domain=[n, k], records=[row[:2] for row in BRANCH], description="branches")
        self.g = g = gp.Set(m, "g", domain=n, records=list(GENERATOR), description="buses with a generator")
        self.p_load, self.q_load = (
            gp.Parameter(m, name, domain=n, records=[(b, v[c] / BASE) for b, v in LOAD.items()])
            for c, name in enumerate(["p_load", "q_load"])
        )
        r, self.x, self.b_shunt, self.rate = (
            gp.Parameter(m, name, domain=[n, k], records=[(*row[:2], row[2 + c]) for row in BRANCH])
            for c, name in enumerate(["r", "x", "b_shunt", "rate"])
        )
        self.rate[a] = self.rate[a] / BASE
        self.g_series, self.b_series = gp.Parameter(m, "gs", domain=[n, k]), gp.Parameter(m, "bs", domain=[n, k])
        self.g_series[a[n, k]] = r[n, k] / (gp.math.sqr(r[n, k]) + gp.math.sqr(self.x[n, k]))
        self.b_series[a[n, k]] = -self.x[n, k] / (gp.math.sqr(r[n, k]) + gp.math.sqr(self.x[n, k]))

        p_min, p_max, c2, c1, c0 = (
            gp.Parameter(m, name, domain=n, records=[(b, row[c]) for b, row in GENERATOR.items()])
            for c, name in enumerate(["p_min", "p_max", "c2", "c1", "c0"])
        )
        self.p, self.q = gp.Variable(m, "p", domain=n), gp.Variable(m, "q", domain=n)
        self.p.lo[g], self.p.up[g], self.q.lo[g], self.q.up[g] = p_min[g] / BASE, p_max[g] / BASE, -3, 3
        self.cost = gp.Sum(g, c2[g] * gp.math.sqr(BASE * self.p[g]) + c1[g] * BASE * self.p[g] + c0[g])
        self.p_from, self.p_to, self.q_from, self.q_to = (
            gp.Variable(m, name, domain=[n, k]) for name in ("p_from", "p_to", "q_from", "q_to")
        )

        self.p_balance = gp.Equation(m, "p_balance", domain=n)
        self.p_balance[n] = self.p[n].where[g[n]] - self.p_load[n] == self._outflow(self.p_from, self.p_to)
        self.q_balance = gp.Equation(m, "q_balance", domain=n)
        self.q_balance[n] = self.q[n].where[g[n]] - self.q_load[n] == self._outflow(self.q_from, self.q_to)

    def _outflow(self, at_from, at_to):
        n, k, a = self.n, self.k, self.a
        return gp.Sum(a[n, k], at_from[n, k]) + gp.Sum(a[k, n], at_to[k, n])

    def solve(self, name, equations, problem):
        model = gp.Model(self.m, name, equations=equations, problem=problem, sense="min", objective=self.cost)
        model.solve(solver="IPOPT")
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal), model.status
        return {"objective": model.objective_value, "generation": {k: BASE * v for k, v in self.p.toDict().items()}}

    def ac_flows(self, square, cosine, sine):
        """Flows at both ends of a branch; cosine and sine are v[n] v[k] cos and sin of the angle difference."""
        n, k, a, g, b, shunt = self.n, self.k, self.a, self.g_series, self.b_series, self.b_shunt
        definitions = {
            "p_from": (self.p_from, g[n, k] * square(n) - g[n, k] * cosine(n, k) - b[n, k] * sine(n, k)),
            "p_to": (self.p_to, g[n, k] * square(k) - g[n, k] * cosine(n, k) + b[n, k] * sine(n, k)),
            "q_from": (
                self.q_from,
                -(b[n, k] + shunt[n, k] / 2) * square(n) + b[n, k] * cosine(n, k) - g[n, k] * sine(n, k),
            ),
            "q_to": (
                self.q_to,
                -(b[n, k] + shunt[n, k] / 2) * square(k) + b[n, k] * cosine(n, k) + g[n, k] * sine(n, k),
            ),
        }
        equations = [self.p_balance, self.q_balance]
        for name, (variable, flow) in definitions.items():
            equations.append(gp.Equation(self.m, f"def_{name}", domain=[n, k]))
            equations[-1][a[n, k]] = variable[n, k] == flow
        for end, p, q in (("from", self.p_from, self.q_from), ("to", self.p_to, self.q_to)):
            equations.append(gp.Equation(self.m, f"limit_{end}", domain=[n, k]))
            equations[-1][a[n, k]] = gp.math.sqr(p[n, k]) + gp.math.sqr(q[n, k]) <= gp.math.sqr(self.rate[n, k])
        return equations


def dc():
    case = Case()
    m, n, k, a = case.m, case.n, case.k, case.a
    angle = gp.Variable(m, "angle", domain=n)
    angle.fx["1"] = 0
    case.p_from.lo[a], case.p_from.up[a] = -case.rate[a], case.rate[a]
    flow = gp.Equation(m, "flow", domain=[n, k])
    flow[a[n, k]] = case.p_from[n, k] == (angle[n] - angle[k]) / case.x[n, k]
    back = gp.Equation(m, "back", domain=[n, k])
    back[a[n, k]] = case.p_to[n, k] == -case.p_from[n, k]
    return case.solve("dc", [case.p_balance, flow, back], "QCP")


def ac_rectangular():
    case = Case()
    m, n, k, a = case.m, case.n, case.k, case.a
    re, im = gp.Variable(m, "re", domain=n), gp.Variable(m, "im", domain=n)
    re.l[n] = 1
    im.fx["1"] = 0
    square = gp.Variable(m, "square", domain=n, description="squared voltage magnitude")
    square.lo[n], square.up[n], square.l[n] = 0.9**2, 1.1**2, 1
    cosine, sine = gp.Variable(m, "cosine", domain=[n, k]), gp.Variable(m, "sine", domain=[n, k])
    def_square = gp.Equation(m, "def_square", domain=n)
    def_square[n] = square[n] == gp.math.sqr(re[n]) + gp.math.sqr(im[n])
    def_cosine = gp.Equation(m, "def_cosine", domain=[n, k])
    def_cosine[a[n, k]] = cosine[n, k] == re[n] * re[k] + im[n] * im[k]
    def_sine = gp.Equation(m, "def_sine", domain=[n, k])
    def_sine[a[n, k]] = sine[n, k] == im[n] * re[k] - re[n] * im[k]
    jabr = gp.Equation(m, "jabr", domain=[n, k], description="redundant cone, used by the package")
    jabr[a[n, k]] = gp.math.sqr(cosine[n, k]) + gp.math.sqr(sine[n, k]) <= square[n] * square[k]
    flows = case.ac_flows(lambda i: square[i], lambda i, j: cosine[i, j], lambda i, j: sine[i, j])
    return case.solve("rectangular", [*flows, def_square, def_cosine, def_sine, jabr], "NLP")


def ac_polar():
    case = Case()
    m, n = case.m, case.n
    v, angle = gp.Variable(m, "v", domain=n), gp.Variable(m, "angle", domain=n)
    v.lo[n], v.up[n], v.l[n] = 0.9, 1.1, 1
    angle.lo[n], angle.up[n], angle.fx["1"] = -math.pi, math.pi, 0
    flows = case.ac_flows(
        lambda i: gp.math.sqr(v[i]),
        lambda i, j: v[i] * v[j] * gp.math.cos(angle[i] - angle[j]),
        lambda i, j: v[i] * v[j] * gp.math.sin(angle[i] - angle[j]),
    )
    return case.solve("polar", flows, "NLP")


def solve():
    return {"dc": dc(), "ac_rectangular": ac_rectangular(), "ac_polar": ac_polar()}


if __name__ == "__main__":
    print(solve())
