"""Network, admittance matrix and power injections shared by the optimal power flow models.

Five buses, from the introduction by Frank and Rebennack.
"""

import math

import gamspy as gp

BUS = {  # real and reactive load, shunt conductance and susceptance, voltage bounds
    1: (0.0, 0.0, 0.0, 0.0, 1.0, 1.0),
    2: (0.0, 0.0, 0.0, 0.3, 0.95, 1.05),
    3: (0.0, 0.0, 0.05, 0.0, 0.95, 1.05),
    4: (0.9, 0.4, 0.0, 0.0, 0.95, 1.05),
    5: (0.239, 0.129, 0.0, 0.0, 0.95, 1.05),
}
BRANCH = [  # from, to, resistance, reactance, shunt conductance and susceptance, voltage ratio, phase angle (degrees)
    (1, 2, 0.0, 0.3, 0.0, 0.0, 1.0, 0.0),
    (1, 3, 0.023, 0.145, 0.0, 0.04, 1.0, 0.0),
    (2, 4, 0.006, 0.032, 0.0, 0.01, 1.0, 0.0),
    (3, 4, 0.02, 0.26, 0.0, 0.0, 1.0, -3.0),
    (3, 5, 0.0, 0.32, 0.0, 0.0, 0.98, 0.0),
    (4, 5, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0),
]
GENERATOR = {  # bounds of real and reactive generation, linear and quadratic cost
    1: (-math.inf, math.inf, -math.inf, math.inf, 0.35, 0.0),
    3: (0.10, 0.40, -0.20, 0.30, 0.20, 0.40),
    4: (0.05, 0.40, -0.20, 0.20, 0.30, 0.50),
}


class Network:
    """Container with the data of the network."""

    def __init__(self, resistance=True):
        self.m = m = gp.Container()
        self.i = i = gp.Set(m, "i", records=list(BUS), description="buses")
        self.k = k = gp.Alias(m, "k", i)
        self.e = e = gp.Set(m, "e", records=[f"b{n}" for n in range(1, len(BRANCH) + 1)], description="branches")
        self.ends = gp.Set(m, "ends", domain=[e, i, k], records=[(b, *row[:2]) for b, row in zip(e.toList(), BRANCH)])
        self.p_load, self.q_load, self.g_bus, self.b_bus, self.v_min, self.v_max = self._table(
            i, ["p_load", "q_load", "g_bus", "b_bus", "v_min", "v_max"], BUS
        )
        r, x, self.g_shunt, self.b_shunt, self.ratio, self.angle = self._table(
            e, ["r", "x", "g_shunt", "b_shunt", "ratio", "angle"], {b: v[2:] for b, v in zip(e.toList(), BRANCH)}
        )
        self.angle[e] = self.angle[e] * math.pi / 180
        if not resistance:
            r[e] = 0
        self.g_series = gp.Parameter(m, "g_series", domain=e, description="conductance")
        self.g_series[e] = r[e] / (gp.math.sqr(r[e]) + gp.math.sqr(x[e]))
        self.b_series = gp.Parameter(m, "b_series", domain=e, description="susceptance")
        self.b_series[e] = -x[e] / (gp.math.sqr(r[e]) + gp.math.sqr(x[e]))
        self.linked = gp.Set(m, "linked", domain=[i, k], description="different buses with a branch in between")
        self.linked[i, k] = gp.Sum(e.where[self.ends[e, i, k] | self.ends[e, k, i]], 1)

    def _table(self, index, names, rows):
        return [
            gp.Parameter(self.m, name, domain=index, records=[(key, row[n]) for key, row in rows.items()])
            for n, name in enumerate(names)
        ]

    def diagonal(self, i, ratio):
        """Real and imaginary part of the admittance matrix at (i, i)."""
        e, k, ends = self.e, self.k, self.ends
        return tuple(
            bus[i]
            + gp.Sum(ends[e, i, k], (series[e] + shunt[e] / 2) / gp.math.sqr(ratio[e]))
            + gp.Sum(ends[e, k, i], series[e] + shunt[e] / 2)
            for bus, series, shunt in (
                (self.g_bus, self.g_series, self.g_shunt),
                (self.b_bus, self.b_series, self.b_shunt),
            )
        )

    def off_diagonal(self, i, k, ratio, angle):
        """Real and imaginary part of the admittance matrix at (i, k)."""
        e, ends, g, b = self.e, self.ends, self.g_series, self.b_series
        sin, cos = gp.math.sin, gp.math.cos
        real = -gp.Sum(e.where[ends[e, i, k]], (g[e] * cos(angle[e]) - b[e] * sin(angle[e])) / ratio[e]) - gp.Sum(
            e.where[ends[e, k, i]], (g[e] * cos(angle[e]) + b[e] * sin(angle[e])) / ratio[e]
        )
        imaginary = -gp.Sum(e.where[ends[e, i, k]], (g[e] * sin(angle[e]) + b[e] * cos(angle[e])) / ratio[e]) - gp.Sum(
            e.where[ends[e, k, i]], (-g[e] * sin(angle[e]) + b[e] * cos(angle[e])) / ratio[e]
        )
        return real, imaginary

    def admittance(self):
        """The admittance matrix G + jB for fixed transformers."""
        i, k, m = self.i, self.k, self.m
        matrix = gp.Parameter(m, "G", domain=[i, k]), gp.Parameter(m, "B", domain=[i, k])
        for part, on, off in zip(matrix, self.diagonal(i, self.ratio), self.off_diagonal(i, k, self.ratio, self.angle)):
            part[i, k].where[self.linked[i, k]] = off
            part[i, i] = on
        return matrix

    def injections(self, G, B, v, delta):
        """Real and reactive power that flows from bus i into the network."""
        i, k = self.i, self.k
        near = k.where[self.linked[i, k]]
        sin, cos = gp.math.sin, gp.math.cos
        real = v[i] * (
            v[i] * G[i, i]
            + gp.Sum(near, v[k] * (G[i, k] * cos(delta[i] - delta[k]) + B[i, k] * sin(delta[i] - delta[k])))
        )
        reactive = v[i] * (
            -v[i] * B[i, i]
            + gp.Sum(near, v[k] * (G[i, k] * sin(delta[i] - delta[k]) - B[i, k] * cos(delta[i] - delta[k])))
        )
        return real, reactive

    def voltages(self):
        """Voltage magnitude and angle, fixed to 1 and 0 at the slack bus 1."""
        i = self.i
        v = gp.Variable(self.m, "v", domain=i)
        v.lo[i], v.up[i], v.l[i] = self.v_min[i], self.v_max[i], 1
        delta = gp.Variable(self.m, "delta", domain=i)
        delta.lo[i], delta.up[i] = -math.pi, math.pi
        v.fx["1"], delta.fx["1"] = 1, 0
        return v, delta

    def generation(self):
        """Real and reactive generation with bounds, set of generators and cost."""
        m, i = self.m, self.i
        g = gp.Set(m, "gen", domain=i, records=list(GENERATOR), description="buses with a generator")
        p_min, p_max, q_min, q_max, linear, quadratic = self._table(
            i, ["p_min", "p_max", "q_min", "q_max", "linear", "quadratic"], GENERATOR
        )
        p, q = gp.Variable(m, "p", domain=i), gp.Variable(m, "q", domain=i)
        p.lo[g], p.up[g], q.lo[g], q.up[g] = p_min[g], p_max[g], q_min[g], q_max[g]
        return g, p, q, gp.Sum(g, linear[g] * p[g] + quadratic[g] * gp.math.sqr(p[g]))


def degrees(variable):
    return {k: math.degrees(v) for k, v in variable.toDict().items()}
