"""Largest small polygon in polar and cartesian coordinates (authors/marcos-dv/geometry/largest_small_polygon.ipynb).

Both nonconvex NLPs are solved from the starting points of the notebook for 10,
11 and 12 sides, each with the area of the previous polygon as a lower bound.
The results are local optima. For 11 sides the regular polygon is known to be
optimal.
"""

import math

import gamspy as gp


def polar(n, area_lb):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, n + 1), description="vertices")
    j = gp.Alias(m, "j", i)
    r = gp.Variable(m, "r", type="positive", domain=i, description="distance to the first vertex")
    t = gp.Variable(m, "t", type="positive", domain=i, description="polar angle")
    area = gp.Variable(m, "area")
    r.up[i] = 1
    t.up[i] = math.pi
    r.l[i] = 4 * gp.Ord(i) * (n + 1 - gp.Ord(i)) / (n + 1) ** 2
    t.l[i] = math.pi * gp.Ord(i) / n
    r.fx["1"] = 0
    t.fx["1"] = 0
    area.lo = area_lb

    diameter = gp.Equation(m, "diameter", domain=[i, j])
    diameter[i, j].where[gp.Ord(j) > gp.Ord(i)] = (
        gp.math.sqr(r[i]) + gp.math.sqr(r[j]) - 2 * r[i] * r[j] * gp.math.cos(t[j] - t[i]) <= 1
    )
    order = gp.Equation(m, "order", domain=i)
    order[i].where[gp.Ord(i) > 1] = t[i] >= t[i.lag(1)]
    surface = gp.Equation(m, "surface")
    surface[...] = area == 0.5 * gp.Sum(i.where[gp.Ord(i) < n], r[i.lead(1)] * r[i] * gp.math.sin(t[i.lead(1)] - t[i]))
    return gp.Model(m, "polar", equations=[diameter, order, surface], problem="NLP", sense="max", objective=area)


def cartesian(n, area_lb):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, n + 1), description="vertices")
    j = gp.Alias(m, "j", i)
    x = gp.Variable(m, "x", domain=i)
    y = gp.Variable(m, "y", type="positive", domain=i)
    u = gp.Variable(m, "u", type="positive", domain=i, description="area of the triangle at vertex i")
    area = gp.Variable(m, "area")
    x.lo[i] = -1
    x.up[i] = 1
    y.up[i] = 1
    x.l[i] = 1.5 * (n - gp.Ord(i)) / (n + 1) - 0.5
    y.l[i] = 4 * gp.Ord(i) * (n + 1 - gp.Ord(i)) / (n + 1) ** 2
    x.fx["1"] = 0
    y.fx["1"] = 0
    area.lo = area_lb
    inner = gp.Set(m, "inner", domain=i, description="vertices 2..n-1")
    inner[i] = (gp.Ord(i) > 1) & (gp.Ord(i) < n)

    diameter = gp.Equation(m, "diameter", domain=[i, j])
    diameter[i, j].where[gp.Ord(j) > gp.Ord(i)] = gp.math.sqr(x[i] - x[j]) + gp.math.sqr(y[i] - y[j]) <= 1
    orientation = gp.Equation(m, "orientation", domain=i)
    orientation[inner[i]] = x[i] * y[i.lead(1)] - y[i] * x[i.lead(1)] >= 2 * u[i]
    surface = gp.Equation(m, "surface")
    surface[...] = area == gp.Sum(inner, u[inner])
    return gp.Model(
        m, "cartesian", equations=[diameter, orientation, surface], problem="NLP", sense="max", objective=area
    )


def solve(solver="KNITRO"):
    result = {}
    for name, build in (("polar", polar), ("cartesian", cartesian)):
        previous = 0
        result[name] = {}
        for sides in (10, 11, 12):
            model = build(sides, previous)
            model.solve(solver=solver)
            assert model.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal)
            previous = result[name][str(sides)] = model.objective_value
    return result


if __name__ == "__main__":
    print(solve())
