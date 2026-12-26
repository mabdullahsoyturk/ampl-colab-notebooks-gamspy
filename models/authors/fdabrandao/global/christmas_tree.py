"""Ornaments on the waves of a Christmas tree (authors/fdabrandao/global/christmas_tree.ipynb).

Maximise the smallest distance between neighbouring ornaments on a sine curve inside the tree. The minimum and the
square root are replaced by d^2 <= dx^2 + dy^2; the nonconvex NLP is solved to global optimality.
"""

import math

import gamspy as gp
import gamspy.math as gpm
import numpy as np

HEIGHT = 20
WIDTH = 0.4 * HEIGHT
TREE_SLOPE = HEIGHT / (WIDTH / 2)
SINE_SLOPE = 0.7
LEVELS = 5


def ornaments(level, offset):
    """Number of ornaments, from the length of the wave inside the tree as in the notebook."""
    if level == LEVELS - 1:
        return 2
    x = np.linspace(0, WIDTH, 1000)
    wave = np.sin(x) + SINE_SLOPE * x + offset
    inside = x[(wave < TREE_SLOPE * x) & (wave < TREE_SLOPE * (WIDTH - x))]
    return min(max(3, round(2 * (inside.max() - inside.min()) / (2 * math.pi))), 10)


def place(n, offset):
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"o{k}" for k in range(1, n + 1)], description="ornaments")
    x = gp.Variable(m, "x", type="positive", domain=i)
    x.up[i] = WIDTH
    y = gp.Variable(m, "y", domain=i)
    y.lo[i], y.up[i] = 0, HEIGHT
    d = gp.Variable(m, "d", type="positive", description="smallest distance")
    d.up[...] = WIDTH + HEIGHT
    wave = gp.Equation(m, "wave", domain=i)
    wave[i] = y[i] == gpm.sin(x[i]) + SINE_SLOPE * x[i] + offset
    left = gp.Equation(m, "left", domain=i)
    left[i] = y[i] <= TREE_SLOPE * x[i]
    right = gp.Equation(m, "right", domain=i)
    right[i] = y[i] <= TREE_SLOPE * (WIDTH - x[i])
    order = gp.Equation(m, "order", domain=i)
    order[i].where[~i.first] = x[i] >= x[i.lag(1)]
    distance = gp.Equation(m, "distance", domain=i)
    distance[i].where[~i.first] = gpm.sqr(d) <= gpm.sqr(x[i] - x[i.lag(1)]) + gpm.sqr(y[i] - y[i.lag(1)])
    model = gp.Model(m, "tree", equations=m.getEquations(), problem="NLP", sense="max", objective=d)
    model.solve(solver="SCIP", options=gp.Options(relative_optimality_gap=1e-7, time_limit=60))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    offsets = [level * HEIGHT / (LEVELS + 1) for level in range(LEVELS)]
    counts = [ornaments(level, offset) for level, offset in enumerate(offsets)]
    return {
        "three_ornaments": place(3, 0),
        "ornaments": counts,
        "distance": [place(n, offset) for n, offset in zip(counts, offsets)],
    }


if __name__ == "__main__":
    print(solve())
