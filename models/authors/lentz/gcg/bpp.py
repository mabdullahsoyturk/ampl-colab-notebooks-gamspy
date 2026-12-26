"""Bin packing with 50 items (authors/lentz/gcg/bpp.ipynb).

Upstream hands the Dantzig-Wolfe structure of the compact model to GCG through
suffixes: the allocation constraints form the master problem and every bin is a
knapsack subproblem. GCG is not a GAMS solver, so that decomposition is written
out here. Column generation gives the bound of the master problem (the bins are
identical, one subproblem is enough) and stops when the rounded bound is known.
The compact model is then solved with it as a lower limit on the number of bins. Without the bound the
symmetric compact model takes general solvers a long time, as upstream shows.
"""

import math

import gamspy as gp

CAPACITY = 120
WEIGHTS = [100, 99, 98, 96, 94, 90, 89, 88, 88, 86, 84, 81, 81, 80, 79, 79, 78, 76, 72, 72, 72, 68, 68, 65, 63]
WEIGHTS += [63, 63, 62, 62, 57, 57, 55, 48, 48, 47, 45, 44, 44, 41, 39, 36, 33, 31, 30, 28, 26, 25, 24, 22, 20]
ITEMS = range(1, len(WEIGHTS) + 1)


def next_fit():
    """Simple packing that provides the first columns."""
    bins, room = [[]], CAPACITY
    for item, weight in zip(ITEMS, WEIGHTS):
        if weight > room:
            bins.append([])
            room = CAPACITY
        bins[-1].append(item)
        room -= weight
    return bins


def master_bound(max_patterns=1000):
    m = gp.Container()
    i = gp.Set(m, "i", records=ITEMS, description="items")
    p = gp.Set(m, "p", records=range(1, max_patterns + 1), description="packing patterns")
    first = next_fit()
    active = gp.Set(m, "active", domain=p, records=range(1, len(first) + 1))
    w = gp.Parameter(m, "w", domain=i, records=list(zip(ITEMS, WEIGHTS)))
    a = gp.Parameter(m, "a", domain=[i, p], records=[(k, n, 1) for n, items in enumerate(first, 1) for k in items])
    price = gp.Parameter(m, "price", domain=i, description="dual value of an item")

    use = gp.Variable(m, "use", type="positive", domain=p)
    cover = gp.Equation(m, "cover", domain=i)
    cover[i] = gp.Sum(active[p], a[i, p] * use[p]) >= 1
    master = gp.Model(m, "master", equations=[cover], problem="LP", sense="min", objective=gp.Sum(active[p], use[p]))

    take = gp.Variable(m, "take", type="binary", domain=i)
    fits = gp.Equation(m, "fits")
    fits[...] = gp.Sum(i, w[i] * take[i]) <= CAPACITY
    pricing = gp.Model(
        m, "pricing", equations=[fits], problem="MIP", sense="max", objective=gp.Sum(i, price[i] * take[i])
    )

    for pattern in range(len(first) + 1, max_patterns + 1):
        master.solve()
        assert master.status == gp.ModelStatus.OptimalGlobal
        price[i] = cover.m[i]
        pricing.solve(options=gp.Options(relative_optimality_gap=0))
        assert pricing.status == gp.ModelStatus.OptimalGlobal
        # Dividing by the largest value of a pattern makes the duals feasible (Farley's bound).
        bound = master.objective_value / max(pricing.objective_value, 1)
        if math.ceil(bound - 1e-6) == math.ceil(master.objective_value - 1e-6):
            return math.ceil(bound - 1e-6)
        active[str(pattern)] = True
        a[i, str(pattern)] = gp.math.Round(take.l[i])
    raise RuntimeError("column generation did not converge")


def solve():
    bound = master_bound()
    m = gp.Container()
    n_bins = math.ceil(len(WEIGHTS) / (CAPACITY // max(WEIGHTS)))
    i = gp.Set(m, "i", records=ITEMS, description="items")
    j = gp.Set(m, "j", records=range(1, n_bins + 1), description="bins")
    w = gp.Parameter(m, "w", domain=i, records=list(zip(ITEMS, WEIGHTS)), description="weight")
    x = gp.Variable(m, "x", type="binary", domain=[i, j], description="item is in bin")
    y = gp.Variable(m, "y", type="binary", domain=j, description="bin is used")

    capacity = gp.Equation(m, "capacity", domain=j)
    capacity[j] = gp.Sum(i, w[i] * x[i, j]) <= CAPACITY * y[j]
    allocate = gp.Equation(m, "allocate", domain=i)
    allocate[i] = gp.Sum(j, x[i, j]) >= 1
    at_least = gp.Equation(m, "at_least", description="bound from the decomposition")
    at_least[...] = gp.Sum(j, y[j]) >= bound

    packing = gp.Model(
        m, "packing", equations=[capacity, allocate, at_least], problem="MIP", sense="min", objective=gp.Sum(j, y[j])
    )
    packing.solve(options=gp.Options(relative_optimality_gap=0))
    assert packing.status == gp.ModelStatus.OptimalGlobal
    return {"objective": packing.objective_value, "master_bound": bound}


if __name__ == "__main__":
    print(solve())
