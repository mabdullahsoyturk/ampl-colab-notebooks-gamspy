"""Best price on a demand curve, three formulations (authors/mikhail/Demand_elasticity/demand_elasticity.ipynb).

node: one point of the curve is selected. step: a price step and the quantity
(an integer below the next demand level). piecewise: as step, but the profit of
a step is AMPL's piecewise-linear term with two slopes; it is not concave
everywhere, so a binary variable makes the first piece fill first. The last run
uses the curve interpolated at every integer demand.
"""

import gamspy as gp
import numpy as np

CURVE = [(1, 10), (3, 7), (5, 5), (7, 4), (9, 3.8), (11, 4), (13, 3), (15, 1), (17, 0.5), (19, 0)]
UNIT_COST = 2


def _solve(model):
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def _data(curve):
    m = gp.Container()
    n = gp.Set(m, "n", records=[f"n{k}" for k in range(1, len(curve) + 1)], description="points of the curve")
    demand = gp.Parameter(m, "demand", domain=n, records=[(f"n{k}", d) for k, (d, _) in enumerate(curve, 1)])
    margin = gp.Parameter(
        m, "margin", domain=n, records=[(f"n{k}", p - UNIT_COST) for k, (_, p) in enumerate(curve, 1)]
    )
    return m, n, demand, margin


def node():
    m, n, demand, margin = _data(CURVE)
    select = gp.Variable(m, "select", type="binary", domain=n)
    one = gp.Equation(m, "one")
    one[...] = gp.Sum(n, select[n]) == 1
    profit = gp.Sum(n, demand[n] * margin[n] * select[n])
    model = gp.Model(m, "point", equations=[one], problem="MIP", sense="max", objective=profit)
    objective = _solve(model)
    return {
        "objective": objective,
        "demand": sum(row[1] * select.toDict()[row[0]] for row in demand.records.itertuples(index=False)),
    }


def step(curve=CURVE, piecewise=False):
    m, n, demand, margin = _data(curve)
    i = gp.Set(m, "i", domain=n, records=n.toList()[:-1], description="steps")
    select = gp.Variable(m, "select", type="binary", domain=n)
    first = gp.Variable(m, "first", type="integer", domain=n, description="quantity up to the demand of the step")
    beyond = gp.Variable(m, "beyond", type="integer", domain=n, description="quantity above it")
    full = gp.Variable(m, "full", type="binary", domain=n, description="1 if the first piece is full")
    # without an upper bound for the last step in the AMPL model; more than the largest demand never pays off
    first.up[n] = demand[n] if piecewise else curve[-1][0]
    beyond.up[n] = curve[-1][0] if piecewise else 0

    one = gp.Equation(m, "one")
    one[...] = gp.Sum(i[n], select[n]) == 1
    upper = gp.Equation(m, "upper", domain=n)
    upper[i[n]].where[gp.Ord(n) < gp.Card(n) - 1] = first[n] + beyond[n] <= (demand[n.lead(1)] - 0.0001) * select[n]
    fill = gp.Equation(m, "fill", domain=n)
    order = gp.Equation(m, "order", domain=n)
    equations = [one, upper]
    if piecewise:
        fill[i[n]] = first[n] >= demand[n] * full[n]
        order[i[n]] = beyond[n] <= curve[-1][0] * full[n]
        equations += [fill, order]
    profit = gp.Sum(i[n], margin[n] * first[n] + margin[n.lead(1)] * beyond[n])
    model = gp.Model(m, "steps", equations=equations, problem="MIP", sense="max", objective=profit)
    return {"objective": _solve(model)}


def solve():
    demands, prices = zip(*CURVE)
    points = np.arange(demands[0], demands[-1] + 1)
    curve = [(int(d), float(p)) for d, p in zip(points, np.interp(points, demands, prices))]
    return {
        "node": node(),
        "step": step(),
        "piecewise": step(piecewise=True),
        "piecewise_interpolated": step(curve, piecewise=True),
    }


if __name__ == "__main__":
    print(solve())
