"""Data and pattern model shared by the roll cutting examples."""

import gamspy as gp

ROLL_WIDTH = 64.5
ORDERS = {18.76: 10, 17.46: 33, 7.56: 40, 6.77: 10}  # rolls ordered, by width


def solve_cutting(patterns, overrun, relax=False):
    """Minimise the raw rolls cut with the given patterns (tuples of counts in the order of ORDERS)."""
    m = gp.Container()
    p = gp.Set(m, "p", records=range(1, len(patterns) + 1), description="patterns")
    w = gp.Set(m, "w", records=list(ORDERS), description="finished widths")
    order = gp.Parameter(m, "order", domain=w, records=list(ORDERS.items()))
    rolls = gp.Parameter(
        m,
        "rolls",
        domain=[w, p],
        records=[(width, n, count) for n, pat in enumerate(patterns, 1) for width, count in zip(ORDERS, pat)],
    )
    cut = gp.Variable(m, "cut", type="integer", domain=p, description="raw rolls cut with each pattern")

    finished_min = gp.Equation(m, "finished_min", domain=w)
    finished_min[w] = gp.Sum(p, rolls[w, p] * cut[p]) >= order[w]
    finished_max = gp.Equation(m, "finished_max", domain=w)
    finished_max[w] = gp.Sum(p, rolls[w, p] * cut[p]) <= order[w] + overrun

    model = gp.Model(
        m,
        "cutting",
        equations=m.getEquations(),
        problem="RMIP" if relax else "MIP",
        sense="min",
        objective=gp.Sum(p, cut[p]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    low, high = finished_min.toDict("marginal"), finished_max.toDict("marginal")
    return model.objective_value, cut.toDict(), {k: low[k] + high[k] for k in low}
