"""Newsvendor with sampled demand and five risk measures (authors/nfbvs/newsvendor/newsvendor.ipynb).

The demand is drawn as in the notebook, with Python's random module and seed
100. The LPs use the 10000 samples of the notebook. The value-at-risk MIP is
hopeless at that size (the notebook stops at a gap of 1051 %), so all five
models are also solved for the first 200 samples.
"""

import random

import gamspy as gp

COST, RETAIL, RECOVER = 2, 15, -3
ALPHA, BETA = 0.75, 0.5


def solve_samples(demand, names):
    maxrev = max(demand) * (RETAIL - COST)
    minrev = max(demand) * (RECOVER - COST) + min(demand) * RETAIL
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"i{n}" for n in range(1, len(demand) + 1)], description="samples")
    d = gp.Parameter(m, "d", domain=i, records=list(zip(i.toList(), demand)), description="demand")

    order = gp.Variable(m, "order", type="positive")
    sales = gp.Variable(m, "sales", type="positive", domain=i)
    sales.up[i] = d[i]
    scrap = gp.Variable(m, "scrap", type="positive", domain=i)
    profit = gp.Variable(m, "profit", domain=i)
    profit.lo[i], profit.up[i] = minrev, maxrev
    sample_profit = gp.Equation(m, "sample_profit", domain=i)
    sample_profit[i] = profit[i] == -COST * order + RETAIL * sales[i] + RECOVER * scrap[i]
    sample_sales = gp.Equation(m, "sample_sales", domain=i)
    sample_sales[i] = sales[i] + scrap[i] == order
    common = [sample_profit, sample_sales]
    average = gp.Sum(i, profit[i]) / gp.Card(i)

    worst = gp.Variable(m, "worst")
    worst.lo, worst.up = minrev, maxrev
    worst_case = gp.Equation(m, "worst_case", domain=i)
    worst_case[i] = worst <= profit[i]

    ignored = gp.Variable(m, "ignored", type="binary", domain=i, description="sample is in the worst tail")
    percentile = gp.Equation(m, "percentile", domain=i)
    percentile[i] = worst - (maxrev - minrev) * ignored[i] <= profit[i]
    tail_size = gp.Equation(m, "tail_size")
    tail_size[...] = gp.Sum(i, ignored[i]) <= gp.Card(i) * (1 - ALPHA)

    nu = gp.Variable(m, "nu", description="value at risk of the loss")
    nu.lo, nu.up = minrev, maxrev
    excess = gp.Variable(m, "excess", type="positive", domain=i)
    excess.up[i] = maxrev - minrev
    sample_excess = gp.Equation(m, "sample_excess", domain=i)
    sample_excess[i] = -profit[i] - nu <= excess[i]
    cvar = nu + gp.Sum(i, excess[i]) / ((1 - ALPHA) * gp.Card(i))

    models = {
        "expected": ([], "LP", "max", average),
        "worst_case": ([worst_case], "LP", "max", worst),
        "value_at_risk": ([percentile, tail_size], "MIP", "max", worst),
        "cvar": ([sample_excess], "LP", "min", cvar),
        "mixture": ([sample_excess], "LP", "max", -BETA * cvar + (1 - BETA) * average),
    }
    result = {}
    for name in names:
        equations, problem, sense, objective = models[name]
        model = gp.Model(
            m, f"by_{name}", equations=[*common, *equations], problem=problem, sense=sense, objective=objective
        )
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        result[name] = {"objective": model.objective_value, "order": float(order.toValue())}
    return result


def solve():
    generator = random.Random(100)
    demand = [max(generator.normalvariate(400, 100), 0) for _ in range(10000)]
    return {
        "10000": solve_samples(demand, ["expected", "worst_case", "cvar", "mixture"]),
        "200": solve_samples(demand[:200], ["expected", "worst_case", "value_at_risk", "cvar", "mixture"]),
    }


if __name__ == "__main__":
    print(solve())
