"""Newsvendor with a mix of CVaR and mean profit for several parameters (authors/nfbvs/multiprocessing/multiproc.ipynb).

The notebook shows how to run the 12 models in a pool of processes. The models
are the content of this port, they are solved one after the other. The demand
is drawn as in the notebook, with Python's random module and the seeds 0 to 11.
"""

import random

import gamspy as gp

COST, RETAIL, RECOVER, SAMPLES = 2, 15, -3, 10000


def solve_case(alpha, beta, seed):
    generator = random.Random(seed)
    demand = [max(generator.normalvariate(400, 100), 0) for _ in range(SAMPLES)]
    maxrev = max(demand) * (RETAIL - COST)
    minrev = max(demand) * (RECOVER - COST) + min(demand) * RETAIL
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"i{n}" for n in range(1, SAMPLES + 1)], description="samples")
    d = gp.Parameter(m, "d", domain=i, records=list(zip(i.toList(), demand)), description="demand")

    nu = gp.Variable(m, "nu", description="value at risk of the loss")
    nu.lo, nu.up = minrev, maxrev
    excess = gp.Variable(m, "excess", type="positive", domain=i)
    excess.up[i] = maxrev - minrev
    order = gp.Variable(m, "order", type="positive")
    sales = gp.Variable(m, "sales", type="positive", domain=i)
    sales.up[i] = d[i]
    discount = gp.Variable(m, "discount", type="positive", domain=i)
    profit = gp.Variable(m, "profit", domain=i)
    profit.lo[i], profit.up[i] = minrev, maxrev

    sample_profit = gp.Equation(m, "sample_profit", domain=i)
    sample_profit[i] = profit[i] == -COST * order + RETAIL * sales[i] + RECOVER * discount[i]
    sample_sales = gp.Equation(m, "sample_sales", domain=i)
    sample_sales[i] = sales[i] + discount[i] == order
    sample_excess = gp.Equation(m, "sample_excess", domain=i)
    sample_excess[i] = -profit[i] - nu <= excess[i]
    cvar = nu + gp.Sum(i, excess[i]) / ((1 - alpha) * SAMPLES)

    newsvendor = gp.Model(
        m,
        "newsvendor",
        equations=m.getEquations(),
        problem="LP",
        sense="max",
        objective=-beta * cvar + (1 - beta) * gp.Sum(i, profit[i]) / SAMPLES,
    )
    newsvendor.solve(solver="CPLEX", solver_options={"lpmethod": 4, "threads": 4})  # barrier
    assert newsvendor.status == gp.ModelStatus.OptimalGlobal
    return newsvendor.objective_value


def solve():
    cases = [(alpha, beta) for alpha in (0.7, 0.8) for beta in (0.6, 0.7) for _ in range(3)]
    return {"objective": [solve_case(alpha, beta, seed) for seed, (alpha, beta) in enumerate(cases)]}


if __name__ == "__main__":
    print(solve())
