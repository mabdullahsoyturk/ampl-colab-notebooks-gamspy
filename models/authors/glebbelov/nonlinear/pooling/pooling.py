"""Pooling problem in the q-formulation, with linear and exponential costs
(authors/glebbelov/nonlinear/pooling/pooling.ipynb).

The random instance is stored in data/pooling.json. Both models are nonconvex; Knitro with multistart, as in the
notebook, returns local optima. The variants with setup costs are left out: the notebook reports for them only solutions
found by Knitro within a time limit, without a bound.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[5] / "data" / "pooling.json"


def solve():
    d = json.loads(DATA.read_text())
    m = gp.Container()
    s = gp.Set(m, "s", records=d["sources"], description="sources")
    p = gp.Set(m, "p", records=d["pools"], description="pools")
    t = gp.Set(m, "t", records=d["targets"], description="targets")
    a = gp.Set(m, "a", records=d["attrs"], description="attributes")
    st = gp.Set(m, "st", domain=[s, t], records=d["s2t"], description="pipes from sources to targets")
    sp = gp.Set(m, "sp", domain=[s, p], records=d["s2p"], description="pipes from sources to pools")
    pt = gp.Set(m, "pt", domain=[p, t], records=d["p2t"], description="pipes from pools to targets")
    cost, supply = (gp.Parameter(m, n, domain=s, records=list(d[n].items())) for n in ("cost", "supply"))
    price, demand = (gp.Parameter(m, n, domain=t, records=list(d[n].items())) for n in ("price", "demand"))
    cap = gp.Parameter(m, "cap", domain=p, records=list(d["cap"].items()))
    content = gp.Parameter(m, "content", domain=[s, a], records=d["content"])
    min_tol, max_tol = (gp.Parameter(m, n, domain=[t, a], records=d[n]) for n in ("min_tol", "max_tol"))

    direct = gp.Variable(m, "direct", type="positive", domain=[s, t], description="flow from source to target")
    direct.up[st[s, t]] = supply[s]
    out = gp.Variable(m, "out", type="positive", domain=[p, t], description="flow from pool to target")
    out.up[pt[p, t]] = cap[p]
    share = gp.Variable(m, "share", type="positive", domain=[s, p], description="part of a source in a pool")
    share.up[sp[s, p]] = 1

    pool_out = gp.Sum(t.where[pt[p, t]], out[p, t])
    into_pool = share[s, p] * pool_out
    source_out = gp.Sum(t.where[st[s, t]], direct[s, t]) + gp.Sum(p.where[sp[s, p]], into_pool)
    inflow = gp.Sum(s.where[st[s, t]], direct[s, t]) + gp.Sum(p.where[pt[p, t]], out[p, t])
    quality = gp.Sum(s.where[st[s, t]], content[s, a] * direct[s, t]) + gp.Sum(
        p.where[pt[p, t]], out[p, t] * gp.Sum(s.where[sp[s, p]], content[s, a] * share[s, p])
    )
    source_capacity = gp.Equation(m, "source_capacity", domain=s)
    source_capacity[s] = source_out <= supply[s]
    pool_capacity = gp.Equation(m, "pool_capacity", domain=p)
    pool_capacity[p] = pool_out <= cap[p]
    target_demand = gp.Equation(m, "target_demand", domain=t)
    target_demand[t] = inflow >= demand[t]
    shares = gp.Equation(m, "shares", domain=p)
    shares[p] = gp.Sum(s.where[sp[s, p]], share[s, p]) == 1
    quality_min = gp.Equation(m, "quality_min", domain=[t, a])
    quality_min[t, a] = quality >= min_tol[t, a] * inflow
    quality_max = gp.Equation(m, "quality_max", domain=[t, a])
    quality_max[t, a] = quality <= max_tol[t, a] * inflow
    standard = m.getEquations()

    revenue = gp.Sum(t, price[t] * inflow)
    linear_profit = revenue - gp.Sum(s, cost[s] * source_out)
    exponential_cost = gp.Sum(st[s, t], cost[s] * gp.math.exp(direct[s, t] / supply[s])) + gp.Sum(
        sp[s, p], cost[s] * gp.math.exp(into_pool / supply[s])
    )

    result = {}
    for name, objective in {"linear": linear_profit, "exponential": revenue - exponential_cost}.items():
        model = gp.Model(m, name, equations=standard, problem="NLP", sense="max", objective=objective)
        share.l[sp[s, p]] = 0.2
        out.l[pt[p, t]] = 50
        direct.l[st[s, t]] = 50
        model.solve(solver="KNITRO", solver_options={"ms_enable": 1, "ms_maxsolves": 20})
        assert model.status == gp.ModelStatus.OptimalLocal
        result[name] = model.objective_value
    return result


if __name__ == "__main__":
    print(solve())
