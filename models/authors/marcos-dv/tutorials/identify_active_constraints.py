"""Product mix without and with its resource limits (authors/marcos-dv/tutorials/identify_active_constraints.ipynb).

The notebook drops the resource limits to show the status of constraints in
AMPL. In GAMSPy, a constraint is dropped by leaving it out of the model.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=["A", "B", "C"], description="products")
    r = gp.Set(m, "r", records=["Machine", "Labor", "Material"], description="resources")
    q = gp.Alias(m, "q", p)
    profit = gp.Parameter(m, "profit", domain=p, records=[("A", 12.5), ("B", 8.75), ("C", 10)])
    demand = gp.Parameter(m, "demand", domain=p, records=[("A", 100), ("B", 150), ("C", 80)])
    minimum = gp.Parameter(m, "minimum", domain=p, records=[("A", 20), ("C", 10)])
    available = gp.Parameter(m, "available", domain=r, records=[("Machine", 2000), ("Labor", 1500), ("Material", 5000)])
    usage = gp.Parameter(m, "usage", domain=[r, p])
    usage.setRecords(
        [(k, a, v) for k, row in zip(r.toList(), ((5, 3, 4), (2, 4, 1), (8, 6, 7))) for a, v in zip("ABC", row)]
    )

    make = gp.Variable(m, "make", type="positive", domain=p)
    make.up[p] = demand[p]
    minimum_production = gp.Equation(m, "minimum_production", domain=p)
    minimum_production[p] = make[p] >= minimum[p]
    mix_ratio = gp.Equation(m, "mix_ratio")
    mix_ratio[...] = make["A"] >= 0.3 * gp.Sum(q, make[q])
    resource_limit = gp.Equation(m, "resource_limit", domain=r)
    resource_limit[r] = gp.Sum(p, usage[r, p] * make[p]) <= available[r]

    result = {}
    active = [minimum_production, mix_ratio]
    for name, equations in (("resources_dropped", active), ("all_constraints", [*active, resource_limit])):
        model = gp.Model(
            m, name, equations=equations, problem="LP", sense="max", objective=gp.Sum(p, profit[p] * make[p])
        )
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        result[name] = {"objective": model.objective_value}
    return result


if __name__ == "__main__":
    print(solve())
