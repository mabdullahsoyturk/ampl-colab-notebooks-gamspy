"""Equipment for the inspection of pipelines (authors/mikhail/Utilities_networks/Smart_pipeline_diagnostics.ipynb).

The AMPL model has two objectives and the notebook solves the first one, the
total length. The port also solves the second one, the lowest cost for the
planned lengths.
"""

import gamspy as gp

BUDGET = {  # thousand dollars per year
    "250": (40, 50, 40, 50, 40), "330": (30, 60, 30, 30, 40), "400": (30, 50, 10, 40, 40), "500": (20, 20, 20, 20, 15)
}  # fmt: skip
PLAN = {  # km per year
    "250": (10, 15, 14, 15, 14), "330": (13, 16, 13, 30, 4), "400": (3, 5, 1, 4, 4), "500": (2, 2, 2, 2, 3.5)
}  # fmt: skip
EQUIPMENT = {  # cost, smallest and largest diameter; units available per year; km per unit for each diameter
    "KTD-1": ((2.2, 100, 500), (1, 1, 1, 0, 0), (3, 3, 0, 0)),
    "KTD-2": ((2, 200, 500), (1, 1, 1, 1, 1), (3, 3, 3, 3)),
    "KTD-3": ((1.98, 300, 500), (1, 1, 1, 0, 0), (4, 4, 4, 4)),
    "KTD-4": ((1.8, 400, 500), (2, 2, 2, 1, 1), (5, 5, 0, 0)),
    "KTD-5": ((3, 300, 500), (1, 1, 1, 1, 1), (5, 5, 5, 5)),
    "KTD-6": ((2.3, 200, 500), (1, 1, 1, 0, 0), (6, 6, 0, 0)),
    "KTD-7": ((2.5, 100, 500), (1, 1, 1, 1, 0), (6.5, 6.5, 6, 0)),
    "KTD-8": ((1.9, 200, 500), (1, 1, 1, 1, 1), (6.5, 6.5, 6.5, 6.5)),
    "KTD-9": ((1.7, 300, 500), (1, 1, 1, 1, 1), (7, 7, 7, 7)),
    "KTD-10": ((0.5, 400, 500), (30, 20, 20, 10, 10), (7.5, 7.5, 7.5, 7.5)),
    "KTD-11": ((0.6, 100, 500), (0, 20, 20, 20, 10), (8, 7, 7, 7)),
    "KTD-12": ((0.3, 100, 500), (0, 5, 5, 10, 10), (9, 8, 8, 8)),
}


def solve():
    m = gp.Container()
    d = gp.Set(m, "d", records=list(BUDGET), description="diameters in mm")
    t = gp.Set(m, "t", records=[f"year{n}" for n in range(1, 6)])
    i = gp.Set(m, "i", records=list(EQUIPMENT), description="equipment")

    def table(name, domain, rows):
        records = [(k, label, v) for k, row in rows.items() for label, v in zip(domain[1].toList(), row)]
        return gp.Parameter(m, name, domain=domain, records=records)

    budget, plan = table("budget", [d, t], BUDGET), table("plan", [d, t], PLAN)
    amount = table("amount", [i, t], {k: row[1] for k, row in EQUIPMENT.items()})
    length = table("length", [i, d], {k: row[2] for k, row in EQUIPMENT.items()})
    cost = gp.Parameter(m, "cost", domain=i, records=[(k, row[0][0]) for k, row in EQUIPMENT.items()])
    fits = [(k, label) for k, row in EQUIPMENT.items() for label in BUDGET if row[0][1] <= int(label) <= row[0][2]]
    link = gp.Set(m, "link", domain=[i, d], records=fits)

    used = gp.Variable(m, "used", type="binary", domain=[i, d, t])
    units = gp.Variable(m, "units", type="integer", domain=[i, d, t])
    units.up[i, d, t] = amount[i, t]
    one_diameter = gp.Equation(m, "one_diameter", domain=[i, t])
    one_diameter[i, t] = gp.Sum(link[i, d], used[i, d, t]) <= 1
    within_budget = gp.Equation(m, "within_budget", domain=[d, t])
    within_budget[d, t] = gp.Sum(link[i, d], units[i, d, t] * length[i, d] * cost[i]) <= budget[d, t]
    planned = gp.Equation(m, "planned", domain=[d, t])
    planned[d, t] = gp.Sum(link[i, d], units[i, d, t] * length[i, d]) >= plan[d, t]
    available = gp.Equation(m, "available", domain=[i, d, t])
    available[link[i, d], t] = units[i, d, t] <= used[i, d, t] * amount[i, t]

    kilometres = gp.Sum([link[i, d], t], units[i, d, t] * length[i, d])
    dollars = gp.Sum([link[i, d], t], units[i, d, t] * length[i, d] * 10e3 * cost[i])
    result = {}
    for name, sense, objective in (("longest", "max", kilometres), ("cheapest", "min", dollars)):
        inspection = gp.Model(m, name, equations=m.getEquations(), problem="MIP", sense=sense, objective=objective)
        inspection.solve(options=gp.Options(relative_optimality_gap=0))
        assert inspection.status == gp.ModelStatus.OptimalGlobal
        result[name] = {"objective": inspection.objective_value}
    return result


if __name__ == "__main__":
    print(solve())
