"""Requests for laboratories in several departments (authors/marcos-dv/scheduling/labs_scheduling.ipynb).

Two objectives in lexicographic order: labs that are used more than once in a
time slot, and the sum of the slots. Upstream uses the multi-objective mode of
the AMPL solvers (obj:multi=2); here two models are solved, in both orders.
"""

import gamspy as gp

REQUESTS = """Adam AB,Adam A,Bella AB,Bella C,Bella AB,Adam BDA,Adam C,Adam BDC,Charlie AC,Charlie ABCD,Dave AC,Dave C,
Charlie AC,Emilia AB,Dave B,Charlie AC,Dave AD,Dave BC,Emilia DB,Emilia CA"""


def solve_order(order):
    requests = [entry.split() for entry in REQUESTS.split(",")]
    m = gp.Container()
    r = gp.Set(m, "r", records=[f"r{n}" for n in range(len(requests))], description="requests")
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(1, 13)], description="time slots")
    d = gp.Set(m, "d", records=["Department 1", "Department 2", "Department 3"])
    lab = gp.Set(m, "lab", records=list("ABCD"))
    person = gp.Set(m, "person", records=sorted({name for name, _ in requests}))
    needs = gp.Set(
        m, "needs", domain=[r, lab], records=[(k, v) for k, (_, labs) in zip(r.toList(), requests) for v in labs]
    )
    by = gp.Set(m, "by", domain=[r, person], records=[(k, name) for k, (name, _) in zip(r.toList(), requests)])

    x = gp.Variable(m, "x", type="binary", domain=[t, d, r])
    double = gp.Variable(m, "double", type="binary", domain=[t, lab], description="lab is used more than once")
    once = gp.Equation(m, "once", domain=r)
    once[r] = gp.Sum([t, d], x[t, d, r]) == 1
    department = gp.Equation(m, "department", domain=[t, d])
    department[t, d] = gp.Sum(r, x[t, d, r]) <= 1
    one_place = gp.Equation(m, "one_place", domain=[t, person])
    one_place[t, person] = gp.Sum([d, by[r, person]], x[t, d, r]) <= 1
    usage = gp.Equation(m, "usage", domain=[t, lab])
    usage[t, lab] = gp.Sum([d, needs[r, lab]], x[t, d, r]) <= 1 + (gp.Card(d) - 1) * double[t, lab]

    objectives = {"extra_usages": gp.Sum([t, lab], double[t, lab]), "delay": gp.Sum([t, d, r], gp.Ord(t) * x[t, d, r])}
    equations, result = m.getEquations(), {}
    for name in order:
        model = gp.Model(m, f"min_{name}", equations=equations, problem="MIP", sense="min", objective=objectives[name])
        model.solve(options=gp.Options(relative_optimality_gap=0, time_limit=300))
        assert model.status == gp.ModelStatus.OptimalGlobal, model.status
        result[name] = round(model.objective_value)
        keep = gp.Equation(m, f"keep_{name}")
        keep[...] = objectives[name] <= result[name]
        equations = [*equations, keep]
    return result


def solve():
    return {
        "usage_first": solve_order(["extra_usages", "delay"]),
        "delay_first": solve_order(["delay", "extra_usages"]),
    }


if __name__ == "__main__":
    print(solve())
