"""Assign jobs to machines with limited capacity (authors/glebbelov/miscellaneous/sched_numberof.ipynb).

The notebook gives a MIP and an equivalent model with the CP operator numberof. This is the MIP; the machine chosen for
each job, the variable of the CP model, is derived from it.
"""

import gamspy as gp
import numpy as np

COST = np.array([[1, 3, 3], [2, 3, 3], [3, 3, 2]])
CAPACITY = np.array([2, 3, 1])


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=range(1, 4), description="jobs")
    k = gp.Set(m, "k", records=range(1, 4), description="machines")
    cost = gp.Parameter(m, "cost", domain=[j, k], records=COST)
    cap = gp.Parameter(m, "cap", domain=k, records=CAPACITY)
    assign = gp.Variable(m, "assign", type="binary", domain=[j, k])

    one_machine = gp.Equation(m, "one_machine", domain=j)
    one_machine[j] = gp.Sum(k, assign[j, k]) == 1
    capacity = gp.Equation(m, "capacity", domain=k)
    capacity[k] = gp.Sum(j, assign[j, k]) <= cap[k]

    model = gp.Model(
        m,
        "scheduling",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum([j, k], cost[j, k] * assign[j, k]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    machine = {job: name for (job, name), v in assign.toDict().items() if v > 0.5}
    return {"objective": model.objective_value, "machine_for_job": machine}


if __name__ == "__main__":
    print(solve())
