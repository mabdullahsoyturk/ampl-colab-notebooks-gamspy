"""Weekly staffing with five-day shifts (authors/marcos-dv/educational/Employee_Scheduling.ipynb).

Two versions differ only in the set of shifts: any two days off, or two
consecutive days off.
"""

from itertools import combinations

import gamspy as gp

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
REQUIRED = [177, 134, 158, 191, 149, 165, 116]
PAY = [200, 200, 200, 200, 200, 300, 300]


def solve_shifts(days_off):
    """`days_off` lists the pairs of free days, one pair per shift."""
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(days_off) + 1), description="shifts")
    j = gp.Set(m, "j", records=DAYS)
    d = gp.Parameter(m, "d", domain=j, records=list(zip(DAYS, REQUIRED)), description="staff required")
    pay = gp.Parameter(m, "pay", domain=j, records=list(zip(DAYS, PAY)))
    works = gp.Set(
        m,
        "works",
        domain=[i, j],
        records=[(n, DAYS[k]) for n, off in enumerate(days_off, 1) for k in {*range(7)} - off],
    )

    assign = gp.Variable(m, "assign", type="integer", domain=i, description="employees on a shift")
    staff = gp.Equation(m, "staff", domain=j)
    staff[j] = gp.Sum(works[i, j], assign[i]) >= d[j]

    payroll = gp.Model(
        m,
        "payroll",
        equations=[staff],
        problem="MIP",
        sense="min",
        objective=gp.Sum(works[i, j], pay[j] * assign[i]),
    )
    payroll.solve(options=gp.Options(relative_optimality_gap=0))
    assert payroll.status == gp.ModelStatus.OptimalGlobal
    return {"objective": payroll.objective_value, "employees": sum(assign.toDict().values())}


def solve():
    return {
        "any_days_off": solve_shifts([set(pair) for pair in combinations(range(7), 2)]),
        "consecutive_days_off": solve_shifts([{k, (k + 1) % 7} for k in range(7)]),
    }


if __name__ == "__main__":
    print(solve())
