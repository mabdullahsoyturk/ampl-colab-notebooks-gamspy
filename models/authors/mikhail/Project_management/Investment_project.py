"""Construction project with paid acceleration (authors/mikhail/Project_management/Investment_project.ipynb)."""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "mikhail" / "project.json"
HORIZON, PENALTY_RATE, MAX_RISK, MONTHLY_COST = 74 * 30, 0.001, 0.3, 15000


def solve():
    rows = json.loads(DATA.read_text())
    tasks = {f"task{row[0]}": row[1:6] for row in rows}
    m = gp.Container()
    i = gp.Set(m, "i", records=list(tasks), description="tasks")
    j = gp.Alias(m, "j", i)
    kind = gp.Set(m, "kind", records=["End-End", "End-Begin", "Begin-Begin", "Begin-End"])
    cost, base, accel_cost, max_reduction, risk = (
        gp.Parameter(m, name, domain=i, records=[(k, row[c]) for k, row in tasks.items()])
        for c, name in enumerate(("cost", "base", "accel_cost", "max_reduction", "risk"))
    )
    links = [(f"task{row[0]}", f"task{int(row[6])}", row[7], row[8]) for row in rows if row[6]]
    link = gp.Set(m, "link", domain=[i, j, kind], records=[row[:3] for row in links], description="i depends on j")
    wait = gp.Parameter(m, "wait", domain=[i, j, kind], records=links, description="days between the tasks")

    reduction = gp.Variable(m, "reduction", type="integer", domain=i, description="days saved")
    reduction.up[i] = max_reduction[i]
    begin = gp.Variable(m, "begin", type="positive", domain=i, description="first day")
    begin.fx["task1"] = 1
    end = gp.Variable(m, "end", type="positive", domain=i, description="last day")
    risk_factor = gp.Variable(m, "risk_factor", domain=i)
    risk_factor.up[i] = 1 + MAX_RISK
    delay = gp.Variable(m, "delay", type="positive", domain=i)
    total = gp.Variable(m, "total", type="positive", description="last day of the project")
    total.up[...] = HORIZON

    def_end = gp.Equation(m, "def_end", domain=i)
    def_end[i] = end[i] == begin[i] + base[i] - reduction[i] - 1
    def_risk = gp.Equation(m, "def_risk", domain=i)
    def_risk[i] = risk_factor[i] == (1 + risk[i]) * (1 + reduction[i] / base[i])
    def_total = gp.Equation(m, "def_total", domain=i)
    def_total[i] = end[i] <= total
    end_end = gp.Equation(m, "end_end", domain=[i, j])
    end_end[i, j].where[link[i, j, "End-End"]] = end[j] + wait[i, j, "End-End"] <= end[i]
    end_begin = gp.Equation(m, "end_begin", domain=[i, j])
    end_begin[i, j].where[link[i, j, "End-Begin"]] = end[j] + wait[i, j, "End-Begin"] + 1 <= begin[i]
    begin_begin = gp.Equation(m, "begin_begin", domain=[i, j])
    begin_begin[i, j].where[link[i, j, "Begin-Begin"]] = begin[j] + wait[i, j, "Begin-Begin"] <= begin[i]
    def_delay = gp.Equation(m, "def_delay", domain=i)
    def_delay[i] = delay[i] >= end[i] - HORIZON

    project = gp.Model(
        m,
        "project",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(i, cost[i] + PENALTY_RATE * cost[i] * delay[i] + accel_cost[i] * reduction[i] + risk_factor[i])
        + MONTHLY_COST * total / 30,
    )
    project.solve(options=gp.Options(relative_optimality_gap=0))
    assert project.status == gp.ModelStatus.OptimalGlobal
    return {"objective": project.objective_value, "last_day": float(total.toValue()), "days_saved": reduction.toDict()}


if __name__ == "__main__":
    print(solve())
