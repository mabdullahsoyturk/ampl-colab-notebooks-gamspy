"""Formula 1 calendar with the shortest route (authors/eduardosalaz/f1/f1_scheduling_routing.ipynb).

The product of assignments in the objective is linearised with a flow from position to position: z[r1, r2, p] = 1 if
race r1 is at position p and r2 at p + 1. The logical constraints on the weeks are written with binaries; statements
that the notebook repeats in another form are written once. Upstream stops after 600 s at 66485 km, not proven optimal.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "f1_distance.json"
FIRST_WEEK, LAST_WEEK = 10, 49
SPAN = LAST_WEEK - FIRST_WEEK


def solve():
    data = json.loads(DATA.read_text())
    races, n = data["races"], len(data["races"])
    m = gp.Container()
    p = gp.Set(m, "p", records=[f"p{k}" for k in range(1, n + 1)], description="positions in the calendar")
    r = gp.Set(m, "r", records=races)
    r2 = gp.Alias(m, "r2", r)
    rows = [(races[a], races[b], v) for a, row in enumerate(data["distance"]) for b, v in enumerate(row)]
    distance = gp.Parameter(m, "distance", domain=[r, r2], records=rows)

    x = gp.Variable(m, "x", type="binary", domain=[r, p], description="race at position")
    z = gp.Variable(m, "z", type="positive", domain=[r, r2, p], description="r at p and r2 at p + 1")
    z.fx[r, r, p] = 0
    x.fx["Australia", "p1"] = 1
    x.fx["Abu Dhabi", f"p{n}"] = 1
    w = gp.Variable(m, "w", type="integer", domain=p, description="week")
    w.lo[p], w.up[p] = FIRST_WEEK, LAST_WEEK
    w.fx["p1"], w.fx[f"p{n}"] = FIRST_WEEK, LAST_WEEK
    w.up["p12"], w.lo["p13"] = 30, 34
    late = gp.Variable(m, "late", type="binary", domain=p, description="after the summer break (weeks 31 to 33)")
    consecutive = gp.Variable(m, "consecutive", type="binary", domain=p, description="next race one week later")
    triple = gp.Variable(m, "triple", type="binary", domain=p, description="first of three races in a row")

    one_position = gp.Equation(m, "one_position", domain=r)
    one_position[r] = gp.Sum(p, x[r, p]) == 1
    one_race = gp.Equation(m, "one_race", domain=p)
    one_race[p] = gp.Sum(r, x[r, p]) == 1
    leave = gp.Equation(m, "leave", domain=[r, p])
    leave[r, p].where[~p.last] = gp.Sum(r2, z[r, r2, p]) == x[r, p]
    arrive = gp.Equation(m, "arrive", domain=[r, p])
    arrive[r, p].where[~p.last] = gp.Sum(r2, z[r2, r, p]) == x[r, p.lead(1)]

    break_before = gp.Equation(m, "break_before", domain=p)
    break_before[p] = w[p] <= 30 + (LAST_WEEK - 30) * late[p]
    break_after = gp.Equation(m, "break_after", domain=p)
    break_after[p] = w[p] >= 34 - (34 - FIRST_WEEK) * (1 - late[p])
    gap_min = gp.Equation(m, "gap_min", domain=p, description="at least two weeks unless consecutive")
    gap_min[p].where[~p.last] = w[p.lead(1)] >= w[p] + 2 - consecutive[p]
    gap_one = gp.Equation(m, "gap_one", domain=p)
    gap_one[p].where[~p.last] = w[p.lead(1)] <= w[p] + 1 + SPAN * (1 - consecutive[p])
    inner = p.ord <= n - 2
    triple1 = gp.Equation(m, "triple1", domain=p)
    triple1[p].where[inner] = 2 * triple[p] <= consecutive[p] + consecutive[p.lead(1)]
    triple2 = gp.Equation(m, "triple2", domain=p)
    triple2[p].where[inner] = triple[p] >= consecutive[p] + consecutive[p.lead(1)] - 1
    two_triples = gp.Equation(m, "two_triples")
    two_triples[...] = gp.Sum(p.where[inner], triple[p]) <= 2
    not_four = gp.Equation(m, "not_four", domain=p)
    not_four[p].where[p.ord <= n - 3] = consecutive[p] + consecutive[p.lead(1)] + consecutive[p.lead(2)] <= 2

    model = gp.Model(
        m,
        "calendar",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum([r, r2, p], distance[r, r2] * z[r, r2, p]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4, time_limit=300))
    assert model.status == gp.ModelStatus.OptimalGlobal
    position = {place: race for (race, place), v in x.toDict().items() if v > 0.5}
    weeks = w.toDict()
    calendar = [position[f"p{k}"] for k in range(1, n + 1)]
    return {"objective": model.objective_value, "calendar": calendar, "weeks": [round(weeks[k]) for k in p.toList()]}


if __name__ == "__main__":
    print(solve())
