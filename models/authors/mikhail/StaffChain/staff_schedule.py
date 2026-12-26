"""Shifts of the employees of a pharmacy chain (authors/mikhail/StaffChain/staff_schedule.ipynb).

Every employee gets one pharmacy (within a maximal distance from the usual one)
and one type of shift for the month, and works it on the days that the cycle of
the shift allows, within weekly and yearly limits. Uncovered sales lose revenue.

The notebook reaches a gap of 11.6 % in 300 seconds for 8 pharmacies, 28
employees and 31 days; solve() takes two pharmacies, four employees and a week.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "mikhail" / "staff.json"
SHIFTS = {  # regular hours, overtime, weekly hours, weekly overtime, yearly overtime
    "Base": (8, 0, 40, 0, 0),
    "Base+1": (8, 1, 40, 6, 96),
    "Base+2": (8, 2, 40, 8, 96),
    "Rotational": (12, 0, 48, 0, 0),
    "Additional": (4, 0, 4, 0, 0),
    "Additional+1": (4, 1, 4, 6, 96),
    "Additional+2": (4, 2, 4, 8, 96),
}
RESERVE, PENALTY, PEAK_HOURS = 1.1, 1, range(12, 21)


def schedule(pharmacies=None, employees=None, days=31):
    data = json.loads(DATA.read_text())
    stores = {k: v for k, v in data["pharmacies"].items() if not pharmacies or k in pharmacies}
    people = {row[0]: row[1:] for row in data["employees"] if not employees or row[0] in employees}
    distance = {(a, b): v for a, b, v in data["distance"]} | {(a, a): 0 for a in stores}
    sales = {(ph, d, h): (n, r) for ph, d, h, n, r in data["sales"]}
    away = {(e, d) for e, row in people.items() for d in range(1, days + 1) if row[4] <= d < row[4] + row[5]}

    m = gp.Container()
    d = gp.Set(m, "d", records=[f"d{n}" for n in range(1, days + 1)], description="days")
    w = gp.Set(m, "w", records=[f"w{n}" for n in range(1, (days - 1) // 7 + 2)], description="weeks")
    in_week = gp.Set(m, "in_week", domain=[d, w])
    in_week[d, w] = gp.math.ceil(gp.Ord(d) / 7) == gp.Ord(w)
    h = gp.Set(m, "h", records=[f"h{n}" for n in range(24)], description="hours")
    u = gp.Alias(m, "u", h)
    ph = gp.Set(m, "ph", records=list(stores), description="pharmacies")
    e = gp.Set(m, "e", records=list(people), description="employees")
    sh = gp.Set(m, "sh", records=list(SHIFTS), description="types of shift")

    near = [(k, s) for k, row in people.items() for s in stores if distance[row[0], s] <= row[2]]
    link = gp.Set(
        m,
        "link",
        domain=[e, ph, sh],
        records=[(k, s, x) for k, s in near for x, row in SHIFTS.items() if row[0] + row[1] < stores[s][1]],
    )
    works = gp.Set(m, "works", domain=[sh, d], description="cycle of the shifts (30 days)")
    works[sh, d] = (gp.Ord(d) <= 30) & ((gp.Ord(sh) != 4) | (gp.math.mod(gp.Ord(d) - 1, 4) <= 1))
    present = gp.Set(
        m,
        "present",
        domain=[e, d],
        records=[(k, f"d{n}") for k in people for n in range(1, days + 1) if (k, n) not in away],
    )
    begins = {  # first hours of the shifts that end before the last hour of the pharmacy
        (s, x): range(first, first + duration - row[0] - row[1])
        for s, (first, duration) in stores.items()
        for x, row in SHIFTS.items()
    }
    can = gp.Set(m, "can", domain=[ph, sh, u], records=[(*key, f"h{n}") for key, row in begins.items() for n in row])
    covers = gp.Set(
        m,
        "covers",
        domain=[ph, sh, u, h],
        records=[
            (s, x, f"h{n}", f"h{k}")
            for (s, x), row in begins.items()
            for n in row
            for k in range(n, n + SHIFTS[x][0] + SHIFTS[x][1])
        ],
        description="hours of a shift that begins in u",
    )
    hours = [
        (s, n, k)
        for s, (first, duration) in stores.items()
        for n in range(1, days + 1)
        for k in range(first, first + duration - 1)
        if any(place == s and (p, n) not in away for p, place in near)
    ]
    records = []
    for s, n, k in hours:
        items, revenue = sales.get((s, n, k), (1, 0))
        records.append((s, f"d{n}", f"h{k}", items, items * (RESERVE if k in PEAK_HOURS else 1), revenue))
    open_ = gp.Set(m, "open", domain=[ph, d, h], records=[row[:3] for row in records])
    items, needed, revenue = (
        gp.Parameter(m, name, domain=[ph, d, h], records=[(*row[:3], row[c]) for row in records])
        for name, c in (("items", 3), ("needed", 4), ("revenue", 5))
    )
    speed = gp.Parameter(m, "speed", domain=e, records=[(k, row[1]) for k, row in people.items()])
    salary = gp.Parameter(
        m,
        "salary",
        domain=[e, sh],
        records=[(k, x, r[3] * (s[0] + 2 * s[1])) for k, r in people.items() for x, s in SHIFTS.items()],
    )
    total, overtime, week_max, week_overtime, year_overtime = (
        gp.Parameter(m, name, domain=sh, records=[(k, value(row)) for k, row in SHIFTS.items()])
        for name, value in (
            ("total", lambda row: row[0] + row[1]),
            ("overtime", lambda row: row[1]),
            ("week_max", lambda row: row[2]),
            ("week_overtime", lambda row: row[3]),
            ("year_overtime", lambda row: row[4]),
        )
    )

    assigned = gp.Variable(m, "assigned", type="binary", domain=[e, ph, sh])
    shift = gp.Variable(m, "shift", type="binary", domain=[e, ph, sh, d, u], description="shift begins")
    shift.fx[e, ph, sh, d, u].where[~present[e, d]] = 0
    short = gp.Variable(m, "short", type="positive", domain=[ph, d, h], description="items without staff")

    one_assignment = gp.Equation(m, "one_assignment", domain=e)
    one_assignment[e] = gp.Sum(link[e, ph, sh], assigned[e, ph, sh]) <= 1
    valid = gp.Equation(m, "valid", domain=[e, ph, sh, d])
    valid[link[e, ph, sh], d] = (
        gp.Sum(can[ph, sh, u], shift[e, ph, sh, d, u]) <= assigned[e, ph, sh].where[works[sh, d]]
    )
    staff = gp.Equation(m, "staff", domain=[ph, d, h])
    staff[open_[ph, d, h]] = (
        gp.Sum([link[e, ph, sh], covers[ph, sh, u, h]], shift[e, ph, sh, d, u] * speed[e])
        >= needed[ph, d, h] - short[ph, d, h]
    )
    week_hours = gp.Equation(m, "week_hours", domain=[e, sh, w])
    week_hours[e, sh, w] = (
        gp.Sum([link[e, ph, sh], in_week[d, w], can[ph, sh, u]], shift[e, ph, sh, d, u] * total[sh]) <= week_max[sh]
    )
    week_extra = gp.Equation(m, "week_extra", domain=[e, sh, w])
    week_extra[e, sh, w].where[overtime[sh]] = (
        gp.Sum([link[e, ph, sh], in_week[d, w], can[ph, sh, u]], shift[e, ph, sh, d, u] * overtime[sh])
        <= week_overtime[sh]
    )
    year_extra = gp.Equation(m, "year_extra", domain=[e, sh])
    year_extra[e, sh].where[overtime[sh]] = (
        gp.Sum([link[e, ph, sh], d, can[ph, sh, u]], shift[e, ph, sh, d, u] * overtime[sh]) <= year_overtime[sh]
    )

    profit = gp.Sum(
        open_[ph, d, h],
        revenue[ph, d, h] * (1 - short[ph, d, h] / items[ph, d, h]) - PENALTY * short[ph, d, h],
    ) - gp.Sum([link[e, ph, sh], d, can[ph, sh, u]], shift[e, ph, sh, d, u] * salary[e, sh])
    chain = gp.Model(m, "chain", equations=m.getEquations(), problem="MIP", sense="max", objective=profit)
    chain.solve(options=gp.Options(relative_optimality_gap=1e-7, time_limit=100), solver_options={"threads": 4})
    assert chain.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), chain.status
    return {"objective": chain.objective_value}


def solve():
    return schedule(pharmacies=("37", "38"), employees=("115", "196", "217", "218"), days=7)


if __name__ == "__main__":
    print(solve())
