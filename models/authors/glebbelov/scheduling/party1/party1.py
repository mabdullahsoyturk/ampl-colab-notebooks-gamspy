"""Progressive party problem, a feasibility problem (authors/glebbelov/scheduling/party1/party1.ipynb).

Each visiting crew goes to another host boat in every period; two crews meet at most once. The integer variables with
alldiff and atmost of the notebook are replaced by binaries.
"""

import gamspy as gp

CREW = [2, 2, 2, 2, 4, 4, 4, 1, 2, 2, 2, 3, 4, 2, 3, 6, 2, 2, 4, 2, 4, 5, 4, 4, 2, 2]
CAPACITY = [6, 8, 12, 12, 12, 12, 12, 10, 10, 10, 10, 10, 8, 8, 8, 12, 8, 8, 8, 8, 8, 8, 7, 7, 7, 7]
HOSTS = [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 16, 20]
PERIODS = 6


def check(host_of):
    """Verify a schedule {(visitor, period): host} without GAMSPy."""
    visitors = {v for v, _ in host_of}
    periods = range(1, PERIODS + 1)
    for v in visitors:
        assert len({host_of[v, t] for t in periods}) == PERIODS
    for t in periods:
        for h in HOSTS:
            assert sum(CREW[v - 1] for v in visitors if host_of[v, t] == h) <= CAPACITY[h - 1] - CREW[h - 1]
    for v in visitors:
        for w in visitors:
            assert v >= w or sum(host_of[v, t] == host_of[w, t] for t in periods) <= 1


def solve():
    boats = range(1, len(CREW) + 1)
    m = gp.Container()
    v = gp.Set(m, "v", records=[f"v{b}" for b in boats if b not in HOSTS], description="visiting crews")
    w = gp.Alias(m, "w", v)
    h = gp.Set(m, "h", records=[f"h{b}" for b in HOSTS], description="host boats")
    t = gp.Set(m, "t", records=[f"t{k}" for k in range(1, PERIODS + 1)], description="periods")
    crew = gp.Parameter(m, "crew", domain=v, records=[(f"v{b}", CREW[b - 1]) for b in boats if b not in HOSTS])
    room = gp.Parameter(m, "room", domain=h, records=[(f"h{b}", CAPACITY[b - 1] - CREW[b - 1]) for b in HOSTS])

    x = gp.Variable(m, "x", type="binary", domain=[v, h, t], description="crew v visits boat h in period t")
    meet = gp.Variable(m, "meet", type="binary", domain=[v, w, t], description="crews v and w meet in period t")
    one_host = gp.Equation(m, "one_host", domain=[v, t])
    one_host[v, t] = gp.Sum(h, x[v, h, t]) == 1
    visit_once = gp.Equation(m, "visit_once", domain=[v, h])
    visit_once[v, h] = gp.Sum(t, x[v, h, t]) <= 1
    capacity = gp.Equation(m, "capacity", domain=[h, t])
    capacity[h, t] = gp.Sum(v, crew[v] * x[v, h, t]) <= room[h]
    meeting = gp.Equation(m, "meeting", domain=[v, w, h, t])
    meeting[v, w, h, t].where[v.ord < w.ord] = x[v, h, t] + x[w, h, t] <= 1 + meet[v, w, t]
    meet_once = gp.Equation(m, "meet_once", domain=[v, w])
    meet_once[v, w].where[v.ord < w.ord] = gp.Sum(t, meet[v, w, t]) <= 1

    model = gp.Model(m, "party", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve(options=gp.Options(threads=4, time_limit=300))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    host_of = {(int(a[1:]), int(k[1:])): int(b[1:]) for (a, b, k), value in x.toDict().items() if value > 0.5}
    check(host_of)
    return {"visits": len(host_of), "host_of": {f"{a},{k}": b for (a, k), b in sorted(host_of.items())}}


if __name__ == "__main__":
    print(solve())
