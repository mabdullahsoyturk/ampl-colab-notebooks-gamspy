"""Stacked containers moved by cranes (authors/marcos-dv/scheduling/containers_scheduling.ipynb).

The logical constraints of the notebook are written with binaries. "Is being
moved" means a progress of at least 1e-4, the tolerance AMPL uses for a strict
inequality. The second, larger instance of the notebook only has a time limit
solution and is not solved here.
"""

import gamspy as gp

EPS = 1e-4


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=range(1, 11), description="periods")
    c = gp.Set(m, "c", records=range(1, 5), description="containers, 1 on top")
    b = gp.Set(m, "b", records=range(1, 3), description="blocks")
    k = gp.Set(m, "k", records=range(1, 3), description="cranes")
    tt, bb = gp.Alias(m, "tt", t), gp.Alias(m, "bb", b)
    work = gp.Parameter(m, "work", domain=[b, c])
    work[b, c] = gp.math.Max(3, gp.math.mod(gp.Ord(b) + gp.Ord(c), 7))
    capacity = 5

    moving = gp.Variable(m, "moving", type="binary", domain=[k, b, c, t])
    done = gp.Variable(m, "done", type="binary", domain=[b, c, t])
    progress = gp.Variable(m, "progress", type="positive", domain=[k, b, c, t])
    in_block = gp.Variable(m, "in_block", type="binary", domain=[k, b, t])
    done.fx[b, c, t].where[gp.Ord(t) == gp.Card(t)] = 1

    total = gp.Equation(m, "total", domain=[b, c])
    total[b, c] = gp.Sum([k, t], progress[k, b, c, t]) <= work[b, c]
    crane = gp.Equation(m, "crane", domain=[k, t])
    crane[k, t] = gp.Sum([b, c], progress[k, b, c, t]) <= capacity
    if_moving = gp.Equation(m, "if_moving", domain=[k, b, c, t])
    if_moving[k, b, c, t] = progress[k, b, c, t] >= EPS * moving[k, b, c, t]
    only_moving = gp.Equation(m, "only_moving", domain=[k, b, c, t])
    only_moving[k, b, c, t] = progress[k, b, c, t] <= capacity * moving[k, b, c, t]
    so_far = gp.Sum(gp.Domain(k, tt).where[gp.Ord(tt) <= gp.Ord(t)], progress[k, b, c, tt])
    if_done = gp.Equation(m, "if_done", domain=[b, c, t])
    if_done[b, c, t] = so_far >= work[b, c] * done[b, c, t]
    only_done = gp.Equation(m, "only_done", domain=[b, c, t])
    only_done[b, c, t] = so_far <= work[b, c] - EPS * (1 - done[b, c, t])
    previous = gp.Equation(m, "previous", domain=[k, b, c, t])
    previous[k, b, c, t].where[gp.Ord(c) > 1] = moving[k, b, c, t] <= done[b, c.lag(1), t]
    finished = gp.Equation(m, "finished", domain=[k, b, c, t])
    finished[k, b, c, t].where[gp.Ord(t) < gp.Card(t)] = moving[k, b, c, t.lead(1)] <= 1 - done[b, c, t]
    remain = gp.Equation(m, "remain", domain=[b, c, t])
    remain[b, c, t].where[gp.Ord(t) < gp.Card(t)] = done[b, c, t] <= done[b, c, t.lead(1)]
    enter = gp.Equation(m, "enter", domain=[k, b, c, t])
    enter[k, b, c, t] = moving[k, b, c, t] <= in_block[k, b, t]
    one_block = gp.Equation(m, "one_block", domain=[k, t])
    one_block[k, t] = gp.Sum(bb, in_block[k, bb, t]) <= 1
    keep_moving = gp.Equation(m, "keep_moving", domain=[k, b, c, t])
    keep_moving[k, b, c, t].where[gp.Ord(t) < gp.Card(t)] = (
        moving[k, b, c, t] <= moving[k, b, c, t.lead(1)] + done[b, c, t]
    )
    one_crane = gp.Equation(m, "one_crane", domain=[b, c, t])
    one_crane[b, c, t] = gp.Sum(k, moving[k, b, c, t]) <= 1

    unused = gp.Sum([k, b, c, t], gp.Ord(t) / gp.Card(t) * progress[k, b, c, t]) / gp.Sum([b, c], work[b, c])
    delay = gp.Sum([b, c, t], 1 - done[b, c, t])
    harbor = gp.Model(m, "harbor", equations=m.getEquations(), problem="MIP", sense="min", objective=unused + delay)
    harbor.solve(options=gp.Options(relative_optimality_gap=0))
    assert harbor.status == gp.ModelStatus.OptimalGlobal
    return {"objective": harbor.objective_value}


if __name__ == "__main__":
    print(solve())
