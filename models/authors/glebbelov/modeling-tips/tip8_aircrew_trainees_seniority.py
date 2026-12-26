"""Aircrew trainee scheduling with ranked objectives
(authors/glebbelov/modeling-tips/tip8_aircrew_trainees_seniority.ipynb).

The random instance with 100 trainees and 8 sessions is stored in data/aircrew_trainees.json. The ranked objectives,
one per trainee, are optimised one after the other; a trainee whose best value is already reached needs no solve. The
original model of the literature that the notebook uses for comparison, with seniority as constraints, is left out.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "aircrew_trainees.json"
SLACK = 1e-3  # when a value is kept: more than solver tolerances, less than a change of one assignment


class Schedule:
    def __init__(self, data):
        n, sessions = len(data["position"]), len(data["priority"][0])
        self.names = [f"i{k}" for k in range(1, n + 1)]
        self.m = m = gp.Container()
        self.i = i = gp.Set(m, "i", records=self.names, description="trainees")
        self.t = t = gp.Set(m, "t", records=[f"t{k}" for k in range(1, sessions + 1)], description="sessions")
        c = gp.Set(m, "c", records=["CP", "FO", "PU", "FA", "All", "CK", "CB"], description="positions and groups")
        positions, groups = ["CP", "FO", "PU", "FA"], ["All", "CK", "CB"]
        member = [(name, positions[p - 1]) for name, p in zip(self.names, data["position"])]
        member += [
            (name, groups[g - 1])
            for name, p in zip(self.names, data["position"])
            for g in data["groups_of_position"][p - 1]
        ]
        member = gp.Set(m, "member", domain=[i, c], records=member)
        valid = gp.Set(
            m, "valid", domain=[i, t], records=[(a, f"t{k}") for a, v in zip(self.names, data["sessions"]) for k in v]
        )
        capacity = list(zip(positions + groups, data["capacity"] + data["group_capacity"]))
        capacity = gp.Parameter(m, "capacity", domain=c, records=capacity)
        language = {k: self.subset(f"speaks{k}", [v == k for v in data["language"]]) for k in (1, 2)}
        self.expires = {k: self.subset(f"expires{k}", [v == k for v in data["expiration"]]) for k in (0, 1, 2)}
        gain = [  # 1 for the best session of a trainee, less for the others, 0 for unwanted sessions
            (a, f"t{k}", data["priority"][q][k - 1] / max(data["priority"][q]))
            for q, a in enumerate(self.names)
            for k in data["sessions"][q]
            if data["priority"][q][k - 1] > 0
        ]
        gain = gp.Parameter(m, "gain", domain=[i, t], records=gain)
        lowest = min(data["seniority"])
        rank = [(a, s - lowest + 1) for a, s in zip(self.names, data["seniority"])]
        rank = gp.Parameter(m, "rank", domain=i, records=rank)

        x = gp.Variable(m, "x", type="binary", domain=[i, t], description="trainee attends session")
        x.up[i, t].where[~valid[i, t]] = 0
        unassigned = gp.Variable(m, "unassigned", type="binary", domain=i)
        unassigned.up[self.expires[0][i]] = 0
        first_language = gp.Variable(m, "first_language", type="binary", domain=t, description="0: language 2")
        self.violation = gp.Variable(m, "violation", domain=i, description="normalised preference violation")
        self.unwanted = gp.Variable(
            m, "unwanted", domain=i, description="seniority + 1 of a trainee in an unwanted session"
        )
        over = gp.Variable(m, "over", type="positive", domain=t)
        under = gp.Variable(m, "under", type="positive", domain=t)

        once = gp.Equation(m, "once", domain=i)
        once[i] = gp.Sum(t, x[i, t]) + unassigned[i] == 1
        language1 = gp.Equation(m, "language1", domain=[i, t])
        language1[language[1][i], t] = x[i, t] <= first_language[t]
        language2 = gp.Equation(m, "language2", domain=[i, t])
        language2[language[2][i], t] = x[i, t] <= 1 - first_language[t]
        room = gp.Equation(m, "room", domain=[c, t])
        room[c, t] = gp.Sum(i.where[member[i, c]], x[i, t]) <= capacity[c]
        violation_def = gp.Equation(m, "violation_def", domain=i)
        violation_def[i] = self.violation[i] == 1 - gp.Sum(t, gain[i, t] * x[i, t])
        unwanted_def = gp.Equation(m, "unwanted_def", domain=i)
        unwanted_def[i] = self.unwanted[i] == gp.Sum(t.where[valid[i, t] & (gain[i, t] == 0)], rank[i] * x[i, t])
        load_def = gp.Equation(m, "load_def", domain=t)
        mean = gp.Sum([i, gp.Alias(m, "tt", t)], x[i, m["tt"]]) / sessions
        load_def[t] = gp.Sum(i, x[i, t]) - mean == over[t] - under[t]
        self.equations = m.getEquations()
        self.n_unassigned = gp.Sum(i, unassigned[i])
        self.imbalance = gp.Sum(t, over[t] + under[t])
        self.solves = 0

    def subset(self, name, flags):
        return gp.Set(self.m, name, domain=self.i, records=[a for a, flag in zip(self.names, flags) if flag])

    def optimize(self, objective, sense="min"):
        """Optimise and keep the value in all later solves."""
        self.solves += 1
        k = self.solves
        model = gp.Model(self.m, f"pass{k}", equations=self.equations, problem="MIP", sense=sense, objective=objective)
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        keep = gp.Equation(self.m, f"keep{k}")
        value = model.objective_value
        keep[...] = objective <= value + SLACK if sense == "min" else objective >= value - SLACK
        self.equations = [*self.equations, keep]
        return value


def ranked(data):
    """Preferences by seniority, then unwanted sessions by reverse seniority."""
    s = Schedule(data)
    result = {"unassigned": s.optimize(s.n_unassigned)}
    order = sorted(zip(data["seniority"], s.names, data["priority"], data["expiration"]))
    for _, name, priority, _ in order:
        if max(priority) == 0:
            continue  # nothing wanted: the violation is always 1
        if s.violation.toDict()[name] < SLACK:
            s.violation.up[name] = SLACK  # already the best possible value
        else:
            s.optimize(1 * s.violation[name])
    violation = s.violation.toDict().values()
    result["average_violation"] = sum(violation) / len(violation)
    for month in (1, 2):
        for seniority, name, _, expiration in reversed(order):
            if expiration != month:
                continue
            best = seniority - order[0][0] + 1
            if s.unwanted.toDict().get(name, 0) > best - SLACK:
                s.unwanted.lo[name] = best - SLACK
            else:
                s.optimize(1 * s.unwanted[name], "max")
    unwanted = s.unwanted.toDict()
    for month in (1, 2):  # the notebook prints the seniority, starting at 0, instead of the rank
        values = [unwanted.get(name, 0) for _, name, _, expiration in order if expiration == month]
        result[f"unwanted_seniority{month}"] = sum(v - 1 for v in values if v > 0.5)
    return result


def averaged(data):
    """All preferences at once, then unwanted sessions, then balanced sessions."""
    s = Schedule(data)
    i = s.i
    return {
        "unassigned": s.optimize(s.n_unassigned),
        "average_violation": s.optimize(gp.Sum(i, s.violation[i])) / len(s.names),
        "unwanted1": s.optimize(gp.Sum(s.expires[1][i], s.unwanted[i]), "max"),
        "unwanted2": s.optimize(gp.Sum(s.expires[2][i], s.unwanted[i]), "max"),
        "imbalance": s.optimize(s.imbalance),
    }


def solve():
    data = json.loads(DATA.read_text())
    return {"ranked": ranked(data), "averaged": averaged(data)}


if __name__ == "__main__":
    print(solve())
