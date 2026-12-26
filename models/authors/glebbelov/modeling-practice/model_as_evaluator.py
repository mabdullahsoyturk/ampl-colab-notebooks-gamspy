"""Facility location with congestion: local search that evaluates every network with an NLP
(authors/glebbelov/modeling-practice/model_as_evaluator.ipynb).

The open facilities are parameters of the evaluator, which is a convex NLP in the flows.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "model_as_evaluator.json"
UTILISATION = 0.9
PENALTY = 1000


class Evaluator:
    def __init__(self, data):
        self.data = data
        n_facilities, n_customers = len(data["cap"]), len(data["dem"])
        self.facilities = range(n_facilities)
        self.customers = range(n_customers)
        m = gp.Container()
        self.i = i = gp.Set(m, "i", records=[f"f{n}" for n in self.facilities], description="facilities")
        self.j = j = gp.Set(m, "j", records=[f"c{n}" for n in self.customers], description="customers")

        def by_facility(name):
            return gp.Parameter(m, name, domain=i, records=[(f"f{n}", v) for n, v in enumerate(data[name])])

        cap, f, alpha = by_facility("cap"), by_facility("f"), by_facility("alpha")
        dem = gp.Parameter(m, "dem", domain=j, records=[(f"c{n}", v) for n, v in enumerate(data["dem"])])
        rows = [(f"f{a}", f"c{b}", v) for a, row in enumerate(data["c"]) for b, v in enumerate(row)]
        c = gp.Parameter(m, "c", domain=[i, j], records=rows)
        self.is_open = is_open = gp.Parameter(m, "is_open", domain=i)

        self.x = x = gp.Variable(m, "x", type="positive", domain=[i, j], description="flow")
        self.load = load = gp.Variable(m, "load", type="positive", domain=i)
        self.unmet = unmet = gp.Variable(m, "unmet", type="positive", domain=j)
        load.up[i] = UTILISATION * cap[i]
        self.dem = dem

        load_def = gp.Equation(m, "load_def", domain=i)
        load_def[i] = load[i] == gp.Sum(j, x[i, j])
        serve = gp.Equation(m, "serve", domain=j)
        serve[j] = gp.Sum(i, x[i, j]) + unmet[j] == dem[j]
        capacity = gp.Equation(m, "capacity", domain=i)
        capacity[i] = load[i] <= UTILISATION * cap[i] * is_open[i]
        self.model = gp.Model(
            m,
            "evaluator",
            equations=m.getEquations(),
            problem="NLP",
            sense="min",
            objective=gp.Sum(i, f[i] * is_open[i])
            + gp.Sum([i, j], c[i, j] * x[i, j])
            + gp.Sum(i, alpha[i] * load[i] / (cap[i] - load[i]))
            + PENALTY * gp.Sum(j, unmet[j]),
        )

    def evaluate(self, open_set, elastic=False):
        self.is_open.setRecords([(f"f{n}", 1) for n in open_set])
        self.unmet.up[self.j] = self.dem[self.j] if elastic else 0
        self.model.solve(solver="CONOPT")
        if self.model.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.InfeasibleLocal):
            return None
        assert self.model.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal)
        objective, unmet = self.model.objective_value, sum(self.unmet.toDict().values())
        if unmet < 1e-6:
            flows = {(int(a[1:]), int(b[1:])): v for (a, b), v in self.x.toDict().items()}
            assert abs(self.total_cost(open_set, flows) - objective) <= 1e-6 * objective
        return {"open": sorted(open_set), "objective": objective, "unmet": unmet}

    def total_cost(self, open_set, flows):
        """Recompute the objective from the flows, without GAMSPy."""
        d = self.data
        load = {i: sum(flows.get((i, j), 0.0) for j in self.customers) for i in self.facilities}
        return (
            sum(d["f"][i] for i in open_set)
            + sum(d["c"][i][j] * v for (i, j), v in flows.items())
            + sum(d["alpha"][i] * load[i] / (d["cap"][i] - load[i]) for i in self.facilities)
        )

    def entering_flows(self, open_set):
        """Serve each customer from the nearest open facility with spare capacity."""
        flows, room = {}, {i: UTILISATION * self.data["cap"][i] for i in open_set}
        for j in self.customers:
            left = self.data["dem"][j]
            for i in sorted(open_set, key=lambda i, j=j: self.data["c"][i][j]):
                take = min(left, room[i])
                if take > 0:
                    flows[i, j] = take
                    room[i] -= take
                    left -= take
            assert left < 1e-9
        return flows


def better(a, b, tol=1e-6):
    """Less unmet demand first, then the lower objective."""
    if abs(a["unmet"] - b["unmet"]) > tol:
        return a["unmet"] < b["unmet"]
    return a["objective"] < b["objective"] - tol * abs(b["objective"])


def solve():
    data = json.loads(DATA.read_text())
    evaluator = Evaluator(data)
    current = set(data["current_open"])
    closing = set(sorted(current)[3:])
    result = {
        "closing_plain": "infeasible" if evaluator.evaluate(closing) is None else "solved",
        "closing_elastic": evaluator.evaluate(closing, elastic=True)["objective"],
        "entering_state": evaluator.total_cost(current, evaluator.entering_flows(current)),
        "status_quo": evaluator.evaluate(current)["objective"],
    }

    incumbent = evaluator.evaluate(current, elastic=True)
    evaluations, improved = 1, True
    while improved:
        improved = False
        for i in evaluator.facilities:
            candidate = evaluator.evaluate(set(incumbent["open"]) ^ {i}, elastic=True)
            evaluations += 1
            if better(candidate, incumbent):
                incumbent, improved = candidate, True
                break
    final = evaluator.evaluate(set(incumbent["open"]))
    return {**result, "objective": final["objective"], "open": final["open"], "evaluations": evaluations}


if __name__ == "__main__":
    print(solve())
