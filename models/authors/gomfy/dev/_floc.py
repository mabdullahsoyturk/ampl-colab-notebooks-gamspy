"""Data and building blocks shared by the facility location tutorials."""

import gamspy as gp
import pandas as pd

FACILITIES = pd.DataFrame(
    {"fixed_cost": [400000, 200000, 600000], "capacity": [1550, 650, 1750]},
    index=["Baytown_TX", "Beaumont_TX", "Baton_Rouge_LA"],
)
DEMAND = pd.DataFrame(
    {"Low": [450, 910, 379, 91], "Medium": [650, 1134, 416, 113], "High": [887, 1456, 673, 207]},
    index=["San_Antonio_TX", "Dallas_TX", "Jackson_MS", "Birmingham_AL"],
)
PROBABILITY = {"Low": 0.25, "Medium": 0.5, "High": 0.25}
VARIABLE_COST = pd.DataFrame(
    [
        [5739.725, 6539.725, 8650.40, 22372.1125],
        [6055.05, 6739.055, 8050.40, 21014.225],
        [8650.40, 7539.055, 4539.72, 15024.325],
    ],
    index=FACILITIES.index,
    columns=DEMAND.index,
)
OPTIMAL = gp.ModelStatus.OptimalGlobal


class Benders:
    """Master and scenario subproblem of the stochastic facility location problem, with cuts added per scenario."""

    def __init__(self):
        self.m = m = gp.Container()
        self.i = i = gp.Set(m, "i", records=FACILITIES.index, description="facilities")
        self.j = j = gp.Set(m, "j", records=DEMAND.index, description="customers")
        self.s = s = gp.Set(m, "s", records=list(PROBABILITY), description="scenarios")
        self.k = k = gp.Set(m, "k", records=[f"cut{n}" for n in range(1, 21)], description="iterations")
        fixed_cost = gp.Parameter(m, "fixed_cost", domain=i, records=FACILITIES["fixed_cost"].reset_index())
        capacity = gp.Parameter(m, "capacity", domain=i, records=FACILITIES["capacity"].reset_index())
        demand = gp.Parameter(m, "demand", domain=[j, s], records=DEMAND, uels_on_axes=True)
        cost = gp.Parameter(m, "cost", domain=[i, j], records=VARIABLE_COST, uels_on_axes=True)
        prob = gp.Parameter(m, "prob", domain=s, records=list(PROBABILITY.items()))

        # Subproblem of one scenario with the facilities fixed.
        self.sub_open = gp.Parameter(m, "sub_open", domain=i)
        self.sub_demand = gp.Parameter(m, "sub_demand", domain=j)
        self.production = gp.Variable(m, "production", type="positive", domain=[i, j])
        self.satisfy = gp.Equation(m, "satisfy", domain=j)
        self.satisfy[j] = gp.Sum(i, self.production[i, j]) >= self.sub_demand[j]
        self.within = gp.Equation(m, "within", domain=i)
        self.within[i] = gp.Sum(j, self.production[i, j]) <= capacity[i] * self.sub_open[i]
        self.sub = gp.Model(
            m,
            "sub",
            equations=[self.satisfy, self.within],
            problem="LP",
            sense="min",
            objective=gp.Sum([i, j], cost[i, j] * self.production[i, j]),
        )

        # Master with one optimality cut per scenario and iteration.
        self.cut = gp.Set(m, "cut", domain=[k, s], description="active cuts")
        self.customer_price = gp.Parameter(m, "customer_price", domain=[j, s, k])
        self.facility_price = gp.Parameter(m, "facility_price", domain=[i, s, k])
        self.open = gp.Variable(m, "open", type="binary", domain=i)
        self.sub_cost = gp.Variable(m, "sub_cost", type="positive", domain=s)
        # Enough capacity for the largest scenario keeps every subproblem feasible, so no feasibility cut can occur.
        enough = gp.Equation(m, "enough")
        enough[...] = gp.Sum(i, capacity[i] * self.open[i]) >= float(DEMAND.sum().max())
        optimality = gp.Equation(m, "optimality", domain=[k, s])
        optimality[self.cut[k, s]] = (
            gp.Sum(j, self.customer_price[j, s, k] * demand[j, s])
            + gp.Sum(i, self.facility_price[i, s, k] * capacity[i] * self.open[i])
            <= self.sub_cost[s]
        )
        self.master = gp.Model(
            m,
            "master",
            equations=[enough, optimality],
            problem="MIP",
            sense="min",
            objective=gp.Sum(i, fixed_cost[i] * self.open[i]) + gp.Sum(s, prob[s] * self.sub_cost[s]),
        )

    def solve_sub(self, scenario, facility_open):
        """Return the operating cost and the marginals of the demand and capacity constraints."""
        self.sub_open.setRecords(list(facility_open.items()))
        self.sub_demand.setRecords(DEMAND[scenario].reset_index())
        self.sub.solve()
        assert self.sub.status == OPTIMAL
        return self.sub.objective_value, self.satisfy.toDict("marginal"), self.within.toDict("marginal")

    def add_cut(self, iteration, scenario, customer_price, facility_price):
        label = f"cut{iteration}"
        self.cut[label, scenario] = True
        for customer, value in customer_price.items():
            self.customer_price[customer, scenario, label] = value
        for facility, value in facility_price.items():
            self.facility_price[facility, scenario, label] = value

    def solve_master(self):
        self.master.solve(options=gp.Options(relative_optimality_gap=0))
        assert self.master.status == OPTIMAL
        facility_open = {name: round(value) for name, value in self.open.toDict().items()}
        return self.master.objective_value, facility_open, self.sub_cost.toDict()
