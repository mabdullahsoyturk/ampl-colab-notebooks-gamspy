"""TV campaign bought from two contractors (authors/mikhail/Advertisement/TV_Advertisement_campaign_GRP_TRP.ipynb).

Rating points (GRP) are bought so that the points in the target group (TRP) are
as many as possible. The discounts are data of the notebook that it never uses.
"""

import gamspy as gp

CHANNELS = {  # contractor, cost of a point, affinity of the target group in percent
    "TV-1": ("Media International", 1500, 75),
    "TV-2": ("Media International", 1350, 90),
    "TV-3": ("Media International", 1100, 135),
    "TV-4": ("Media International", 1000, 105),
    "TV-5": ("Media International", 1000, 135),
    "TV-6": ("Media Group", 1350, 95),
    "TV-7": ("Media Group", 900, 125),
}
MONEY = 500000


def solve():
    m = gp.Container()
    c = gp.Set(m, "c", records=list(CHANNELS), description="channels")
    s = gp.Set(m, "s", records=["Media International", "Media Group"], description="contractors")
    sells = gp.Set(m, "sells", domain=[s, c], records=[(row[0], k) for k, row in CHANNELS.items()])
    main = gp.Set(m, "main", domain=c, records=["TV-1", "TV-2", "TV-6"])
    cost = gp.Parameter(m, "cost", domain=c, records=[(k, row[1]) for k, row in CHANNELS.items()])
    affinity = gp.Parameter(m, "affinity", domain=c, records=[(k, row[2] / 100) for k, row in CHANNELS.items()])

    x = gp.Variable(m, "x", type="positive", domain=c, description="points bought")
    total = gp.Sum(c, affinity[c] * x[c])
    attractive = gp.Equation(m, "attractive")
    attractive[...] = total >= gp.Sum(c, x[c])
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(c, cost[c] * x[c]) <= MONEY
    main_channels = gp.Equation(m, "main_channels")
    main_channels[...] = gp.Sum(main, affinity[main] * x[main]) >= 0.7 * total
    every_channel = gp.Equation(m, "every_channel", domain=c)
    k = gp.Alias(m, "k", c)
    every_channel[c] = affinity[c] * x[c] >= 0.03 * gp.Sum(k, affinity[k] * x[k])
    division = gp.Equation(m, "division", description="70 % of the budget for the first contractor")
    division[...] = gp.Sum(sells["Media International", c], cost[c] * x[c]) == 0.7 * MONEY

    campaign = gp.Model(m, "campaign", equations=m.getEquations(), problem="LP", sense="max", objective=total)
    campaign.solve()
    assert campaign.status == gp.ModelStatus.OptimalGlobal
    return {"objective": campaign.objective_value, "x": x.toDict()}


if __name__ == "__main__":
    print(solve())
