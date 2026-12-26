"""Prices, advertising and deposits of a developer (authors/mikhail/Building_developer/building_developer.ipynb).

A building is sold at one of eight price levels per month. The revenue is
concave in the area sold (the marginal rate above the nominal demand is lower),
so the piecewise-linear term of AMPL becomes two variables per price level.
As in the AMPL code, replenishments and withdrawals of a deposit with
compounding do not change its interest (the condition covers only the first
term of the sum), and the objective adds the balances of all months.
"""

import gamspy as gp

T = 16
BUILDINGS = {"B1": (10000, 2, 10, 0.1, 9), "B2": (7500, 9, 8, 0.11, 8), "B3": (12000, 4, 12, 0.08, 7)}
BUILD_COST = {  # first month, costs
    "B1": (1, (0, 90000, 135000, 180000, 270000, 720000, 675000, 675000, 675000, 540000, 540000)),
    "B2": (8, (0, 114000, 256500, 456000, 456000, 427500, 427500, 370500, 342000)),
    "B3": (3, (0, 129600, 194400, 259200, 712800, 712800, 712800, 712800, 712800, 648000, 648000, 518400, 518400)),
}
BASE_PRICE = {
    "B1": (1, (450, 450, 460, 470, 480, 490, 505, 520, 535, 550, 565)),
    "B2": (8, (380, 390, 400, 415, 430, 445, 460, 475, 490)),
    "B3": (3, (540, 540, 550, 560, 570, 580, 590, 605, 615, 625, 635, 645, 655)),
}
PRICE_STEP = (1.2, 1.15, 1.1, 1.05, 1, 0.95, 0.9, 0.85, 0.8)
DEMAND_COEF = (0.1, 0.2, 0.5, 0.8, 1, 1.3, 1.5, 1.8, 2)
SEASON = (1, 1, 1, 0.94, 0.94, 0.95, 1.05, 1.05, 1.08, 1.08, 1.1, 1.2, 1, 1, 1, 0.94)
DEPOSIT = {  # term, months between payments, smallest amount, interest (% per year), compounding, first and last month
    "I": (1, 1, 500, 3.5, 1, 1, 13),
    "III": (3, 3, 1000, 4, 1, 1, 13),
    "VI": (6, 3, 2000, 4.5, 1, 4, 16),
    "XII": (12, 6, 10000, 5, 0, 4, 16),
}
WITHDRAWN = {1: 0, 2: 12500, 8: 36000}  # 3500 in the other months


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(1, T + 2)], description="months and the end")
    tp, tt = gp.Alias(m, "tp", t), gp.Alias(m, "tt", t)
    month = gp.Set(m, "month", domain=t, records=t.toList()[:T])
    b = gp.Set(m, "b", records=list(BUILDINGS), description="buildings")
    n = gp.Set(m, "n", records=[f"n{k}" for k in range(1, 10)], description="price steps")
    d = gp.Set(m, "d", records=list(DEPOSIT), description="deposits")

    area, begin, nominal, ad_effect = (
        gp.Parameter(m, name, domain=b, records=[(k, row[c]) for k, row in BUILDINGS.items()])
        for name, c in (("area", 0), ("begin", 1), ("nominal", 3), ("ad_effect", 4))
    )
    build_cost, base_price = (gp.Parameter(m, name, domain=[b, t]) for name in ("build_cost", "base_price"))
    for parameter, table in ((build_cost, BUILD_COST), (base_price, BASE_PRICE)):
        parameter.setRecords([(k, f"t{first + c}", v) for k, (first, row) in table.items() for c, v in enumerate(row)])
    link = gp.Set(m, "link", domain=[b, t], description="months in which a building is sold")
    link[b, t] = base_price[b, t] > 0
    season = gp.Parameter(m, "season", domain=t, records=[(f"t{k}", v) for k, v in enumerate(SEASON, 1)])
    step = gp.Parameter(m, "step", domain=n, records=[(f"n{k}", v) for k, v in enumerate(PRICE_STEP, 1)])
    coef = gp.Parameter(m, "coef", domain=n, records=[(f"n{k}", v) for k, v in enumerate(DEMAND_COEF, 1)])
    withdrawn = gp.Parameter(
        m, "withdrawn", domain=t, records=[(f"t{k}", WITHDRAWN.get(k, 3500)) for k in range(1, T + 1)]
    )

    limit = gp.Parameter(m, "limit", domain=[b, t, n], description="demand at a price step")
    limit[link[b, t], n] = area[b] * nominal[b] * season[t] * coef[n]
    rate = gp.Parameter(m, "rate", domain=[b, t, n])
    rate[link[b, t], n] = base_price[b, t] * step[n]
    marginal = gp.Parameter(m, "marginal", domain=[b, t, n])
    marginal[b, t, n].where[link[b, t] & (gp.Ord(n) < gp.Card(n))] = (
        (limit[b, t, n.lead(1)] - 1) * rate[b, t, n.lead(1)] - limit[b, t, n] * rate[b, t, n]
    ) / (limit[b, t, n.lead(1)] - limit[b, t, n])
    usable = gp.Set(m, "usable", domain=n, records=n.toList()[:-1])

    term, frequency, smallest, compounding = (
        gp.Parameter(m, name, domain=d, records=[(k, row[c]) for k, row in DEPOSIT.items()])
        for name, c in (("term", 0), ("frequency", 1), ("smallest", 2), ("compounding", 4))
    )
    interest = gp.Parameter(
        m,
        "interest",
        domain=d,
        records=[(k, row[3] / 1200 * row[1]) for k, row in DEPOSIT.items()],
        description="per payment",
    )
    available = gp.Set(
        m,
        "available",
        domain=[t, d],
        records=[(f"t{k}", name) for name, row in DEPOSIT.items() for k in range(row[5], row[6] + 1)],
    )
    age = gp.Ord(t) - gp.Ord(tp)
    active = gp.Set(m, "active", domain=[tp, d, t], description="deposit opened in tp runs or ends in t")
    active[tp, d, t] = available[tp, d] & (age >= 1) & (age <= term[d])
    running = gp.Set(m, "running", domain=[tp, d, t], description="deposit can be changed")
    running[active[tp, d, t]] = month[t] & (age < term[d])
    ends = gp.Set(m, "ends", domain=[tp, d, t])
    ends[active[tp, d, t]] = age == term[d]
    pays = gp.Set(m, "pays", domain=[tp, d, t], description="interest is paid")
    pays[active[tp, d, t]] = gp.math.mod(age, frequency[d]) == 0
    # weight of a change in month tt for the interest of month t (deposits without compounding)
    share = gp.Parameter(m, "share", domain=[d, t, tt])
    share[d, t, tt].where[gp.Ord(tt) < gp.Ord(t)] = 1
    share[d, t, tt].where[(gp.Ord(tt) < gp.Ord(t)) & (gp.Ord(tt) > gp.Ord(t) - frequency[d])] = (
        gp.Ord(tt) / frequency[d]
    )

    sold = gp.Variable(m, "sold", type="positive", domain=[b, t, n], description="area sold up to the demand")
    extra = gp.Variable(m, "extra", type="positive", domain=[b, t, n], description="area sold above the demand")
    sold.up[b, t, n] = limit[b, t, n]
    price = gp.Variable(m, "price", type="binary", domain=[b, t, n], description="price step is chosen")
    price.fx[b, t, "n9"] = 0
    ad = gp.Variable(m, "ad", type="positive", domain=[b, t], description="advertising")
    ad_area = gp.Variable(m, "ad_area", type="positive", domain=[b, t], description="area sold because of advertising")
    is_open = gp.Variable(m, "is_open", type="binary", domain=[t, d])
    deposit = gp.Variable(m, "deposit", type="positive", domain=[t, d])
    refill = gp.Variable(m, "refill", type="positive", domain=[tp, d, t], description="replenishment")
    take = gp.Variable(m, "take", type="positive", domain=[tp, d, t], description="withdrawal")
    accrued = gp.Variable(m, "accrued", domain=[tp, d, t], description="interest")
    account = gp.Variable(m, "account", domain=t, description="money left in a month")

    ad_demand = gp.Equation(m, "ad_demand", domain=[b, t])
    ad_demand[link[b, t]] = (
        ad_area[b, t] == (ad[b, t.lag(1)] * ad_effect[b] / base_price[b, t] * season[t]).where[gp.Ord(t) > 1]
    )
    total_area = gp.Equation(m, "total_area", domain=b)
    total_area[b] = gp.Sum(link[b, t], ad_area[b, t] + gp.Sum(usable[n], sold[b, t, n] + extra[b, t, n])) <= area[b]
    one_price = gp.Equation(m, "one_price", domain=[b, t])
    one_price[link[b, t]] = gp.Sum(n, price[b, t, n]) <= 1
    volume = gp.Equation(m, "volume", domain=[b, t, n])
    volume[link[b, t], usable[n]] = sold[b, t, n] + extra[b, t, n] <= limit[b, t, n.lead(1)] * price[b, t, n]
    ad_volume = gp.Equation(m, "ad_volume", domain=[b, t], description="advertising adds 50 % at most")
    ad_volume[link[b, t]] = (
        ad_area[b, t]
        + gp.Sum(usable[n], sold[b, t, n] + extra[b, t, n] - 1.5 * limit[b, t, n.lead(1)] * price[b, t, n])
        <= 0
    )
    stable = gp.Equation(m, "stable", domain=[b, t], description="the price does not fall")
    stable[b, t].where[link[b, t] & (gp.Ord(t) > begin[b] - 1)] = gp.Sum(n, price[b, t, n] * rate[b, t, n]) >= gp.Sum(
        n, price[b, t.lag(1), n] * rate[b, t.lag(1), n]
    )

    def_accrued = gp.Equation(m, "def_accrued", domain=[tp, d, t])
    def_accrued[tp, d, t].where[active[tp, d, t]] = (
        accrued[tp, d, t]
        == (
            interest[d]
            * (
                deposit[tp, d]
                + gp.Sum(
                    running[tp, d, tt].where[gp.Ord(tt) < gp.Ord(t)],
                    accrued[tp, d, tt].where[compounding[d]]
                    + (share[d, t, tt] * (refill[tp, d, tt] - take[tp, d, tt])).where[~compounding[d]],
                )
            )
        ).where[pays[tp, d, t]]
    )
    first_amount = gp.Equation(m, "first_amount", domain=[t, d])
    first_amount[available[t, d]] = deposit[t, d] >= smallest[d] * is_open[t, d]
    max_take = gp.Equation(m, "max_take", domain=[tp, d, t])
    max_take[tp, d, t].where[running[tp, d, t]] = take[tp, d, t] <= gp.Sum(
        running[tp, d, tt].where[gp.Ord(tt) <= gp.Ord(t)], accrued[tp, d, tt] - take[tp, d, tt]
    )
    balance = gp.Equation(m, "balance", domain=t)
    balance[t] = (
        account[t]
        == gp.Sum(
            link[b, t],
            gp.Sum(usable[n], rate[b, t, n] * sold[b, t, n] + marginal[b, t, n] * extra[b, t, n])
            + ad_area[b, t] * base_price[b, t]
            - build_cost[b, t],
        )
        - gp.Sum(b, ad[b, t]).where[month[t]]
        - gp.Sum(available[t, d], deposit[t, d])
        + gp.Sum(
            ends[tp, d, t],
            deposit[tp, d]
            + gp.Sum(active[tp, d, tt], accrued[tp, d, tt])
            + gp.Sum(running[tp, d, tt], refill[tp, d, tt] - take[tp, d, tt]),
        )
        - gp.Sum(running[tp, d, t], refill[tp, d, t] - take[tp, d, t])
        - withdrawn[t]
    )
    solvent = gp.Equation(m, "solvent", domain=t)
    solvent[t] = gp.Sum(tt.where[gp.Ord(tt) <= gp.Ord(t)], account[tt]) >= 0

    developer = gp.Model(
        m, "developer", equations=m.getEquations(), problem="MIP", sense="max", objective=gp.Sum(t, account[t])
    )
    developer.solve(options=gp.Options(relative_optimality_gap=1e-7, time_limit=300))
    assert developer.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), developer.status
    area_sold = gp.Parameter(m, "area_sold", domain=b)
    area_sold[b] = gp.Sum([link[b, t], n], sold.l[b, t, n] + extra.l[b, t, n])
    return {"objective": developer.objective_value, "area_sold": area_sold.toDict()}


if __name__ == "__main__":
    print(solve())
