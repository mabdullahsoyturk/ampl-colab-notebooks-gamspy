"""Budget of an advertising campaign (authors/mikhail/Advertisement/Advertising_campaign_colab.ipynb).

The effect of an advertisement drops after 10 and after 20 units. AMPL's
piecewise-linear terms are written with one variable per range, which is exact
because the rates decrease. All three objectives of the notebook are solved,
the saved output only has the third. The first one sums over the audience
segments without their shares, so it is five times the number of people; the
port keeps that.
"""

import gamspy as gp

SEGMENTS = ["14-17", "17-25", "25-40", "40-60", "over 60"]
ADS = {  # cost, audience, conversion; shares of the segments; share of city 1; rates of the three ranges
    "TV 0PM-5PM": (1000, 18000, 0.03, (0.07, 0.25, 0.25, 0.27, 0.16), 0.6, (1, 0.9, 0.6)),
    "TV 5PM-10PM": (1200, 25000, 0.03, (0.05, 0.18, 0.32, 0.30, 0.15), 0.7, (1, 0.9, 0.6)),
    "Magazine A": (200, 7000, 0.06, (0.01, 0.05, 0.35, 0.45, 0.14), 0, (1, 0.95, 0.8)),
    "Magazine B": (220, 8000, 0.06, (0.05, 0.18, 0.32, 0.30, 0.15), 0.8, (1, 0.95, 0.8)),
    "Radio A": (200, 11000, 0.05, (0.15, 0.32, 0.18, 0.30, 0.05), 0.8, (1, 0.8, 0.6)),
    "Radio B": (250, 15000, 0.05, (0.14, 0.45, 0.35, 0.05, 0.01), 0.2, (1, 0.8, 0.6)),
    "Subway": (250, 15000, 0.04, (0.16, 0.27, 0.25, 0.25, 0.07), 0, (1, 0.95, 0.6)),
    "WebSite1": (500, 10000, 0.15, (0.05, 0.18, 0.32, 0.30, 0.15), 0.75, (1, 0.9, 0.6)),
    "WebSite2": (400, 7000, 0.14, (0.15, 0.32, 0.18, 0.30, 0.05), 0.8, (1, 0.9, 0.6)),
    "Billboard": (400, 3000, 0.03, (0.05, 0.18, 0.32, 0.30, 0.15), 0, (1, 0.9, 0.8)),
}
MONEY = 50000


def solve():
    m = gp.Container()
    ad = gp.Set(m, "ad", records=list(ADS), description="advertisements")
    tv = gp.Set(m, "tv", domain=ad, records=["TV 0PM-5PM", "TV 5PM-10PM"])
    a = gp.Set(m, "a", records=SEGMENTS, description="segments of the audience")
    c = gp.Set(m, "c", records=["City1", "City2"])
    p = gp.Set(m, "p", records=["1", "2", "3"], description="ranges")
    cost, audience, conversion = (
        gp.Parameter(m, name, domain=ad, records=[(k, row[n]) for k, row in ADS.items()])
        for n, name in enumerate(("cost", "audience", "conversion"))
    )
    share = gp.Parameter(
        m, "share", domain=[ad, a], records=[(k, s, v) for k, r in ADS.items() for s, v in zip(SEGMENTS, r[3])]
    )
    city = gp.Parameter(
        m,
        "city",
        domain=[ad, c],
        records=[(k, s, v) for k, r in ADS.items() for s, v in (("City1", r[4]), ("City2", 1 - r[4]))],
    )
    rate = gp.Parameter(
        m, "rate", domain=[ad, p], records=[(k, n, v) for k, r in ADS.items() for n, v in enumerate(r[5], 1)]
    )

    x = gp.Variable(m, "x", type="positive", domain=[ad, p], description="units in each range")
    x.up[ad, "1"], x.up[ad, "2"] = 10, 10
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum([ad, p], cost[ad] * x[ad, p]) <= MONEY
    budget_tv = gp.Equation(m, "budget_tv")
    budget_tv[...] = gp.Sum([tv, p], cost[tv] * x[tv, p]) >= 0.2 * MONEY

    views = rate[ad, p] * x[ad, p] * audience[ad] * city[ad, c]
    result = {}
    for name, objective in (
        ("total_audience", gp.Sum([ad, p, c, a], views)),
        ("target_audience", gp.Sum([ad, p, c], views * share[ad, "25-40"])),
        ("target_conversion", gp.Sum([ad, p, c], views * share[ad, "25-40"] * conversion[ad])),
    ):
        model = gp.Model(m, name, equations=[budget, budget_tv], problem="LP", sense="max", objective=objective)
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        units = gp.Parameter(m, f"units_{name}", domain=ad)
        units[ad] = gp.Sum(p, x.l[ad, p])
        result[name] = {"objective": model.objective_value, "units": units.toDict()}
    return result


if __name__ == "__main__":
    print(solve())
