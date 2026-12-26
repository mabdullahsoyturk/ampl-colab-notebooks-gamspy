"""Yearly plan of power plants (authors/jpbohorquez/generation_portfolio/generation_portfolio.ipynb).

Four thermal plants, three reservoirs in a cascade, eight run-of-river plants
and four solar plants sell at given prices. Of the scenarios of the notebook,
the data of the first one (S1) are included. solve() returns the year and the
first two days.
"""

import json
from pathlib import Path

import gamspy as gp
import pandas as pd

DATA = Path(__file__).resolve().parents[4] / "data" / "jpbohorquez"
UPSTREAM = [("reservoir1", "reservoir3")]
HM3 = 3600 / 1e6  # water of 1 m3/s in an hour


def portfolio(hours=None):
    technical = json.loads((DATA / "portfolio.json").read_text())
    series = pd.read_csv(DATA / "portfolio_S1.csv.gz").head(hours)
    series.index = [f"h{n}" for n in range(1, len(series) + 1)]

    m = gp.Container()
    t = gp.Set(m, "t", records=series.index, description="hours")

    def table(name):
        part = series.filter(like=f"{name}:").rename(columns=lambda column: column.partition(":")[2])
        part = part.rename_axis("t").reset_index().melt(id_vars="t")
        return part[["variable", "t", "value"]].dropna()  # missing inflows are zero

    limits, renewable = table("max_generation"), table("renewable_resource")
    hydro_names, dams = list(technical["efficiency"]), list(technical["reservoir_cap"])
    g = gp.Set(m, "g", records=[*technical["ramps"], *hydro_names, *renewable["variable"].unique()])
    up = gp.Alias(m, "up", g)
    thermal = gp.Set(m, "thermal", domain=g, records=list(technical["ramps"]))
    hydro = gp.Set(m, "hydro", domain=g, records=hydro_names)
    dam = gp.Set(m, "dam", domain=g, records=dams, description="plants with a reservoir")
    above = gp.Set(m, "above", domain=[g, up], records=UPSTREAM, description="up lies upstream of g")
    price = gp.Parameter(m, "price", domain=t, records=series["market_price"].reset_index())
    cost = gp.Parameter(m, "cost", domain=[g, t], records=table("marginal_cost"))
    inflow = gp.Parameter(m, "inflow", domain=[g, t], records=table("inflows"))
    limit = gp.Parameter(m, "limit", domain=[g, t], records=pd.concat([limits, renewable]))
    efficiency = gp.Parameter(
        m, "efficiency", domain=g, records=[(k, v[0]) for k, v in technical["efficiency"].items()]
    )
    volume = gp.Parameter(m, "volume", domain=g, records=[(k, v[0]) for k, v in technical["reservoir_cap"].items()])
    ramp_up, ramp_down = (
        gp.Parameter(m, name, domain=g, records=[(k, v[c]) for k, v in technical["ramps"].items()])
        for c, name in enumerate(("ramp_up", "ramp_down"))
    )
    penalty = 2.5 * series["market_price"].max()

    generation = gp.Variable(m, "generation", type="positive", domain=[g, t], description="MW")
    generation.up[g, t].where[thermal[g] | dam[g] | ~hydro[g]] = limit[g, t]
    storage = gp.Variable(m, "storage", type="positive", domain=[g, t], description="hm3")
    storage.up[g, t] = volume[g]
    storage.fx[dam[g], t].where[gp.Ord(t) == gp.Card(t)] = 0.7 * volume[g]
    turbine = gp.Variable(m, "turbine", type="positive", domain=[g, t], description="m3/s")
    spill = gp.Variable(m, "spill", type="positive", domain=[g, t], description="m3/s")

    reservoir = gp.Equation(m, "reservoir", domain=[g, t])
    reservoir[dam[g], t] = storage[g, t] == storage[g, t.lag(1)] + 0.7 * volume[g] * gp.Number(1).where[
        gp.Ord(t) == 1
    ] + HM3 * (inflow[g, t] + gp.Sum(above[g, up], turbine[up, t] + spill[up, t]) - turbine[g, t] - spill[g, t])
    river = gp.Equation(m, "river", domain=[g, t], description="run-of-river plants")
    river[hydro[g], t].where[~dam[g]] = turbine[g, t] + spill[g, t] <= inflow[g, t]
    from_flow = gp.Equation(m, "from_flow", domain=[g, t])
    from_flow[hydro[g], t] = generation[g, t] == efficiency[g] * turbine[g, t]
    faster = gp.Equation(m, "faster", domain=[g, t])
    faster[thermal[g], t].where[gp.Ord(t) > 1] = generation[g, t] - generation[g, t.lag(1)] <= ramp_up[g]
    slower = gp.Equation(m, "slower", domain=[g, t])
    slower[thermal[g], t].where[gp.Ord(t) > 1] = generation[g, t.lag(1)] - generation[g, t] <= ramp_down[g]

    profit = gp.Sum([g, t], (price[t] - cost[g, t]) * generation[g, t]) - penalty * gp.Sum(
        [hydro[g], t], efficiency[g] * spill[g, t]
    )
    plants = gp.Model(m, "plants", equations=m.getEquations(), problem="LP", sense="max", objective=profit)
    plants.solve(solver_options={"lpmethod": 4, "threads": 4})
    assert plants.status == gp.ModelStatus.OptimalGlobal, plants.status
    return {"objective": plants.objective_value}


def solve():
    year = portfolio()
    return {"year": year, "year_musd": round(year["objective"] / 1e6, 2), "two_days": portfolio(hours=48)}


if __name__ == "__main__":
    print(solve())
