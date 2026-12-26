"""Operation of a green hydrogen facility over a day (authors/eduardosalaz/hydrogen/hydrogen_operations.ipynb).

The piecewise-linear efficiency curve, <<breakpoints; slopes>> in AMPL, is written with SOS2 variables. The wind
generation is random in the notebook (NumPy seed 42) and stored in data/hydrogen_operations.json.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "hydrogen_operations.json"
KG_PER_MWH = 1000 / 33.33  # at an efficiency of 1
OXYGEN_VALUE = 8 * 0.05  # kg O2 per kg H2 times $ per kg O2
CONTRACT_PRICE, PENALTY_PRICE = 3.0, 5.0
STORAGE_CAPACITY, MIN_STORAGE, INITIAL_STORAGE = 500, 50, 0
STORAGE_LOSS = 0.001
GRID_LIMIT = 5
EXPORT_PRICE = 0.9
GREEN_SHARE = 0.9


def solve():
    data = json.loads(DATA.read_text())
    hours = [f"h{n}" for n in range(1, 25)]
    m = gp.Container()
    t = gp.Set(m, "t", records=hours, description="hours")
    tt = gp.Alias(m, "tt", t)
    u = gp.Set(m, "u", records=list(data["units"]), description="electrolyzers")
    s = gp.Set(m, "s", records=[f"b{n}" for n in range(1, 6)], description="breakpoints of the efficiency curve")
    hourly = {name: gp.Parameter(m, name, domain=t, records=list(zip(hours, v))) for name, v in data["hours"].items()}
    names = data["units"]["Large"]
    unit = {n: gp.Parameter(m, n, domain=u, records=[(k, d[n]) for k, d in data["units"].items()]) for n in names}
    points = [(k, f"b{n}", x, x * e) for k, curve in data["curve"].items() for n, (x, e) in enumerate(curve, 1)]
    load_at = gp.Parameter(m, "load_at", domain=[u, s], records=[r[:3] for r in points])
    output_at = gp.Parameter(m, "output_at", domain=[u, s], records=[(*r[:2], r[3]) for r in points])
    capacity = unit["capacity"]

    on, startup, shutdown = (
        gp.Variable(m, name, type="binary", domain=[u, t]) for name in ("on", "startup", "shutdown")
    )
    weight = gp.Variable(m, "weight", type="sos2", domain=[u, t, s], description="weight of a breakpoint")
    load, power, h2 = (gp.Variable(m, name, type="positive", domain=[u, t]) for name in ("load", "power", "h2"))
    grid_import, grid_export, used, curtailed, base, contract, spot, shortfall = (
        gp.Variable(m, name, type="positive", domain=t)
        for name in ("grid_import", "grid_export", "used", "curtailed", "base", "contract", "spot", "shortfall")
    )
    grid_import.up[t], grid_export.up[t] = GRID_LIMIT, GRID_LIMIT
    base.up[t], spot.up[t] = hourly["base_demand"][t], hourly["spot_liquidity"][t]
    level = gp.Variable(m, "level", domain=t, description="hydrogen in storage (kg)")
    level.lo[t], level.up[t] = MIN_STORAGE, STORAGE_CAPACITY

    power_balance = gp.Equation(m, "power_balance", domain=t)
    power_balance[t] = gp.Sum(u, power[u, t]) + grid_export[t] == used[t] + grid_import[t]
    renewables = gp.Equation(m, "renewables", domain=t)
    renewables[t] = used[t] + curtailed[t] == hourly["solar_generation"][t] + hourly["wind_generation"][t]
    power_def = gp.Equation(m, "power_def", domain=[u, t])
    power_def[u, t] = power[u, t] == capacity[u] * load[u, t]
    load_lower = gp.Equation(m, "load_lower", domain=[u, t])
    load_lower[u, t] = load[u, t] >= unit["min_load"][u] * on[u, t]
    load_upper = gp.Equation(m, "load_upper", domain=[u, t])
    load_upper[u, t] = load[u, t] <= on[u, t]
    convexity = gp.Equation(m, "convexity", domain=[u, t])
    convexity[u, t] = gp.Sum(s, weight[u, t, s]) == 1
    load_curve = gp.Equation(m, "load_curve", domain=[u, t])
    load_curve[u, t] = load[u, t] == gp.Sum(s, load_at[u, s] * weight[u, t, s])
    h2_curve = gp.Equation(m, "h2_curve", domain=[u, t])
    h2_curve[u, t] = h2[u, t] == KG_PER_MWH * capacity[u] * gp.Sum(s, output_at[u, s] * weight[u, t, s])

    transition = gp.Equation(m, "transition", domain=[u, t])
    transition[u, t] = on[u, t] - on[u, t.lag(1)] == startup[u, t] - shutdown[u, t]
    one_event = gp.Equation(m, "one_event", domain=[u, t])
    one_event[u, t] = startup[u, t] + shutdown[u, t] <= 1
    min_up = gp.Equation(m, "min_up", domain=[u, t])
    recent = (tt.ord <= t.ord) & (tt.ord > t.ord - unit["min_uptime"][u])
    min_up[u, t] = gp.Sum(tt.where[recent], startup[u, tt]) <= on[u, t]
    min_down = gp.Equation(m, "min_down", domain=[u, t])
    recent = (tt.ord <= t.ord) & (tt.ord > t.ord - unit["min_downtime"][u])
    min_down[u, t] = gp.Sum(tt.where[recent], shutdown[u, tt]) <= 1 - on[u, t]
    allowance = unit["ramp_limit"][u] + capacity[u] * (2 - on[u, t] - on[u, t.lag(1)])
    ramp_up = gp.Equation(m, "ramp_up", domain=[u, t])
    ramp_up[u, t].where[~t.first] = power[u, t] - power[u, t.lag(1)] <= allowance
    ramp_down = gp.Equation(m, "ramp_down", domain=[u, t])
    ramp_down[u, t].where[~t.first] = power[u, t.lag(1)] - power[u, t] <= allowance

    storage = gp.Equation(m, "storage", domain=t)
    before = (1 - STORAGE_LOSS) * level[t.lag(1)] + gp.Number(INITIAL_STORAGE).where[t.first]
    storage[t] = level[t] == before + gp.Sum(u, h2[u, t]) - base[t] - contract[t] - spot[t]
    contracts = gp.Equation(m, "contracts", domain=t)
    contracts[t] = contract[t] + shortfall[t] == hourly["contract_demand"][t]
    green = gp.Equation(m, "green")
    green[...] = (1 - GREEN_SHARE) * gp.Sum(t, used[t]) >= GREEN_SHARE * gp.Sum(t, grid_import[t])
    production = gp.Equation(m, "production")
    production[...] = gp.Sum([u, t], h2[u, t]) >= 0.8 * gp.Sum(t, hourly["contract_demand"][t])

    electricity, h2_price = hourly["electricity_price"], hourly["h2_spot_price"]
    profit = (
        gp.Sum(t, CONTRACT_PRICE * contract[t] + h2_price[t] * (spot[t] + 0.9 * base[t]))
        + OXYGEN_VALUE * gp.Sum([u, t], h2[u, t])
        + gp.Sum(t, electricity[t] * (EXPORT_PRICE * grid_export[t] - grid_import[t]))
        - gp.Sum([u, t], unit["startup_cost"][u] * startup[u, t] + unit["shutdown_cost"][u] * shutdown[u, t])
        - PENALTY_PRICE * gp.Sum(t, shortfall[t])
    )
    model = gp.Model(m, "hydrogen", equations=m.getEquations(), problem="MIP", sense="max", objective=profit)
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "h2_produced": sum(h2.toDict().values()),
        "contract_delivered": sum(contract.toDict().values()),
    }


if __name__ == "__main__":
    print(solve())
