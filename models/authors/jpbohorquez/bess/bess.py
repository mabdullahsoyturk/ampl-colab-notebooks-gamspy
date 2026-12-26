"""Battery and solar panels of a factory, three market cases (authors/jpbohorquez/bess/bess.ipynb).

Case 1 has no solar panels and no markets, case 2 adds the panels and the sale
of surplus energy, and case 3 frequency regulation. solve() returns the full
year of case 2, which the notebook solves to optimality (case 3 stops at a gap
of 9 %), and the first five days of the three cases.

The limits of the regulation capacity follow the AMPL code; the text of the
notebook has the square root of the efficiency on the other side.
"""

import json
import math
from pathlib import Path

import gamspy as gp
import pandas as pd

DATA = Path(__file__).resolve().parents[4] / "data" / "jpbohorquez"
UP_MARKETS = ("tso_flex_up_price", "tso_flex_down_price", "reg_d_up", "reg_d_down")


def battery(case, hours=8760, gap=0.0):
    data = json.loads((DATA / "bess.json").read_text())
    series = pd.read_csv(DATA / "bess.csv.gz").head(hours)
    series.index = [f"h{n}" for n in range(1, len(series) + 1)]
    power, energy = data["battery_power"], data["battery_energy"]
    solar_capacity = 0 if case == 1 else data["solar_capacity"]
    root = math.sqrt(data["efficiency"])
    low, high = data["min_soc_pct"] * energy, data["max_soc_pct"] * energy
    initial = data["initial_soc_pct"] * energy

    m = gp.Container()
    t = gp.Set(m, "t", records=series.index, description="hours")
    months = sorted(series["month"].unique())
    k = gp.Set(m, "k", records=[f"m{n}" for n in months], description="months")
    in_month = gp.Set(m, "in_month", domain=[t, k], records=[(h, f"m{n}") for h, n in series["month"].items()])

    def hourly(name, values):
        return gp.Parameter(m, name, domain=t, records=values.reset_index())

    load = hourly("load", series["site_electric_load"])
    solar = hourly("solar", series["solar_production_profile"] * solar_capacity)
    market = hourly("market", series["tso_energy_price"] / 1000)
    up_price, down_price, up_signal, down_signal = (hourly(name, series[name]) for name in UP_MARKETS)
    energy_rate, demand_rate = (
        gp.Parameter(m, name, domain=k, records=[(f"m{n}", data[name][n - 1]) for n in months])
        for name in ("energy_rate", "demand_rate")
    )
    baseline = gp.Parameter(m, "baseline", domain=k, description="peak without battery")
    baseline[k] = gp.Smax(in_month[t, k], load[t])
    # yearly charge per kW in the hour of the peak of the transmission and of the distribution grid
    peak = {name: series.index[series[name] == series[name].max()][-1] for name in ("tso_load", "dso_load")}
    peak_rate = gp.Parameter(m, "peak_rate", domain=t)
    peak_rate[t] = (
        12 * data["cp_tso_rate_kw"] * gp.Number(1).where[t.sameAs(peak["tso_load"])]
        + 12 * data["cp_dso_rate_kw"] * gp.Number(1).where[t.sameAs(peak["dso_load"])]
    )
    price = gp.Parameter(m, "price", domain=t, description="saving per kWh")
    price[t] = market[t] + gp.Sum(in_month[t, k], energy_rate[k]) + peak_rate[t]

    charge = gp.Variable(m, "charge", type="positive", domain=t)
    discharge = gp.Variable(m, "discharge", type="positive", domain=t)
    charging = gp.Variable(m, "charging", type="binary", domain=t)
    discharging = gp.Variable(m, "discharging", type="binary", domain=t)
    stored = gp.Variable(m, "stored", type="positive", domain=t)
    stored.lo[t], stored.up[t] = low, high
    net = gp.Variable(m, "net", type="positive", domain=t, description="load of the grid")
    export = gp.Variable(m, "export", type="positive", domain=t)
    export.up[t] = 0 if case == 1 else solar[t]
    flex_up = gp.Variable(m, "flex_up", type="positive", domain=t)
    flex_down = gp.Variable(m, "flex_down", type="positive", domain=t)
    flex_up.up[t] = flex_down.up[t] = power if case == 3 else 0
    monthly_peak = gp.Variable(m, "monthly_peak", type="positive", domain=k)

    before = stored[t.lag(1)] + initial * gp.Number(1).where[gp.Ord(t) == 1]
    one_state = gp.Equation(m, "one_state", domain=t)
    one_state[t] = charging[t] + discharging[t] <= 1
    charge_limit = gp.Equation(m, "charge_limit", domain=t)
    charge_limit[t] = charge[t] <= power * charging[t]
    discharge_limit = gp.Equation(m, "discharge_limit", domain=t)
    discharge_limit[t] = discharge[t] <= power * discharging[t]
    balance = gp.Equation(m, "balance", domain=t)
    balance[t] = stored[t] == before + root * charge[t] - discharge[t] / root
    net_load = gp.Equation(m, "net_load", domain=t)
    net_load[t] = net[t] == load[t] - solar[t] - discharge[t] + charge[t] + export[t]
    track_peak = gp.Equation(m, "track_peak", domain=[t, k])
    track_peak[in_month[t, k]] = monthly_peak[k] >= net[t]
    equations = [one_state, charge_limit, discharge_limit, balance, net_load, track_peak]
    if case == 3:
        up_limit = gp.Equation(m, "up_limit", domain=t)
        up_limit[t] = flex_up[t] <= (before - low) / root
        down_limit = gp.Equation(m, "down_limit", domain=t)
        down_limit[t] = flex_down[t] <= (high - before) * root
        up_call = gp.Equation(m, "up_call", domain=t)
        up_call[t] = discharge[t] >= up_signal[t] * flex_up[t]
        down_call = gp.Equation(m, "down_call", domain=t)
        down_call[t] = charge[t] >= -down_signal[t] * flex_down[t]
        equations += [up_limit, down_limit, up_call, down_call]

    fixed_cost = data["battery_fixed_om"] * energy + data["solar_fixed_om"] * solar_capacity
    value = (
        gp.Sum(
            t,
            (load[t] - net[t]) * price[t]
            + export[t] * market[t]
            + (flex_up[t] * up_price[t] + flex_down[t] * down_price[t]) / 1000,
        )
        + gp.Sum(k, (baseline[k] - monthly_peak[k]) * demand_rate[k])
        - fixed_cost
    )
    plant = gp.Model(m, "plant", equations=equations, problem="MIP", sense="max", objective=value)
    plant.solve(options=gp.Options(relative_optimality_gap=gap, time_limit=100), solver_options={"threads": 4})
    assert plant.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), plant.status
    assert plant.solve_status == gp.SolveStatus.NormalCompletion, plant.solve_status
    return {"objective": plant.objective_value}


def solve():
    short = {f"case_{case}": battery(case, hours=120) for case in (1, 2, 3)}
    return {"year_case_2": battery(2, gap=1e-6)} | short


if __name__ == "__main__":
    print(solve())
