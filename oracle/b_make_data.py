"""Write the instance files in data/ that come from the notebooks in authors/.

    python oracle/b_make_data.py <checkout of ampl/colab.ampl.com>

Random instances are drawn with the generators and seeds of the notebooks.
"""

import contextlib
import io
import json
import os
import random
import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
from amplpy import AMPL

ROOT = Path(__file__).resolve().parent.parent
AUTHORS = Path(sys.argv[1]).resolve() / "authors"


def cells(path, *numbers, strip="\0"):
    """Run some code cells of a notebook that do not need AMPL (up to the text `strip`) and return their namespace."""
    source = json.loads((AUTHORS / path).read_text())["cells"]
    space = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for number in numbers:
            exec("".join(source[number]["source"]).partition(strip)[0], space)
    return space


def write(path, value):
    target = ROOT / "data" / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value) + "\n")


def tsplib():
    result = {}
    for name in ("a280", "ulysses22"):
        text = (AUTHORS / f"mapgccv/callbacks/tsp_inputs/{name}.tsp").read_text()
        rows = re.findall(r"^\s*\d+\s+([-\d.]+)\s+([-\d.]+)\s*$", text, flags=re.M)
        result[name] = [[float(x), float(y)] for x, y in rows]
    write("mapgccv/tsplib.json", result)


def nfl():
    space = cells("marcos-dv/educational/NFL_Team_Rating.ipynb", 8)
    write("marcos-dv/nfl_2015.json", {"teams": space["team_label"], "games": space["p"]})


def p_median():
    space = cells("marcos-dv/location/p_median.ipynb", 5)
    result = {}
    for n_customers, n_facilities, p in ((50, 8, 4), (21, 7, 3)):
        instance = space["PMedianInstance"](n_customers, n_facilities, p)
        result[f"{n_customers}x{n_facilities}"] = {
            "p": p,
            "customers": instance.customer_coordinates,
            "facilities": instance.facility_coordinates,
        }
    write("marcos-dv/p_median.json", result)


def pizza():
    folder = AUTHORS / "marcos-dv/hashcode/input_data"
    result = {}
    for name in ("a_an_example", "b_basic", "c_coarse"):
        lines = (folder / f"{name}.in.txt").read_text().splitlines()[1:]
        preferences = [line.split()[1:] for line in lines if line.strip()]
        result[name[0]] = {"likes": preferences[::2], "dislikes": preferences[1::2]}
    write("marcos-dv/pizza.json", result)


def unit_commitment():
    result = {}
    for name, path in (("small", "miscellaneous/emulate_multiobjective"), ("large", "miscellaneous/snapshot")):
        space = cells(f"marcos-dv/{path}.ipynb", 6)
        result[name] = {"generators": space["generators_data"].to_dict("index"), "demand": space["demand"].tolist()}
    write("marcos-dv/unit_commitment.json", result)


def avocado():
    """Only the coefficients fitted by the notebook are kept, not the Kaggle table."""
    source = json.loads((AUTHORS / "marcos-dv/miscellaneous/predict_avocado.ipynb").read_text())["cells"]
    space = {}
    for number in (4, 6, 10):
        code = "".join(source[number]["source"])
        exec(re.sub(r"https://raw\S*/authors", str(AUTHORS), code), space)
    write("marcos-dv/avocado.json", json.loads(json.dumps(space["parameters"], default=float)))


def small_unit_commitment():
    """Every eighth thermal unit and two wind farms of the pglib-uc instance for 12 hours, with a scaled demand."""
    data = json.loads((ROOT / "data/nfbvs/rts_gmlc_2020-02-09.json").read_text())
    thermal = {k: data["thermal_generators"][k] for k in sorted(data["thermal_generators"])[::8]}
    renewable = {k: v for k, v in data["renewable_generators"].items() if "WIND" in k}
    renewable = {k: renewable[k] for k in sorted(renewable)[:2]}
    for row in renewable.values():
        for key in ("power_output_minimum", "power_output_maximum"):
            row[key] = row[key][:12]
    scale = 1.1 * sum(row["power_output_t0"] for row in thermal.values()) / data["demand"][0]
    demand, reserves = ([round(scale * v, 2) for v in data[key][:12]] for key in ("demand", "reserves"))
    small = {"time_periods": 12, "demand": demand, "reserves": reserves}
    write("nfbvs/pglib_uc_small.json", small | {"thermal_generators": thermal, "renewable_generators": renewable})


def portfolios():
    """The notebooks have a switch for synthetic prices; the seed comes from the tickers (zlib.crc32)."""
    os.environ["COLAB_SYNTHETIC_DATA"] = "1"
    for name in ("yfinance", "seaborn"):
        sys.modules[name] = MagicMock()
    names = {number: next((AUTHORS / "mukeshwaran").glob(f"Notebook_{number}_*")).name for number in range(1, 5)}

    for number, numbers, key in (
        (1, (5, 7, 9, 11, 15, 17, 27, 29), "COMMODITIES"),
        (3, (5, 7, 9, 11, 13, 29, 31), "SECTOR_ETFS"),
    ):
        space = cells(f"mukeshwaran/{names[number]}", *numbers)
        columns = {"tickers": space[key], "mean": space["mean_returns"], "covariance": space["cov_matrix"]}
        write(
            f"mukeshwaran/notebook_{number}.json", {k: v if k == "tickers" else v.tolist() for k, v in columns.items()}
        )

    space = cells(f"mukeshwaran/{names[2]}", 4, 6, 7, 9, 11, 13, 15, 45, 47)
    data = space["create_training_data"](space["stock_data"], space["z_scores"], space["STOCK_PAIRS"], num_samples=20)
    write(
        "mukeshwaran/notebook_2.json", {pair: [[float(v) for v in row] for row in rows] for pair, rows in data.items()}
    )

    space = cells(f"mukeshwaran/{names[4]}", 5, 7, 21, 23)
    returns = space["returns"]
    write("mukeshwaran/notebook_4.json", {"tickers": list(returns.columns), "returns": returns.to_numpy().tolist()})


def routing():
    """Random instance for the vehicle routing notebook, numpy generator with seed 5."""
    rng = np.random.default_rng(5)
    xy = rng.uniform(0, 100, (9, 2))
    distance = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1).round(3)
    early = np.concatenate(([0], rng.integers(0, 150, 8)))
    data = {
        "vehicles": 3,
        "capacity": 30,
        "autonomy": 300,
        "revenue": [0, *rng.integers(60, 120, 8).tolist()],
        "demand": [0, *rng.integers(3, 12, 8).tolist()],
        "early": early.tolist(),
        "late": [1000, *(early[1:] + rng.integers(150, 300, 8)).tolist()],
        "distance": distance.tolist(),
    }
    write("marcos-dv/vrp_fptw.json", data)


def warehouses():
    """The notebook draws the coordinates without a seed; here random.seed(1) comes first."""
    random.seed(1)
    space = cells("marcos-dv/supply_chain/warehouse_location.ipynb", 6, strip="# Load data into AMPL")
    names = {"farms": "coordinates_F", "centers": "coordinates_S", "plant": "coordinates_Plant"}
    write("marcos-dv/warehouse_location.json", {key: space[name] for key, name in names.items()})


def pool():
    """Weights drawn by AMPL's Uniform with its default seed."""
    ampl = AMPL()
    ampl.eval("param w {i in 1..1200} := 10 + floor(Uniform(0,500)) mod 200;")
    write("marcos-dv/solution_pool.json", [int(ampl.param["w"][i]) for i in range(1, 1201)])


def refinery():
    """Data of the refinery notebooks, with shares instead of percentages and one table for the four units."""
    folder = AUTHORS / "mikhail" / "Petroleum_refining"

    def convert(ampl, percent, capacity, crude, ratio):
        value = {p.name(): p for p in (q for _, q in ampl.get_parameters())}
        table = {name: p.to_dict() for name, p in value.items() if p.indexarity()}
        single = {name: p.value() for name, p in value.items() if not p.indexarity()}
        units = {"distill": "D_MODE", "reform": "R_MODE", "crack": "CR_MODE", "lube": "L_MODE"}
        result = {
            "modes": [
                [unit, mode, table[f"{unit}_{capacity}"][mode]]
                + [table[f"{unit}_Equipment_Setup_{column}"][mode] for column in ("Period", "Cost")]
                for unit, modes in units.items()
                for mode in sorted(ampl.set[modes])
            ],
            "costs": [
                [*key, cost, table[f"{unit}_Waste_Cost"][key]]
                for unit in units
                for key, cost in table[f"{unit}_Cost"].items()
            ],
            "yields": [[*key, v] for unit in units for key, v in table[f"{unit}_Yield"].items()],
            "lube_limit": single["lube_limit_Max"],
            "crude_max": table[crude],
            "crude_cost": [[*key, v] for key, v in table["crude_Cost"].items()],
            "blending": sorted(ampl.set["BLENDING"]),
            "octane": table["Intermed_Octane"],
            "vapor": table["Intermed_VaporPressure"],
            "fuel_share": {i: ratio(v) for i, v in table["prod_FuelOil_Ratio"].items()},
            "octane_min": table["prod_Octane_Min"],
            "vapor_max": table["prod_VaporPressure_Max"],
            "premium_share": single["prod_Premium_Regular_Gas_Min"] / percent,
            "products": [
                [p, table["blending_Cost"][p], table["storage_Capacity"][p], table["storage_Cost"][p]]
                + [table["storage_Waste"][p] / percent, table["delivery_Cost"][p, "Station1"]]
                for p in sorted(ampl.set["PROD"])
            ],
            "demand": [[*key, v] for key, v in table["seasonal_Base_Demand"].items()],
            "price": [[*key, v] for key, v in table["seasonal_Base_Price"].items()],
            "price_steps": [v / 100 + 1 if percent == 100 else v for v in table["price_nStep_Value"].values()],
            "demand_steps": [v / 100 + 1 if percent == 100 else v for v in table["demand_nStep_Value"].values()],
            "shutdown_cost": single["plant_Shutdown_Cost"],
            "fixed_cost": single["plant_Const_Cost"],
            "initial_cash": single["initial_Cash"],
            "discount": single["discount_Rate"] / percent / 12,
            "loans": [
                [name, table["loan"][name, "interest"] / percent / 12, table["loan"][name, "Max_Money"]]
                for name in ampl.set["LOANS"]
            ],
        }
        assert single["plant_Shutdown_Period"] == 1 and list(ampl.set["STAT"]) == ["Station1"]
        return result

    def load(name, cell):
        source = json.loads((folder / name).read_text())["cells"]
        ampl = AMPL()
        ampl.eval("".join(source[cell]["source"]).partition("\n")[2])
        return ampl, source

    ampl, source = load("oil_refining.ipynb", 16)
    space = {"ampl": ampl, "pd": pd, "json": json, "data_filename": folder / "data.json"}
    exec("".join(source[20]["source"]), space)
    result = {"oil_refining": convert(ampl, 100, "Max_capacity", "crude_Max_capacity", float)}
    ampl, _ = load("oil_refining_ampl_only.ipynb", 16)
    ampl.read_data(str(folder / "oil_refining.dat"))
    result["oil_refining_ampl_only"] = convert(ampl, 1, "Cap_Max", "crude_Max", lambda v: 1 / v)
    write("mikhail/refinery.json", result)


def project():
    frame = pd.read_csv(AUTHORS / "mikhail/Project_management/tasks.csv")
    columns = ["N", "Cost", "Duration", "ExtraMoney", "MaxDays", "Risk", "Predecessors", "Addiction", "Days"]
    write("mikhail/project.json", json.loads(frame[columns].to_json(orient="values")))


def retail():
    prices = pd.read_csv(AUTHORS / "mikhail/Retail/Price.csv").round(2)
    sales = pd.read_csv(AUTHORS / "mikhail/Retail/Retail.csv")
    assert not sales.duplicated(["prod_id", "week"]).any()
    value = {
        "prices": {str(int(row.iloc[0])): list(row.iloc[1:]) for _, row in prices.iterrows()},
        "demand": [[str(p), int(w), int(d)] for p, w, d in zip(sales["prod_id"], sales["week"], sales["demand"])],
    }
    write("mikhail/retail.json", value)


def staff():
    """Pharmacies without their addresses, with the distances computed by the notebook."""
    folder = AUTHORS / "mikhail/StaffChain"
    places = pd.read_csv(folder / "Pharmacies.csv", sep=";")
    people = pd.read_csv(folder / "Employees.csv", sep=";")
    sales = pd.read_csv(folder / "Sales.csv", sep=";")
    space = {"df": places, "ampl": MagicMock()}
    source = json.loads((folder / "staff_schedule.ipynb").read_text())["cells"][15]["source"]
    exec("".join(source), space)
    columns = ["SoldPerHour", "ReplaceDistance", "SalaryPerHour", "VacationStartPeriod", "VacationDuration"]
    value = {
        "pharmacies": {
            str(r["Pharmacy_id"]): [int(r["OpenTime"]), int(r["Work period, hours"])] for _, r in places.iterrows()
        },
        "distance": [[str(a), str(b), v] for (a, b), v in space["distance_dict"].items()],
        "employees": [
            [str(int(r["Employee_id"])), str(int(r["Pharmacy_id"])), *r[columns]] for _, r in people.iterrows()
        ],
        "sales": [
            [str(int(r.iloc[0])), int(r.iloc[1]), int(r.iloc[2]), r.iloc[3], r.iloc[4]] for _, r in sales.iterrows()
        ],
    }
    write("mikhail/staff.json", value)


def colombia():
    """Bids of one day of the Colombian market, in the form in which the notebook gives them to AMPL."""
    folder = AUTHORS / "jpbohorquez/uc-colombia"
    technical = pd.read_excel(folder / "technical_params.xlsx", sheet_name=None, index_col=0)
    system = cells("jpbohorquez/uc-colombia/unit_commitment_colombia.ipynb", 22)["dct_data"]
    bids = pd.read_excel(folder / "bids_20250513.xlsx", sheet_name="bids").set_index("plant")
    hours = [f"h{h}" for h in range(1, 25)]

    def rows(code):
        return {k: list(row) for k, row in bids[bids["code"] == code][hours].iterrows()}

    result = {
        "output": rows("D"),
        "price": {k: row[0] / 1000 for k, row in rows("P").items()},
        "start_cost": {k: row[0] / 1000 for k, row in rows("PAPF").items()},
        "reserve": {k: [v / 2 for v in row] for k, row in rows("AGCP").items()},
        "initial": pd.read_excel(folder / "bids_20250513.xlsx", sheet_name="ci", index_col=0).T.to_dict("list"),
        "ramps": technical["ramps"].T.to_dict("list"),
        "times": technical["min_up_down_times"].T.to_dict("list"),
        "min_output": technical["min_tec"]["min_output"].to_dict(),
        "demand": system["demand"],
        "requirement": system["reserve_up_requirement"],
    }
    assert set(result["output"]) == set(bids.index)
    assert system["reserve_up_requirement"] == system["reserve_down_requirement"]
    write("jpbohorquez/colombia.json", result)


GZIP = {"method": "gzip", "mtime": 0}


def battery():
    sheets = pd.read_excel(AUTHORS / "jpbohorquez/bess/bess_input.xlsx", sheet_name=None)
    unused = ["TIME", "weekday_type", "hour", "date_time", "date", "day_of_year"]
    series = sheets["Time_Series"].drop(columns=unused).rename(columns={"time_month_map": "month"})
    series.to_csv(ROOT / "data/jpbohorquez/bess.csv.gz", index=False, compression=GZIP)
    single = {k: v for name in ("CP_Programs", "Battery", "Solar") for k, v in sheets[name].iloc[0].items()}
    rates = sheets["Rates"].set_index("MONTHS")
    write("jpbohorquez/bess.json", single | {name: rates[name].tolist() for name in ("demand_rate", "energy_rate")})


def generation_portfolio():
    """Scenario S1, rounded to four decimals as in the notebook, one row per hour."""
    folder = AUTHORS / "jpbohorquez/generation_portfolio"
    sheets = pd.read_excel(folder / "data_S1.xlsx", sheet_name=None)
    frames = [sheets["market_price"].set_index("period").round(4)]
    for name in ("marginal_cost", "inflows", "renewable_resource", "max_generation"):
        frame = sheets[name].round(4)
        generator = next(column for column in frame if column.endswith("_gen"))
        frames.append(frame.pivot(index="period", columns=generator, values=name).add_prefix(f"{name}:"))
    pd.concat(frames, axis=1).to_csv(ROOT / "data/jpbohorquez/portfolio_S1.csv.gz", index=False, compression=GZIP)
    technical = pd.read_excel(folder / "technical_data.xlsx", sheet_name=None, index_col=0)
    write("jpbohorquez/portfolio.json", {k: v.round(4).T.to_dict("list") for k, v in technical.items()})


def frontier():
    """Synthetic returns and covariances from a model with three factors."""
    rng = np.random.default_rng(1)
    loadings = rng.normal(0.007, 0.004, (12, 3))
    cov = loadings @ loadings.T + np.diag(rng.uniform(5e-5, 3e-4, 12))
    write(
        "mapgccv/frontier.json", {"mu": rng.uniform(0.0008, 0.0022, 12).round(6).tolist(), "cov": cov.round(9).tolist()}
    )


if __name__ == "__main__":
    selected = sys.argv[2:]
    for make in (
        tsplib,
        nfl,
        p_median,
        pizza,
        unit_commitment,
        avocado,
        small_unit_commitment,
        portfolios,
        routing,
        warehouses,
        pool,
        refinery,
        project,
        retail,
        staff,
        colombia,
        battery,
        generation_portfolio,
        frontier,
    ):
        if not selected or make.__name__ in selected:
            make()
