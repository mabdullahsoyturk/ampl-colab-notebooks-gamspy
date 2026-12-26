"""Freeze the instances that the upstream notebooks generate with seeded random numbers in data/.

    python oracle/a_make_data.py <checkout of ampl/colab.ampl.com>

The cells that define the data are executed unmodified.
"""

import json
import os
import sys
from pathlib import Path

os.environ["COLAB_SYNTHETIC_DATA"] = "1"

from a_notebook import run  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
UPSTREAM = Path(sys.argv[1]).resolve()
PRACTICE = UPSTREAM / "authors/glebbelov/modeling-practice"
CSV = ("https://raw.githubusercontent.com/ampl/colab.ampl.com/master", str(UPSTREAM))


def write(name, data):
    (DATA / name).write_text(json.dumps(data) + "\n")


def matrix(values, rows, columns):
    return [[values[r, c] for c in columns] for r in rows]


def bigm():
    d = run(PRACTICE / "declared_bounds_bigm.ipynb", {6: {"d": lambda ns: ns["data"]}}, stop=6)["d"]
    return {**d, "cost": matrix(d["cost"], range(len(d["cap"])), range(len(d["dem"])))}


def evaluator():
    names = ("cap", "dem", "f", "alpha")
    capture = {n: lambda ns, n=n: ns[n].tolist() for n in names}
    capture |= {"c": lambda ns: ns["c"], "current_open": lambda ns: sorted(ns["current_open"])}
    d = run(PRACTICE / "model_as_evaluator.ipynb", {5: capture}, stop=5)
    return {**d, "c": matrix(d["c"], range(len(d["cap"])), range(len(d["dem"])))}


def perspective():
    make = run(PRACTICE / "perspective_unit_commitment.ipynb", {6: {"f": lambda ns: ns["make_data"]}}, stop=6)["f"]
    out = {}
    for units, periods in ((10, 48), (20, 96)):
        d = make(units, periods)
        segments = range(1, d["n_seg"] + 1)
        out[f"{units}x{periods}"] = {
            **{k: d[k] for k in ("n_seg", "pmin", "pmax", "fix", "su")},
            "slope": matrix(d["slope"], range(units), segments),
            "brk": matrix(d["brk"], range(units), segments[:-1]),
            "dem": [d["dem"][t] for t in range(1, periods + 1)],
        }
    return out


def banknotes():
    path = UPSTREAM / "authors/glebbelov/conic/logistic_regression.ipynb"
    skip = [14, 17, 22, 23, 24, 26, 27]
    df = run(path, {31: {"t": lambda ns: ns["train_df"]}}, skip=skip, replace=[CSV], stop=31)["t"]
    df.columns = ["variance", "skewness", "label"]
    return df.to_csv(index_label="point")


def finance():
    path = UPSTREAM / "authors/fdabrandao/amplpyfinance/amplpyfinance_vs_amplpy.ipynb"
    d = run(path, {6: {"mu": lambda ns: ns["mu"], "S": lambda ns: ns["S"]}}, stop=6)
    return {"tickers": list(d["mu"].index), "mu": d["mu"].tolist(), "S": d["S"].to_numpy().tolist()}


def hydrogen():
    def capture(ns):
        names = ("electricity_prices", "solar_generation", "wind_generation", "base_demand", "contract_demand")
        hours = {n.replace("prices", "price"): [float(v) for v in ns[n]] for n in names}
        hours["h2_spot_price"] = ns["h2_spot_prices"]
        hours["spot_liquidity"] = [100 if 6 <= t <= 18 else 50 for t in range(1, 25)]  # set in cell 13
        curve = {u: list(zip(c["load"], c["efficiency"])) for u, c in ns["efficiency_breakpoints"].items()}
        return {"hours": hours, "units": ns["electrolyzers"], "curve": curve}

    path = UPSTREAM / "authors/eduardosalaz/hydrogen/hydrogen_operations.ipynb"
    return run(path, {6: {"d": capture}}, stop=6)["d"]


def f1():
    path = UPSTREAM / "authors/eduardosalaz/f1/f1_scheduling_routing.ipynb"
    skip_folium = [("import folium\n", ""), ("from folium import plugins\n", "")]
    d = run(path, {6: {"d": lambda ns: ns["create_distance_matrix"]()}}, replace=skip_folium, stop=6)["d"]
    return {"races": list(d.index), "distance": [[round(v, 6) for v in row] for row in d.to_numpy().tolist()]}


def pooling():
    d = run(UPSTREAM / "authors/glebbelov/nonlinear/pooling/pooling.ipynb", {8: {"d": lambda ns: ns["data"]}}, stop=8)[
        "d"
    ]
    return {
        k: [[*key, x] for key, x in v.items()] if k in ("content", "min_tol", "max_tol") else v for k, v in d.items()
    }


def factor_model():
    def first_instance(ns):
        import numpy as np

        np.random.seed(0xACAC)  # noqa: NPY002  (as in cell 17)
        x, sigma0, d, mu = ns["factor_model"](100, 72, 700)
        return {
            "gamma": 0.025,
            "loadings": x.tolist(),
            "factor_variance": np.diag(sigma0).tolist(),
            "specific_risk": d.tolist(),
            "mu": mu.tolist(),
        }

    path = UPSTREAM / "authors/glebbelov/portfolio/portfolio_factor_model.ipynb"
    return run(path, {6: {"d": first_instance}}, stop=6)["d"]


def color_change():
    path = UPSTREAM / "authors/glebbelov/scheduling/color_change/color_change_scheduling.ipynb"
    r = run(path, {13: {"r": lambda ns: ns["instance"]}}, stop=13)["r"]
    return {
        "skid_type": r.overall_sequence,
        "patterns_of_skid_type": [sorted(s.allowable_patterns) for s in r.skid_types.values()],
        "min_demand": r.pattern_min_demands,
        "extra_demand": r.pattern_extra_demands,
        "color_simple": r.color_spec_simple,
        "color_max": r.color_spec_MAX,
        "missing_cost": r.patternMissingCost,
        "overuse_cost": r.patternOveruseCost,
        "simple_change_cost": r.colorSimpleChangeCost,
        "max_change_cost": r.colorMAXChangeCost[0],
    }


def trainees():
    path = UPSTREAM / "authors/glebbelov/modeling-tips/tip8_aircrew_trainees_seniority.ipynb"
    r = run(
        path,
        {14: {"i": lambda ns: ns["inst"]}},
        replace=[("print(inst.ToPandas().to_markdown())", "")],
        stop=14,
    )
    i = r["i"]
    return {
        "position": [int(v) for v in i.P],
        "seniority": [int(v) for v in i.S],
        "language": [int(v) for v in i.L],
        "expiration": [int(v) for v in i.E],
        "sessions": [sorted(int(v) for v in row) for row in i.V],
        "priority": [[int(v) for v in row] for row in i.Pr],
        "capacity": list(i.MAX),
        "group_capacity": list(i.MAXPlus),
        "groups_of_position": i.cap_plus_which,
    }


if __name__ == "__main__":
    write("declared_bounds_bigm.json", bigm())
    write("model_as_evaluator.json", evaluator())
    write("perspective_unit_commitment.json", perspective())
    write("amplpyfinance.json", finance())
    write("hydrogen_operations.json", hydrogen())
    write("pooling.json", pooling())
    write("portfolio_factor_model.json", factor_model())
    write("color_change.json", color_change())
    write("aircrew_trainees.json", trainees())
    write("f1_distance.json", f1())
    (DATA / "banknotes_train.csv").write_text(banknotes())
