"""Record the reference values of the models from the authors/ notebooks in oracle/expected_b.json.

    python oracle/b_reference.py <checkout of ampl/colab.ampl.com> [part of a model path ...]

"executed" entries run the notebook with b_notebook.py. AMPL and the open source
solvers come from https://pypi.ampl.com (ampl_module_base, _highs, _scip, _coin,
_cbc, _gcg) and run in demo mode without a licence activation. "published"
entries are numbers printed in the saved outputs of the notebooks.
"""

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import tsplib95
from amplpy import AMPL
from b_notebook import Recorder, run

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "oracle" / "expected_b.json"
ENTRIES = {}


def entry(model, kind, note=None, source=None, **options):
    """Decorator: the function returns the expected values, given a function that runs the notebook."""

    def register(function):
        ENTRIES[f"models/authors/{model}.py"] = {
            "source": f"authors/{source or model + '.ipynb'}",
            "kind": kind,
            **({"note": note} if note else {}),
            **options,
            "expected": function,
        }
        return function

    return register


def objectives(solves, name, results=("solved",)):
    values = []
    for solve in solves:
        assert solve["result"] in results, solve
        values.append(solve["objectives"][name])
    return values


@entry(
    "juanjesuslosada/miscellaneous/nonogram",
    "published",
    "Picture printed by cell 6. The model has 2550 variables, more than the AMPL demo licence allows.",
)
def nonogram(notebook, path):
    cell = json.loads(path.read_text())["cells"][6]
    text = "".join("".join(output.get("text", "")) for output in cell["outputs"])
    rows = [line.split("|", 1)[1] for line in text.splitlines() if "|" in line][-20:]
    return {"grid": ["".join("X" if row[3 * n : 3 * n + 3].strip() else "." for n in range(20)) for row in rows]}


@entry("lentz/api/expand_show", "executed")
def expand_show(notebook, path):
    space, solves = notebook()
    return {"objective": solves[0]["objectives"]["Total_Cost"], "buy": space["ampl"].var["Buy"].to_dict()}


@entry(
    "lentz/gcg/bpp",
    "published",
    "Optimal value 29 printed by GCG, Gurobi and HiGHS (cells 11, 12 and 15); too large for the AMPL demo licence.",
)
def bpp(notebook, path):
    return {"objective": 29}


@entry("lentz/gcg/cpmp", "executed")
def cpmp(notebook, path):
    _, solves = notebook()
    return {"objective": objectives(solves, "Cost")[0]}


@entry("lentz/multiobj/knapsack", "executed", "Run with HiGHS instead of Gurobi.")
def knapsack(notebook, path):
    space, solves = notebook(replace=[("gurobi", "highs")])
    result = solves[0]["objectives"]
    return {"total_value": result["TotalValue"], "n_items": result["NumItems"], "selected": space["sel"]}


@entry(
    "lentz/telecom/diverse_routing",
    "executed",
    "Run with a zero MIP gap. With the default gap HiGHS stops at a worse solution for W = 5000 in some versions.",
)
def diverse_routing(notebook, path):
    _, solves = notebook(
        replace=[("solver=SOLVER, verbose=False", 'solver=SOLVER, highs_options="mip:gap=0", verbose=False')],
        skip=[15, 24, 29, 34, 37],
    )
    assert solves[5]["result"] == "infeasible"
    phi = [solve["objectives"]["Phi"] for solve in solves]
    penalized = [solve["objectives"]["PhiM"] for solve in solves]
    weights = ("0.01", "0.1", "1", "5", "50", "500", "5000")
    return {
        "diverse_pair": dict(zip(("cost", "distance", "hops"), phi[1:4])),
        "include_avoid": {"objective": phi[4]},
        "triple_absolute": "infeasible",
        "triple_maximal": {w: {"objective": p, "cost": c} for w, p, c in zip(weights, penalized[7:], phi[7:])},
    }


@entry(
    "mapgccv/callbacks/tsp_simple_cuts_generic",
    "executed",
    "ulysses22 was run with the subtour loop of the notebook and HiGHS. The value of a280 is the one printed by "
    "cell 28 (Gurobi), because that instance exceeds the AMPL demo licence.",
)
def tsp(notebook, path):
    source = json.loads(path.read_text())["cells"]
    model = "".join(source[10]["source"]).partition("\n")[2]
    space, solves = notebook(
        only=[12, 14, 18, 20, 25],
        replace=[
            ("amplSubTourElimination(ampl)\nelse", "amplSubTourElimination(ampl)\nelif 0"),
            ("ampl.solve()", 'ampl.solve(highs_options="mip:gap=0")'),
        ],
        namespace={
            "_ampl_cells": [model],
            "AMPL": Recorder,
            "tsp": tsplib95,
            "pd": pd,
            "time": time.time,
            "SOLVER": "highs",
            "SOLVER_OPTIONS": [],
            "USE_CALLBACKS": False,
            "PLOTSUBTOURS": False,
            "TSP_FILE": str(path.parent / "tsp_inputs" / "ulysses22.tsp"),
        },
    )
    return {
        "ulysses22": {"objective": solves[-1]["objectives"]["Tour_Length"]},
        "a280": {"objective": 2586.769647563161},
    }


@entry("mapgccv/miscellaneous/sudoku", "executed", "MIP formulation solved with HiGHS; the CP version gives the same.")
def sudoku(notebook, path):
    space, _ = notebook(only=[11])
    board = space["random_state"]()
    cells = ["".join(cell["source"]).partition("\n")[2] for cell in json.loads(path.read_text())["cells"]]
    values = []
    for formulation in (cells[7], cells[9]):
        ampl = AMPL()
        ampl.eval(cells[5])
        ampl.param["FixedValues"] = board
        ampl.eval(formulation)
        ampl.solve(solver="highs", verbose=False)
        assert ampl.solve_result == "solved"
        values.append(ampl.obj["DummyObjective"].value())
    assert values[0] == values[1]
    return {"objective": values[0]}


@entry("marcos-dv/educational/Employee_Scheduling", "executed", "Run with HiGHS instead of Gurobi.")
def employee(notebook, path):
    _, solves = notebook(replace=[("gurobi", "highs")])
    first, second = objectives(solves, "payroll_cost")
    return {"any_days_off": {"objective": first}, "consecutive_days_off": {"objective": second}}


@entry("marcos-dv/educational/NFL_Team_Rating", "executed", "Run with Ipopt instead of Gurobi.", rtol=1e-5)
def nfl(notebook, path):
    space, solves = notebook(replace=[('"gurobi"', '"ipopt"')])
    ratings = space["ampl"].var["x"].to_dict()
    return {
        "objective": objectives(solves, "sse")[0],
        "home_advantage": space["ampl"].var["y"].value(),
        "rating": {name: ratings[n] for n, name in enumerate(space["team_label"], 1)},
    }


@entry("marcos-dv/educational/refinery-production", "executed")
def refinery(notebook, path):
    space, solves = notebook(skip=[14])
    crudes, products = space["results_crudes"], space["results_products"]
    return {
        "objective": objectives(solves, "profit")[0],
        "consumption": crudes["consumption"].to_dict(),
        "production": products["production"].to_dict(),
        "capacity_price": products["shadow price"].to_dict(),
    }


@entry("marcos-dv/finance/finance_opt_example_3_1", "executed")
def bonds(notebook, path):
    space, solves = notebook()
    return {
        "objective": objectives(solves, "Total_Price")[0],
        "bonds": {f"b{n}": v for n, v in space["ampl"].var["x"].to_dict().items()},
        "dual": list(space["dual_values"].values()),
        "rate": list(space["rate"].values()),
    }


@entry(
    "marcos-dv/geometry/largest_small_polygon",
    "executed",
    "Local optima. The cartesian model with 10 and 11 sides ends in different local optima depending on the solver "
    "(notebook: 0.73360 and 0.75219, this port: 0.74914 and 0.75184), so only 12 sides are compared for it.",
)
def polygon(notebook, path):
    _, solves = notebook()
    area = objectives(solves, "total_area")
    return {"polar": dict(zip(("10", "11", "12"), area[1:4])), "cartesian": {"12": area[6]}}


@entry(
    "marcos-dv/hashcode/practice_problem", "executed", "Inputs a and b were run by changing the letter in the notebook."
)
def pizza(notebook, path):
    result = {}
    for name in "abc":
        _, solves = notebook(replace=[('read("c")', f'read("{name}")'), ("input_data/", f"{path.parent}/input_data/")])
        first, second = objectives(solves, "Total_Customers")
        result[name] = {"by_ingredients": first} | ({} if name == "b" else {"by_clique": second})
    return result


@entry("marcos-dv/location/p_median", "executed")
def p_median(notebook, path):
    _, solves = notebook()
    return {k: {"objective": v} for k, v in zip(("50x8", "21x7"), objectives(solves, "total_cost"))}


@entry("marcos-dv/miscellaneous/hospitals_residents", "executed")
def hospitals(notebook, path):
    _, solves = notebook(skip=[9])
    return {"objective": objectives(solves, "Matching_Size")[0]}


@entry("marcos-dv/miscellaneous/predict_avocado", "executed", "Run with SCIP instead of Gurobi.")
def avocado(notebook, path):
    _, solves = notebook(replace=[('"gurobi"', '"scip"')])
    return {"objective": objectives(solves, "obj")[0]}


@entry("marcos-dv/miscellaneous/predict_demand_simple", "executed", "Run with HiGHS instead of Gurobi.")
def demand(notebook, path):
    space, solves = notebook(replace=[("gurobi", "highs")])
    return {"objective": objectives(solves, "profit")[0], "predicted_demand": space["predicted_demand"]}


HOURS = [
    ("time_periods = list(range(1, num_time_periods + 1))", "time_periods = list(range(1, HOURS + 1))"),
    (".round().astype(int)", ".round().astype(int)[:HOURS]"),
]


@entry(
    "marcos-dv/energy/unit_commitment_minlp_mp2nl",
    "executed",
    "The notebook was run for the first 12 hours with SCIP instead of Knitro, whose solution is only local. "
    "AMPL reports the cost after the 10 % degradation, so the cheapest cost is this value divided by 1.1.",
)
def unit_commitment(notebook, path):
    _, solves = notebook(
        namespace={"HOURS": 12},
        replace=[
            *HOURS,
            ('SOLVER = "knitro"', 'SOLVER = "scip"'),
            ("obj:multi=2 outlev=1", "obj:multi=2 mip:gap=0"),
            ("max_seconds = 30", "max_seconds = 80"),
        ],
    )
    return {"cost": objectives(solves, "Total_Cost")[0] / 1.1, "emissions": objectives(solves, "Total_Emissions")[0]}


@entry(
    "marcos-dv/miscellaneous/emulate_multiobjective",
    "executed",
    "The notebook was run for the first 8 hours (demo licence) with SCIP instead of Knitro, and with the slack of "
    "1e-6 on the cost bound that the port uses. The emissions are sensitive to its tolerance.",
    rtol=1e-5,
)
def emulate(notebook, path):
    _, solves = notebook(
        namespace={"HOURS": 8},
        replace=[
            *HOURS,
            ('solver="knitro"', 'solver="scip"'),
            ("obj:multi=2 outlev=1 timelim=", "mip:gap=0 lim:time="),
            (
                'ampl.param["Total_Cost_Bound"] = objective_value',
                'ampl.param["Total_Cost_Bound"] = (1 + 1e-6) * objective_value',
            ),
        ],
    )
    cost, emissions = objectives(solves, "Total_Cost_Obj"), objectives(solves, "Total_Emissions_Obj")
    return {"cost": cost[0], "emissions": emissions[1]}


@entry(
    "marcos-dv/miscellaneous/snapshot",
    "executed",
    "The model of the notebook was run for the first 3 hours (demo licence) with SCIP instead of Gurobi. "
    "The saved output for 1200 hours is a time limit solution (1.9154e6 with a gap of 1.3 %).",
)
def snapshot(notebook, path):
    _, solves = notebook(
        namespace={"HOURS": 3, "AMPL": Recorder},
        replace=[
            *HOURS,
            ('SOLVER = "gurobi"', 'SOLVER = "scip"'),
            ('outlev=1 timelim=" + str(max_seconds)', 'mip:gap=0 lim:time=60"'),
        ],
        only=[4, 6, 8],
    )
    return {"objective": objectives(solves, "Total_Cost")[0]}


LAB_BINARY = """
var double{TIMES, LABS} binary;
subject to def_double{t in TIMES, c in LABS}: y[t,c] <= 1 + (card(DEPARTMENTS) - 1) * double[t,c];
var Penalty_Usage = sum{t in TIMES, c in LABS} double[t,c];
"""


def buses(frame, column):
    return {str(k): v for k, v in frame[column].to_dict().items()}


@entry("nfbvs/opf/opf0", "executed", "Reference: the matrices that the AMPL model of the notebook computes.")
def opf0(notebook, path):
    space, _ = notebook()
    return {name: {f"{i},{k}": v for (i, k), v in space["ampl"].param[name].to_dict().items() if v} for name in "GB"}


@entry("nfbvs/opf/opf1", "executed")
def opf1(notebook, path):
    space, _ = notebook()
    names = {"voltage": "V", "angle": "delta", "P": "P", "Q": "Q"}
    return {name: buses(space["df_res"], column) for name, column in names.items()}


@entry("nfbvs/opf/opf2", "executed", rtol=1e-4)
def opf2(notebook, path):
    space, solves = notebook()
    return {
        "objective": objectives(solves, "generation_cost")[0],
        "voltage": buses(space["ma"], "V"),
        "angle": buses(space["ma"], "delta"),
        "PG": buses(space["pg"], "PG"),
        "QG": buses(space["pg"], "QG"),
    }


@entry("nfbvs/opf/opf3", "executed", rtol=1e-4)
def opf3(notebook, path):
    space, solves = notebook()
    return {
        "objective": objectives(solves, "generation_cost")[0],
        "angle": buses(space["ma"], "delta"),
        "PG": buses(space["pg"], "PG"),
    }


@entry("nfbvs/opf/opf4", "executed", rtol=1e-4)
def opf4(notebook, path):
    space, solves = notebook()
    return {
        "objective": objectives(solves, "generation_cost")[0],
        "phase_angle_3_4": space["pt"]["phi"][(4, 3, 4)],
        "voltage_ratio_3_5": space["pt"]["T"][(5, 3, 5)],
        "voltage": buses(space["ma"], "V"),
        "PG": buses(space["pg"], "PG"),
        "QG": buses(space["pg"], "QG"),
    }


@entry(
    "nfbvs/pglib_uc/pglib_uc",
    "executed",
    "The small instance was run with the code of the notebook and HiGHS (the full one exceeds the AMPL demo licence).",
)
def pglib(notebook, path):
    space, _ = notebook(
        only=[3, 9, 11, 13, 15, 17],
        namespace={"AMPL": Recorder, "SMALL": str(ROOT / "data" / "nfbvs" / "pglib_uc_small.json")},
        replace=[
            ("urllib.request.urlretrieve(url, file)", "file = SMALL"),
            ("outlev=1 timelim=30 threads=16", "mip:gap=0"),
        ],
    )
    assert space["result_highs"]["solve_result"] == "solved"
    return {"small": {"objective": space["result_highs"]["objective"]}}


@entry(
    "nfbvs/newsvendor/newsvendor",
    "executed",
    "With 10000 samples: values printed in cells 14, 19, 29 and 34. With 200 samples: notebook run with HiGHS.",
)
def newsvendor(notebook, path):
    names = ["expected", "worst_case", "value_at_risk", "cvar", "mixture"]
    space, solves = notebook(
        only=[4, 5, 11, 12, 16, 17, 21, 22, 26, 27, 31, 32],
        replace=[
            ("# Maximum and minimum revenue.", "demand = demand[:200]; samples = 200  #"),
            ('"outlev=1 timelim=60.0"', '"mip:gap=0"'),
        ],
    )
    small = dict(zip(names, objectives(solves, "obj")))
    printed = (4622.357933244379, 504.4077487017854, None, -3078.691635183291, 3647.6039869767988)
    return {
        "10000": {name: {"objective": value} for name, value in zip(names, printed) if value is not None},
        "200": {name: {"objective": value} for name, value in small.items()},
    }


@entry(
    "nfbvs/multiprocessing/multiproc",
    "published",
    "Objectives printed by cell 8; the models have 40000 variables, more than the AMPL demo licence allows.",
)
def multiproc(notebook, path):
    outputs = json.loads(path.read_text())["cells"][8]["outputs"]
    text = "".join("".join(output.get("text", "")) for output in outputs).partition("Results:")[2]
    rows = [line.split("\t") for line in text.splitlines() if line.count("\t") == 4][1:]
    return {"objective": [float(row[3]) for row in rows]}


@entry(
    "marcos-dv/energy/ampl_power",
    "executed",
    "Run with amplpower 0.0.45, HiGHS for the DC and Ipopt for the AC models.",
)
def ampl_power(notebook, path):
    import amplpower

    system = amplpower.PowerSystem(str(Path(amplpower.__file__).parent / "data" / "case9.m"))
    # the frames of the current matpowercaseframes have other column names than the package expects
    system.gencost = system.gencost.drop(columns="COST_2").rename(columns={f"C{n}": f"COST_{n}" for n in range(3)})
    result = {}
    for name, form, solver in (
        ("dc", "dc", "highs"),
        ("ac_rectangular", "acrect", "ipopt"),
        ("ac_polar", "acpolar", "ipopt"),
    ):
        solution = system.solve_opf(opf_type=form, switching="off", connectivity="off", solver=solver)
        assert solution.solver_status == "solved", solution.solver_status
        result[name] = {"objective": float(solution.obj)}
    return result


def synthetic(notebook, **options):
    """Run a notebook with its own switch for synthetic prices."""
    os.environ["COLAB_SYNTHETIC_DATA"] = "1"
    for name in ("yfinance", "seaborn"):
        sys.modules[name] = MagicMock()
    return notebook(**options)


NOTEBOOK_1 = "mukeshwaran/Notebook_1_Portfolio_Optimization_Commodities"


@entry(NOTEBOOK_1, "executed", "Run with the synthetic prices of the notebook and SCIP instead of Gurobi.", rtol=1e-5)
def commodities(notebook, path):
    space, solves = synthetic(
        notebook,
        only=[5, 7, 9, 11, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35],
        namespace={"AMPL": Recorder},
        replace=[
            ('solver="gurobi", mp_options="outlev=1"', 'solver="scip", mp_options="mip:gap=1e-8"'),
            ("plot_pie_chart(m", "(m"),
            ("plot_pie_chart(r", "(r"),
        ],
    )
    assert all(solve["result"] == "solved" for solve in solves)
    return {
        "mean_variance": {"objective": solves[0]["objectives"]["expected_return"]},
        "risk_parity": {"objective": solves[1]["objectives"]["risk_parity"]},
        "max_sharpe": {"objective": solves[2]["objectives"]["sharpe_ratio"]},
    }


NOTEBOOK_2 = "mukeshwaran/Notebook_2_Pairs_Trading_Strategy_Optimization"


@entry(
    NOTEBOOK_2,
    "derived",
    "Global maximum of the function of two variables in cell 19: best point of a grid that is refined "
    "around it. The samples in data/ were made with the synthetic prices; the saved output is for downloaded prices.",
)
def pairs(notebook, path):
    samples = json.loads((ROOT / "data" / "mukeshwaran" / "notebook_2.json").read_text())
    result = {}
    for pair, rows in samples.items():
        entries, exits, ratios = np.array(rows).T

        def predicted(x, entries=entries, exits=exits, ratios=ratios):
            distance = (x[0][..., None] - entries) ** 2 + (x[1][..., None] - exits) ** 2
            weight = np.exp(-distance / (2 * 0.3**2))
            return (weight * ratios).sum(axis=-1) / weight.sum(axis=-1)

        low, high = np.array([0.5, 0.1]), np.array([2.5, 1.5])
        width = high - low
        center = (low + high) / 2
        for _ in range(4):  # the next grid covers the neighbourhood of the best point
            axes = [
                np.linspace(max(a, c - w / 2), min(b, c + w / 2), 801) for a, b, c, w in zip(low, high, center, width)
            ]
            grid = np.meshgrid(*axes, indexing="ij")
            values = np.where(grid[0] >= grid[1], predicted(grid), -np.inf)
            best = np.unravel_index(values.argmax(), values.shape)
            center = np.array([grid[0][best], grid[1][best]])
            width = width / 50
        result[pair] = {"objective": values.max()}
    return result


NOTEBOOK_3 = "mukeshwaran/Notebook_3_Porfolio_Optimization_Sector_ETF"


@entry(
    NOTEBOOK_3,
    "executed",
    "Run with the synthetic prices of the notebook and Ipopt instead of Gurobi (convex).",
    rtol=1e-5,
    atol=1e-9,
)
def sectors(notebook, path):
    # the variance is about 5e-5: Ipopt for this convex problem, because SCIP stops at its absolute tolerance
    _, solves = synthetic(
        notebook,
        only=[5, 7, 9, 11, 13, 15, 17, 19, 29, 31, 33],
        namespace={"AMPL": Recorder},
        replace=[('solver="gurobi", mp_options="outlev=1"', 'solver="ipopt", ipopt_options="tol=1e-12"')],
    )
    return {
        "minimum_variance": {"objective": objectives(solves[:1], "min_variance")[0]},
        "mean_variance": {"objective": objectives(solves[1:], "expected_return")[0]},
    }


NOTEBOOK_4 = "mukeshwaran/Notebook_4_Porfolio_Optimization_Risk_Strategies"


@entry(NOTEBOOK_4, "executed", "Run with the synthetic prices of the notebook and HiGHS instead of Gurobi.")
def strategies(notebook, path):
    _, solves = synthetic(
        notebook,
        only=[5, 7, 9, 11, 13, 17, 21, 23, 25, 27, 29, 31, 33, 35],
        namespace={"AMPL": Recorder},
        replace=[('solver="gurobi", gurobi_options="outlev=1"', 'solver="highs"')],
    )
    names = ("semivariance", "cvar", "cdar")
    return {name: {"objective": objectives([solve], name)[0]} for name, solve in zip(names, solves)}


@entry(
    "marcos-dv/puzzles/magic_sequences",
    "published",
    "Sequences printed by cells 6 and 21. The loop of cell 21 (up to 24) finds a second sequence only for n = 4.",
)
def magic(notebook, path):
    cells = json.loads(path.read_text())["cells"]
    text = "".join("".join(output.get("text", "")) for output in cells[6]["outputs"])
    found = {n: [int(v) for v in s.split()] for n, s in re.findall(r"n = (\d+) ==> ([\d ]+)", text) if n != "4"}
    none = {n: None for n in re.findall(r"Infeasible for n =  (\d+)", text) if n != "1"}
    text = "".join("".join(output.get("text", "")) for output in cells[21]["outputs"])
    several = sorted([int(v) for v in s.split()] for _, s in re.findall(r"n = (\d+) ==> ([\d ]+)", text))
    return {"sequence": found | none, "several": {"4": several}}


@entry("marcos-dv/puzzles/sudoku_gen", "executed", "The notebook was run with random.seed(1) before the shuffle.")
def sudoku_generator(notebook, path):
    space, _ = notebook(replace=[("random.shuffle(tiles)", "random.seed(1); random.shuffle(tiles)")], skip=[11])
    clues = space["ampl"].param["T"].to_dict()
    digits = range(1, 10)
    return {"template": ["".join(str(int(clues[i, j])) if clues[i, j] else "." for j in digits) for i in digits]}


@entry("marcos-dv/routing/vrp_fptw", "executed", "The notebook was run with HiGHS on the random instance in data/.")
def vrp(notebook, path):
    data = json.loads((ROOT / "data" / "marcos-dv" / "vrp_fptw.json").read_text())
    nodes, vehicles = range(len(data["demand"])), range(data["vehicles"])
    d = {(i, j): data["distance"][i][j] for i in nodes for j in nodes}

    def read_instance(filename):
        columns = [dict(enumerate(data[key])) for key in ("demand", "revenue", "early", "late")]
        cost = {(i, j, k): v for (i, j), v in d.items() for k in vehicles}
        limits = [{k: data[key] for k in vehicles} for key in ("capacity", "autonomy")]
        arcs = [(i, j) for i, j in d if i != j]
        return (len(nodes) - 1, list(nodes), list(nodes)[1:], list(vehicles), d, d, cost, *columns, *limits, arcs)

    _, solves = notebook(
        only=[6, 10],
        namespace={"AMPL": Recorder, "read_instance": read_instance},
        replace=[("outlev=1 timelimit=150", "mip:gap=0 lim:time=300"), ('== "limit"', '== "solved"')],
    )
    return {"objective": objectives(solves, "MinProfit")[0]}


@entry(
    "marcos-dv/scheduling/containers_scheduling",
    "published",
    "Objective of the first instance printed by cell 8; its logical constraints exceed the demo licence.",
)
def containers(notebook, path):
    return {"objective": 10.21818182}


@entry(
    "marcos-dv/scheduling/labs_scheduling",
    "executed",
    "Run with a zero MIP gap, and with a binary variable instead of the expression `if y[t,c] <= 1 then 0 else 1`, "
    "because AMPL counts the latter as nonlinear and the demo licence is smaller for that. For the second order, the "
    "saved output shows 8 extra usages, one more than optimal.",
)
def labs(notebook, path):
    _, solves = notebook(
        replace=[
            ("var Penalty_Usage = sum{t in TIMES, c in LABS} (if y[t,c] <= 1 then 0 else 1);", LAB_BINARY),
            ("obj:multi=2", "obj:multi=2 mip:gap=0 mip:gapabs=0"),
            ("outlev=1", ""),
        ]
    )
    names = {"extra_usages": "Extra_Usages", "delay": "Delay"}
    first, second = ({name: round(solve["objectives"][key]) for name, key in names.items()} for solve in solves)
    return {"usage_first": first, "delay_first": second}


@entry("marcos-dv/supply_chain/supply_chain_simple_routes", "executed")
def routes(notebook, path):
    _, solves = notebook(skip=[7], replace=[('solver="highs"', 'solver="highs", highs_options="mip:gap=0"')])
    return {"objective": objectives(solves, "Total_Cost")[0]}


@entry(
    "marcos-dv/supply_chain/warehouse_location", "executed", "Run with random.seed(1) before the coordinates are drawn."
)
def warehouse(notebook, path):
    space, solves = notebook(skip=[10], replace=[("# Define our data", "import random; random.seed(1)")])
    chosen = [s for s in space["S"] if space["y_values"][s] > 0.5]
    return {"objective": objectives(solves, "Total_cost")[0], "open": chosen}


@entry(
    "marcos-dv/tutorials/PATH_solver_example",
    "executed",
    "The LP was run with HiGHS. The equilibrium has the same cost and levels (saved output of cell 11: 6808640).",
)
def equilibrium(notebook, path):
    space, solves = notebook(
        only=[4, 5, 6],
        replace=[('"solver": "kestrel"', '"solver": "highs"'), ('"kestrel_options": "solver=PATH",', "")],
    )
    cost = objectives(solves, "Total_Cost")[0]
    level = space["ampl"].var["Level"].to_dict()
    price = {k[0] if isinstance(k, tuple) else k: v.dual() for k, v in space["ampl"].con["Demand"]}
    return {
        "lp": {"objective": cost, "level": level, "price": price},
        "equilibrium": {"cost": cost, "level": level, "price": price},
    }


@entry(
    "marcos-dv/tutorials/diagnose_infeasibility",
    "published",
    "Cell 12 lists B2 and NA. The bounds of the foods in the subset are not unique and are not compared.",
)
def infeasibility(notebook, path):
    return {"infeasible_subset": {"Diet": ["B2 lower", "NA upper"]}}


@entry(
    "marcos-dv/tutorials/identify_active_constraints",
    "executed",
    "Second value: same AMPL model without the drop statement.",
)
def active(notebook, path):
    values = [objectives(notebook()[1], "Total_Profit")[0]]
    values.append(objectives(notebook(replace=[("drop Resource_Limit;", "")])[1], "Total_Profit")[0])
    return {"resources_dropped": {"objective": values[0]}, "all_constraints": {"objective": values[1]}}


@entry(
    "marcos-dv/tutorials/solution_pool",
    "derived",
    "Dynamic programming over the items that keeps the five best values for each number of units. The best one is "
    "the optimal value printed in the notebook (27061).",
)
def pool(notebook, path):
    best = [[0]] + [[] for _ in range(133)]
    for weight in json.loads((ROOT / "data" / "marcos-dv" / "solution_pool.json").read_text()):
        for units in range(133, -1, -1):
            options = [v + k * weight for k in range(min(2, units) + 1) for v in best[units - k]]
            best[units] = sorted(options, reverse=True)[:5]
    return {"objective": sorted((v for values in best for v in values), reverse=True)[:5]}


@entry(
    "mikhail/Advertisement/Advertising_campaign_colab", "executed", "Run with HiGHS for each of the three objectives."
)
def advertising(notebook, path):
    names = {
        "total_audience": "TotalAudienceInform",
        "target_audience": "TargetAudienceInform",
        "target_conversion": "TargetAudienceConversion",
    }
    result = {}
    for name, objective in names.items():
        _, solves = notebook(
            replace=[("objective TargetAudienceConversion;", f"objective {objective};"), ("solver cbc", "solver highs")]
        )
        result[name] = {"objective": solves[0]["objectives"][objective]}
    return result


@entry("mikhail/Advertisement/TV_Advertisement_campaign_GRP_TRP", "executed", "Run with HiGHS instead of CBC.")
def ratings(notebook, path):
    space, solves = notebook(replace=[("solver cbc", "solver highs"), ("%pip", "#")])
    return {
        "objective": objectives(solves, "Total_TRP")[0],
        "x": {channel: v for (_, channel), v in space["ampl"].var["X"].to_dict().items()},
    }


def linear_refinery(source):
    """Replace the `if` expressions that detect the start of a mode by binary variables."""
    pairs = {"Distill_X": "D_MODE", "Reform_X": "R_MODE", "Cracking_X": "CR_MODE", "Lubricating_X": "L_MODE"}
    for x, modes in pairs.items():
        source = source.replace(f"if {x}[m,t] - {x}[m,t-1] > 0 then", f"if t > 1 then Start_{x}[m,t] *")
        source = re.sub(
            rf"\(if {x}\[m,t\] > {x}\[m,t-1\] then 1 - (\w+)\[m\] else 1\)", rf"(1 - \1[m] * Start_{x}[m,t])", source
        )
        source = source.replace(
            "### OBJECTIVE FUNCTION",
            f"subject to Def_{x} {{m in {modes}, t in 2..nPeriod}}: Start_{x}[m,t] >= {x}[m,t] - {x}[m,t-1];\n"
            "### OBJECTIVE FUNCTION",
        ).replace("### VARIABLES", f"### VARIABLES\n var Start_{x} {{{modes}, 1..nPeriod}} binary;")
    return source


REFINERY = (
    "The `if` expressions of the model were replaced by binary variables (AMPL counts them as nonlinear and the demo "
    "licence is smaller for that). Same value as in the saved output."
)


@entry("mikhail/Petroleum_refining/oil_refining", "executed", REFINERY, rtol=1e-5)
def refining(notebook, path):
    source = json.loads(path.read_text())["cells"][16]["source"]
    _, solves = notebook(
        only=[13, 16, 18, 20, 21],
        namespace={"data_filename": str(path.parent / "data.json")},
        replace=[("".join(source), linear_refinery("".join(source))), ("outlev=1 timelim=60", "mip:gap=1e-7")],
    )
    assert solves[-1]["result"] == "solved"
    return {"objective": objectives(solves, "Total_Profit")[0]}


@entry("mikhail/Petroleum_refining/oil_refining_ampl_only", "executed", REFINERY, rtol=1e-5)
def refining_dat(notebook, path):
    source = json.loads(path.read_text())["cells"][16]["source"]
    _, solves = notebook(
        only=[13, 16, 19],
        replace=[
            ("".join(source), linear_refinery("".join(source))),
            ("outlev=1 timelim=60", "mip:gap=1e-7"),
            ('"oil_refining.dat"', repr(str(path.parent / "oil_refining.dat"))),
        ],
    )
    assert solves[-1]["result"] == "solved"
    return {"objective": objectives(solves, "Total_Profit")[0]}


@entry("mikhail/Medicine/Dual-Donor_Organ_Exchange", "executed")
def donors(notebook, path):
    _, solves = notebook()
    return {"objective": objectives(solves, "Total")[0]}


@entry("mikhail/Demand_elasticity/demand_elasticity", "executed", "Run with HiGHS instead of CPLEX and CBC.")
def elasticity(notebook, path):
    _, solves = notebook(replace=[('solver = "cplex"', 'solver = "highs"'), ('solver = "cbc"', 'solver = "highs"')])
    names = ("node", "step", "piecewise", "piecewise_interpolated")
    return {name: {"objective": max(solve["objectives"].values())} for name, solve in zip(names, solves)}


@entry("mikhail/Inverse_cost/Inverse_cost", "executed", "Run with SCIP instead of Gurobi. Alternative optima exist.")
def inverse(notebook, path):
    _, solves = notebook(replace=[('solver="gurobi"', 'solver="scip"')])
    return {"objective": objectives(solves, "TotalCost")[0]}


@entry(
    "mikhail/Concrete_plant/Conveyor_curing",
    "executed",
    "Run with HiGHS on the instance in data/. The notebook uses only the dual value of the last week as the price of "
    "an item and stops too early (198 pallets); the sum over the weeks was used. The integer solution depends on the "
    "patterns found and is not compared. Second model: first four weeks, zero gap.",
    rtol=2e-6,
)
def concrete(notebook, path):
    data = json.loads((ROOT / "data" / "mikhail" / "concrete.json").read_text())
    names = [row[0] for row in data["items"]]
    setup = """
ampl.set["ITEMS"] = names
ampl.param["binDim"] = {"width": 12000, "height": 3800}
ampl.param["nDemandWeek"] = weeks
ampl.param["binItemLimit"] = 10
ampl.param["prod"] = {(n, a): v for n, w, q in data["items"] for a, v in (("width", w), ("height", 1), ("quantity", q))}
ampl.param["demand"] = {(n, t): data["demand"][n][t - 1] for n in names for t in range(1, weeks + 1)}
"""
    common = {"AMPL": Recorder, "names": names, "data": data, "math": math}
    replace = [
        (
            "price[i] := OrderLimits[i,t].dual",
            "price[i] := if t = 1 then OrderLimits[i,t].dual else price[i] + OrderLimits[i,t].dual",
        ),
        ("items[i, nPAT] := Use[i]", "items[i, nPAT] := round(Use[i])"),
        ('solver = "cbc"', 'solver = "highs"'),
        ("option cbc_options 'outlev=1 lim:time=20'", "option highs_options 'mip:gap=0 mip:gapabs=0.9'"),
        ("{i in ITEMS, t in 1..nDemandWeek} price", "{t in 1..nDemandWeek, i in ITEMS} price"),
        ('ITEMS = set(df["Name"])', "ITEMS = names"),
    ]
    ampl = Recorder()
    cells = ["".join(cell["source"]) for cell in json.loads(path.read_text())["cells"]]

    def load(weeks):
        ampl.eval(cells[10].partition("\n")[2])
        exec(setup, common | {"ampl": ampl, "weeks": weeks})

    load(9)
    loop = cells[16].partition("# Display results")[0]
    for old, new in replace:
        loop = loop.replace(old, new)
    exec(loop, common | {"ampl": ampl})
    relaxation = [solve["objectives"]["TotalPallets"] for solve in Recorder.solves][-1]

    weeks = 4
    load(weeks)
    ampl.param["nPAT"] = len(data["patterns"])
    ampl.param["items"] = {(n, p): row.get(n, 0) for n in names for p, row in enumerate(data["patterns"], 1)}
    ampl.eval(cells[20].partition("\n")[2])
    pallets = sum(math.ceil(sum(row[:weeks]) / 10) for row in data["demand"].values())
    modes = data["modes"]
    ampl.param["nWeek"] = math.ceil(pallets / min(row[1] for row in modes)) + weeks
    ampl.set["MODE"] = [row[0] for row in modes]
    ampl.set["MODE_ATR"] = ["Pallet per week", "Total cost"]
    ampl.param["mode_atr"] = {
        (row[0], name): row[c] for row in modes for c, name in ((1, "Pallet per week"), (2, "Total cost"))
    }
    ampl.solve(problem="Steam_chamber_problem", solver="highs", highs_options="mip:gap=1e-7")
    assert ampl.solve_result == "solved"
    return {
        "patterns": {"relaxation": relaxation},
        "chamber": {"objective": ampl.obj["Total_Cost"].value()},
    }


@entry(
    "mikhail/Building_developer/building_developer",
    "published",
    "Objective printed by CBC in cell 18 (gap 0).",
)
def developer(notebook, path):
    return {"objective": 2346865.99429325}


@entry(
    "mikhail/Project_management/Investment_project",
    "executed",
    "Run with HiGHS. The saved output of the notebook (10703800) is not optimal for the current tasks.csv.",
)
def project(notebook, path):
    space, solves = notebook(only=[4, 5, 7, 9, 11], replace=[('solver = "cbc"', 'solver = "highs"')])
    last_day = space["ampl"].var["TotalCompletionTime"].value()
    return {"objective": objectives(solves, "Project_Cost")[0], "last_day": last_day}


@entry(
    "mikhail/Utilities_networks/Smart_pipeline_diagnostics",
    "executed",
    "Run with HiGHS, once for each of the two objectives.",
)
def pipeline(notebook, path):
    result = {}
    for name, objective in (("longest", "Total_Length"), ("cheapest", "Total_Cost")):
        _, solves = notebook(
            only=[5, 6, 8, 10, 12],
            replace=[('solver = "cbc"', f'solver = "highs"; ampl.eval("objective {objective};")')],
        )
        result[name] = {"objective": solves[0]["objectives"][objective]}
    return result


@entry(
    "mikhail/Retail/supplier_payment_schemes",
    "executed",
    "The small instance was run with HiGHS. The full one exceeds the AMPL demo licence and has no saved objective.",
)
def retail(notebook, path):
    products, weeks = 6, 12
    prices = pd.read_csv(path.parent / "Price.csv").head(products)
    sales = pd.read_csv(path.parent / "Retail.csv")
    sales = sales[sales["prod_id"].isin(prices["prod_id"]) & (sales["week"] <= weeks)]
    frames = {"Price.csv": prices, "Retail.csv": sales}
    _, solves = notebook(
        only=[4, 5, 7, 9, 11],
        namespace={"frames": frames},
        replace=[
            ('pd.read_csv("Price.csv")', 'frames["Price.csv"]'),
            ('pd.read_csv("Retail.csv")', 'frames["Retail.csv"]'),
            ('["start_money"] = 15000', '["start_money"] = 400'),
            ('["warehouse_space"] = 2000', '["warehouse_space"] = 40'),
            ('solver = "cbc"', 'solver = "highs"'),
            ("outlev=1 lim:time=20", "mip:gap=1e-7"),
        ],
    )
    return {"small": {"objective": objectives(solves, "TotalProfit")[0]}}


@entry(
    "mikhail/StaffChain/staff_schedule",
    "executed",
    "The notebook was run with HiGHS for two pharmacies, four employees and seven days.",
)
def staff(notebook, path):
    stores, people, days = (37, 38), (115, 196, 217, 218), 7

    def read_csv(name, **options):
        frame = pd.read_csv(name, **options)
        for column, chosen in (("Shop", stores), ("Pharmacy_id", stores), ("Employee_id", people)):
            if column in frame:
                frame = frame[frame[column].isin(chosen)]
        return frame[frame["DayOfYear"] <= days] if "DayOfYear" in frame else frame

    text = "".join(json.loads(path.read_text())["cells"][23]["source"])
    lines = []
    for line in text.splitlines():
        if line.startswith("param cycleSchedule"):
            line = f"param cycleSchedule: {' '.join(str(day) for day in range(1, days + 1))} :="
        elif line.startswith('"'):
            line = " ".join(line.replace(";", "").split()[: days + 1]) + (";" if ";" in line else "")
        lines.append(line)
    _, solves = notebook(
        only=[4, 5, 8, 9, 11, 13, 15, 17, 19, 21, 23, 25],
        namespace={"read_csv": read_csv},
        replace=[
            ("pd.read_csv", "read_csv"),
            ("param nYearDayData = 31", f"param nYearDayData = {days}"),
            (text, "\n".join(lines)),
            ('solver="gurobi"', 'solver="highs"'),
            ("outlev=1 lim:time=300", "mip:gap=1e-7"),
        ],
    )
    assert solves[-1]["result"] == "solved"
    return {"objective": objectives(solves, "TotalProfit")[0]}


@entry(
    "jpbohorquez/bess/bess",
    "executed",
    "Year of case 2: objective printed in cell 29 (gap 0). First 120 hours: notebook run with SCIP and a zero gap; "
    "the months without hours are left out.",
)
def bess(notebook, path):
    result = {"year_case_2": {"objective": 232035.358441}}
    sheets = pd.read_excel(path.parent / "bess_input.xlsx", sheet_name=None)
    sheets["Time_Series"] = sheets["Time_Series"].head(120)
    sheets["Rates"] = sheets["Rates"][sheets["Rates"]["MONTHS"].isin(sheets["Time_Series"]["time_month_map"])]
    space, _ = notebook(
        only=[2, 12, 15, 17, 19],
        namespace={"sheets": sheets},
        replace=[("pd.read_excel(data_file, sheet_name=None)", "{k: v.copy() for k, v in sheets.items()}")],
        after="""
for case in (1, 2, 3):
    solve_model(ampl, case=case, solver="scip", scip_options="mip:gap=0")
""",
    )
    for case, solve in enumerate(space["_solves"], 1):
        assert solve["result"] == "solved"
        result[f"case_{case}"] = {"objective": solve["objectives"]["NetValue"]}
    return result


@entry(
    "jpbohorquez/generation_portfolio/generation_portfolio",
    "executed",
    "First 48 hours: notebook run with HiGHS. The value of the year agrees with the rounded one printed in cell 33 "
    "(782.52 MUSD, compared in the test through 'year_musd').",
)
def generation_portfolio(notebook, path):
    def read_excel(name, sheet_name=None):
        sheets = pd.read_excel(name, sheet_name=sheet_name)
        return {k: v[v["period"] <= 48] if "period" in v else v for k, v in sheets.items()}

    space, _ = notebook(
        only=[2, 19, 29],
        namespace={"read_excel": read_excel, "pd": pd},
        replace=[("pd.read_excel", "read_excel")],
        after="solve_model(ampl, scenario='S1', solver='highs')",
    )
    return {"year_musd": 782.52, "two_days": {"objective": space["_solves"][0]["objectives"]["TotalProfit"]}}


@entry(
    "jpbohorquez/uc-colombia/unit_commitment_colombia",
    "executed",
    "Whole day: objectives printed in cells 36 and 37 (the second with a gap of 9.2e-5, but GAMSPy confirms it with "
    "a gap of 1e-6). Eleven plants: models of cells 33 and 34 run with HiGHS and a zero gap.",
)
def colombia(notebook, path):
    plants = ["MIELI", "ALBAN", "CHIVOR", "PORCEII", "BARRANQUILLA3", "FLORES4CC", "GECELCA-32", "GUAJIRA1", "GUAJIRA2"]
    plants += ["PAIPA1", "PAIPA2"]

    def read_excel(name, sheet_name=None, index_col=None):
        value = pd.read_excel(path.parent / name, sheet_name=sheet_name, index_col=index_col)

        def chosen(frame):
            return frame[frame["plant"].isin(plants)] if "plant" in frame else frame[frame.index.isin(plants)]

        return {k: chosen(v) for k, v in value.items()} if isinstance(value, dict) else chosen(value)

    runs = """
small = dct_data | {k: [v * 0.2 for v in dct_data[k]] for k in dct_data if isinstance(dct_data[k], list)}
for reserve, name in ((False, "unit_commitment_detail.mod"), (True, "unit_commitment_reserve_detail.mod")):
    solve_model(
        ampl, name, "bids_20250513.xlsx", small, reserve=reserve, solver="highs", mp_options="mip:gap=0 mip:gapabs=1e-6"
    )
"""
    space, _ = notebook(
        only=[2, 17, 18, 22, 33, 34],
        namespace={"read_excel": read_excel},
        replace=[("pd.read_excel", "read_excel")],
        after=runs,
    )
    assert [solve["result"] for solve in space["_solves"]] == ["solved"] * 2
    small = [{"objective": solve["objectives"]["TotalCost"]} for solve in space["_solves"]]
    return {
        "energy": {"objective": 25326679.68518981},
        "energy_and_reserve": {"objective": 26331094.476067208},
        "small_energy": small[0],
        "small_energy_and_reserve": small[1],
    }


@entry(
    "mapgccv/finance/efficient_frontier",
    "executed",
    "Run on the synthetic data in data/ with Ipopt instead of CPLEX.",
    rtol=1e-6,
    atol=1e-12,
)
def efficient_frontier(notebook, path):
    data = json.loads((ROOT / "data" / "mapgccv" / "frontier.json").read_text())
    n = range(len(data["mu"]))
    space, _ = notebook(
        only=[4, 11, 13, 15, 17, 19],
        namespace={"mu": data["mu"], "cov": {(i, j): data["cov"][i][j] for i in n for j in n}},
        replace=[
            ('ampl.set_data(expected, set_name="A")', "ampl.set['A'] = range(len(mu)); ampl.param['mu'] = mu"),
            ("ampl.set_data(covar)", "ampl.param['S'] = cov"),
            ("option solver cplex", "option solver ipopt; option ipopt_options 'tol=1e-13 bound_relax_factor=0'"),
            ("> NUL", "> /dev/null"),
        ],
    )
    return {name: list(space["ampl"].param[name].to_dict().values()) for name in ("returns", "variances")}


@entry(
    "mapgccv/miscellaneous/Dynamic_routing_example",
    "executed",
    "Functions of the notebook run without the map until no subtour is left.",
)
def dynamic_routing(notebook, path):
    space, solves = notebook(
        only=[2, 11, 13, 15, 17, 19],
        namespace={"AMPL": Recorder, "pd": pd, "MagicMock": MagicMock},
        after="""
coordinates, distances = sample_data()
ampl.set_data(coordinates, set_name="NODES")
ampl.param["distance"] = {key: value[0] for key, value in distances.items()}
ampl.option["solver"] = "highs"
rounds = 0
while not solve_ampl(MagicMock()):
    rounds += 1
    assert rounds < 20
""",
    )
    return {"objective": solves[-1]["objectives"]["Tour_Length"]}


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value if value is None or isinstance(value, (str, int)) else float(value)


if __name__ == "__main__":
    upstream = Path(sys.argv[1]).resolve()
    recorded = json.loads(TARGET.read_text()) if TARGET.exists() else {}
    for model, case in ENTRIES.items():
        if len(sys.argv) > 2 and not any(part in model for part in sys.argv[2:]):
            continue

        def notebook(source=case["source"], **options):
            return run(source, upstream, **options)

        print(model, flush=True)
        recorded[model] = case | {"expected": clean(case["expected"](notebook, upstream / case["source"]))}
    recorded = {model: recorded[model] for model in ENTRIES if model in recorded}
    TARGET.write_text(json.dumps(recorded, indent=1, ensure_ascii=False) + "\n")
