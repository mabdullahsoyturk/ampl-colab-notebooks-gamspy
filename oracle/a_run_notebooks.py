"""Run the upstream notebooks with AMPL and record their results in oracle/expected_a.json.

    python oracle/a_run_notebooks.py <checkout of ampl/colab.ampl.com> [text in the model path ...]

Needs amplpy and the AMPL modules (base, highs, coin, gurobi, cplex, ...) from https://pypi.ampl.com; no licence is
activated. Entries of other kinds in expected_a.json are kept as they are.
"""

import json
import os
import sys
from pathlib import Path

os.environ["COLAB_SYNTHETIC_DATA"] = "1"  # the notebooks with market data have a switch for synthetic prices

from a_notebook import objective, run  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = ROOT / "oracle" / "expected_a.json"


def obj(ns):
    return objective(ns["ampl"])


def expr(text):
    """Value of an AMPL expression."""
    return lambda ns: ns["ampl"].get_value(text)


def var(name):
    return lambda ns: {str(k): v for k, v in ns["ampl"].var[name].to_dict().items()}


def dual(name):
    return lambda ns: {str(k): v for k, v in ns["ampl"].con[name].to_dict().items()}


def table(text):
    return lambda ns: {str(k): v for k, v in ns["ampl"].get_data(text).to_dict().items()}


def nested(out):
    """Turn {'a.b': v} into {'a': {'b': v}}."""
    result = {}
    for key, value in out.items():
        head, _, tail = key.partition(".")
        if tail:
            result.setdefault(head, {})[tail] = value
        else:
            result[key] = value
    return result


BOOK, LECTURE = "ampl-book/", "ampl-lecture/"
FILIPE, GYORGY = "authors/fdabrandao/", "authors/gomfy/"
GLEB, EDUARDO = "authors/glebbelov/", "authors/eduardosalaz/"
# The notebooks solve with the default MIP gap of 1e-4; exact optima are recorded here.
EXACT = ('SOLVER = "highs"', 'ampl.option["mp_options"] = "mip:gap=0"\nSOLVER = "highs"')
CARDINALITY = 'ampl.param["card_ub"] = 3\nampl.param["target_volatility"] = 0.15\nampl.solve('
OPEN = "{i in FACILITIES: facility_open[i] > 0.5} 1"


def opened(name="ampl"):
    return lambda ns: sorted(ns[name].get_data(OPEN).to_dict())


# model: {notebook, capture: {cell: {result: function}}}, optional skip, replace, stop, note, rtol
SPECS = {
    BOOK + "diet": {"capture": {6: {"objective": obj, "buy": var("Buy")}}},
    BOOK + "multmip1": {"capture": {6: {"objective": obj}}},
    BOOK + "net1": {"capture": {6: {"objective": obj}}},
    BOOK + "nltrans": {
        "capture": {6: {"objective": obj}},
        "note": "Local optimum. The saved output shows 354280.48 from an older Ipopt with looser convergence.",
    },
    BOOK + "prod": {"capture": {6: {"objective": obj, "x": var("X")}}},
    BOOK + "steel": {"capture": {6: {"objective": obj, "make": var("Make")}}},
    BOOK + "transp": {"capture": {6: {"objective": obj}}},
    LECTURE + "diet_case_study": {
        "capture": {
            6: {"diet0": obj},
            15: {"diet": obj},
            17: {"diet2": lambda ns: ns["ampl"].solve_result},
            21: {"diet2a": obj},
            26: {"diet2a_integer": obj},
        }
    },
    LECTURE + "economic_eq_lecture": {
        "capture": {
            6: {"objective": obj, "level": var("Level"), "demand_dual": dual("Demand")},
            11: {
                "mcp_cost": expr("sum {j in ACT} cost[j] * Level[j]"),
                "mcp_level": var("Level"),
                "mcp_price": var("Price"),
            },
        }
    },
    LECTURE + "nltrans_lecture": {
        "capture": {10: {"objective": obj}, 22: {"concave_objective": obj}},
        "skip": [8, 14, 15, 19],
        "note": "Local optima. The skipped cells assert solver failures of an old Ipopt.",
    },
    LECTURE + "steel_lecture": {
        "capture": {
            7: {"steel.objective": obj, "steel.make": var("Make")},
            11: {"steel2.objective": obj, "steel2.make": var("Make")},
            16: {"steel3.objective": obj, "steel3.make": var("Make")},
            23: {
                "steel4.objective": obj,
                "steel4.make": var("Make"),
                "steel4.time_dual": dual("Time"),
                "steel4.make_reduced_cost": table("{p in PROD} Make[p].rc"),
            },
        }
    },
    LECTURE + "transp_lecture": {"capture": {6: {"objective": obj}, 10: {"assignment_objective": obj}}},
    "template/minimal": {"capture": {3: {"objective": obj}}},
    FILIPE + "chatgpt/christmas": {
        "capture": {12: {"budget_50": obj}, 14: {"budget_100": obj}, 16: {"budget_30": obj}},
    },
    FILIPE + "examples/magics": {"capture": {12: {"objective": obj}}},
    FILIPE + "examples/pattern_enumeration": {
        "capture": {16: {"objective": obj, "n_patterns": lambda ns: len(ns["patmat"])}},
        "replace": [("solver=", 'gurobi_options="mipgap=0", solver=')],
    },
    FILIPE + "examples/pattern_generation": {
        "capture": {18: {"lp_objective": obj}},
        "stop": 18,
        "note": "The integer master gives 19 upstream and here, but depends on the patterns generated, so only the LP "
        "bound is compared.",
    },
    FILIPE + "examples/pattern_tradeoff": {
        "capture": {
            7: {"min_number": obj},
            9: {"min_waste": obj},
            17: {
                "fewest_rolls": lambda ns: ns["min_number"],
                "waste_by_limit": lambda ns: ns["min_waste"],
            },
        },
        "note": "Upstream records a limit only when the roll count improves; its roll counts belong to one of several "
        "optimal plans, so only the waste is compared.",
    },
    FILIPE + "quick-start/nativediet": {
        "capture": {
            8: {"objective": obj},
            10: {"dearer_beef_and_ham": obj, "diet_dual": dual("Diet")},
            12: {"all_prices_changed": obj, "buy": var("Buy")},
        }
    },
    GYORGY + "ampl-lecture/intro_to_linear_programming": {
        "capture": {
            22: {"lemonade_stand.objective": obj, "lemonade_stand.lemonade": expr("lemonade")},
            27: {"mulled_wine_stand.objective": obj},
        }
    },
    GYORGY + "ampl-lecture/intro_to_optimization": {
        "capture": {
            10: {"not_so_easy.objective": obj, "not_so_easy.x": expr("x")},
            18: {"difficult.objective": obj, "difficult.x": expr("x")},
            28: {"non_convex_from_0.objective": obj},
            33: {"non_convex_global.objective": obj},
            34: {"non_convex_from_1_5.objective": obj},
        },
        "stop": 34,
        "note": "From 0 the local solvers may stop in different local minima.",
    },
    GYORGY + "ampl-lecture/network": {
        "capture": {12: {"max_flow": obj}, 19: {"shortest_path": obj}},
    },
    GYORGY + "ampl-lecture/plot_feasible_region": {"capture": {6: {"objective": obj, "make": var("make")}}, "stop": 6},
    GYORGY + "ampl-lecture/production_model": {
        "capture": {
            38: {"lemonade": obj},
            41: {"mulled_wine": obj},
            49: {"two_seasons": obj},
            52: {"two_seasons_with_cups": obj},
        },
        "stop": 52,
    },
    GYORGY + "dev/floc_1": {
        "notebook": GYORGY + "dev/1_floc",
        "capture": {
            15: {"low.objective": obj, "low.open": opened()},
            17: {"medium.objective": obj, "medium.open": opened()},
            19: {"high.objective": obj, "high.open": opened()},
        },
        "note": "Upstream issue: floc_low.dat repeats the medium demand, so the low and medium costs are equal.",
    },
    GYORGY + "dev/stoch_floc_2": {
        "notebook": GYORGY + "dev/2_stoch_floc",
        "capture": {10: {"objective": obj, "open": opened()}},
    },
    GYORGY + "dev/benders_stoch_floc_3": {
        "notebook": GYORGY + "dev/3_benders_stoch_floc",
        "capture": {16: {"objective": expr("total_cost"), "iterations": expr("nITER"), "open": opened()}},
    },
    GYORGY + "dev/debug_infeas": {
        "capture": {8: {"infeasible": lambda ns: ns["ampl"].solve_result == "infeasible"}},
        "stop": 9,
        "note": "AMPL's presolve message 'body <= 4 cannot be >= 5; difference = -1' is the violation of 1.",
    },
    GYORGY + "energy/capacity_expansion": {"capture": {10: {"objective": obj}}},
    GYORGY + "energy/unit_commitment": {"capture": {25: {"objective": obj}}, "stop": 25},
    GYORGY + "miscellaneous/pricing_and_target_market": {
        "capture": {12: {"objective": obj}},
    },
}


def price_table(name):
    return lambda ns: {str(r.price): {"cost": r.cost, "short": r.short_MW} for r in ns[name].itertuples()}


def pareto(ns):
    """Emissions of the sweep and the cost of the efficient points (cell 21, both rounded to 0.01 upstream)."""
    keys = [str(t).replace(".", "_") for t in (0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10)]
    points = [{"emissions": e, "cost": r["cost"]} for e, r in zip(ns["front"].emissions, ns["rows"])]
    return dict(zip(keys, points))


def bids(key):
    return lambda ns: {str(r["Demand (MW)"]): r[key] for r in ns["all_results"]["gurobi"]}


SPECS |= {
    FILIPE + "global/christmas_tree": {
        "capture": {
            10: {"three_ornaments": expr("MinEuclideanDistance")},
            18: {"distance": lambda ns: [v["objective_value"] for v in ns["solve_info"].values()]},
        },
        "stop": 18,
        "rtol": 1e-4,
        "note": "Global optima of Gurobi with its default gap of 1e-4, hence the tolerance.",
    },
    FILIPE + "amplpyfinance/amplpyfinance_vs_amplpy": {
        "capture": {
            10: {"min_volatility": obj},
            15: {"efficient_risk": obj},
            20: {"market_neutral": obj},
            25: {"max_sharpe": obj},
            30: {"quadratic_utility": obj},
            36: {"sector_constraints": obj},
            41: {"cardinality": obj},
        },
        "replace": [
            (CARDINALITY + 'solver="gurobi")', CARDINALITY + 'solver="mosek", mosek_options="mip:gap=1e-9")'),
            ('ampl.solve(solver="gurobi")', 'ampl.solve(solver="gurobi", gurobi_options="bar:qcptol=1e-9")'),
        ],
        "note": "Run with the synthetic prices of the notebook, so the values differ from its saved output. The "
        "cardinality model is solved with MOSEK: Gurobi's integrality tolerance admits a fourth asset at 1e-5.",
    },
    GLEB + "conic/hydrothermal": {
        "capture": {8: {"objective": lambda ns: ns["m"].obj["Cost"].value()}},
    },
    GLEB + "miscellaneous/nqueens": {
        "replace": [("int(r) - 1, int(c) - 1", "round(r) - 1, round(c) - 1")],
        "capture": {
            6: {
                "queens": lambda ns: len(ns["queens"]),
                "distinct": lambda ns: [
                    len({f(int(r), int(c)) for r, c in ns["queens"]})
                    for f in (lambda r, c: r, lambda r, c: c, lambda r, c: r + c, lambda r, c: r - c)
                ],
            }
        },
        "note": "Feasibility problem with many solutions; compared are the numbers of distinct rows, columns and "
        "diagonals. The notebook truncates the solution values with int(), replaced by round() here.",
    },
    GLEB + "miscellaneous/sched_numberof": {"capture": {16: {"objective": obj}}},
    GLEB + "miscellaneous/sol-check": {
        "capture": {4: {}, 6: {"objective": obj}, 15: {"objective_without_tolerance": obj}},
        "note": "The second value is wrong on purpose: the notebook sets the comparison tolerance to 0.",
    },
    GLEB + "modeling-practice/mp2nl_logic_and_complementarity": {
        "capture": {8: {"objective": obj}, 10: {"without_pick": obj}},
        "stop": 10,
    },
    GLEB + "modeling-tips/tip6_robust_linear_programming": {
        "capture": {8: {"objective": obj}},
        "stop": 8,
    },
    GLEB + "solver-features/iis_unit_commitment": {
        "capture": {
            9: {"objective": expr("Cost")},
            11: {"outage_infeasible": lambda ns: ns["ampl"].solve_result == "infeasible"},
        },
        "replace": [EXACT],
        "stop": 13,
    },
    GLEB + "solver-features/priced_relaxation": {
        "capture": {
            12: {"outage_curve": price_table("outage_curve")},
            14: {"full_fleet_curve": price_table("full_curve")},
        },
        "replace": [EXACT],
    },
    GLEB + "solver-features/hierarchy_tolerances_pareto": {
        "capture": {
            9: {"cheapest": lambda ns: ns["ends"]["Total_Cost"]["Cost"]},
            11: {"starts": lambda ns: ns["stats"]["Starts"]["pass optimum"]},
            21: {"front": pareto},
        },
        "replace": [EXACT],
        "atol": 0.01,
        "note": "The notebook rounds costs and emissions to 0.01, hence the absolute tolerance.",
    },
    EDUARDO + "bilevel/bilevel_introduction": {
        "capture": {6: {"objective": obj, "x": expr("x"), "y": expr("y")}},
        "stop": 6,
    },
    EDUARDO + "bilevel/bilevel_markets": {
        "capture": {13: {"profit": bids("Coal Profit ($)"), "price": bids("Price ($/MWh)")}},
        "skip": [12],
        "replace": [
            ('        {"name": "baron", "options": "outlev=0"},\n', ""),
            ("    # Generator data\n", "    ampl.read('bilevel_market.mod')\n"),
        ],
        "stop": 13,
        "note": "The notebook also runs BARON (needs a licence); its saved values are equal.",
    },
}


def main():
    upstream, wanted = Path(sys.argv[1]).resolve(), sys.argv[2:]
    expected = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
    for model, spec in SPECS.items():
        if wanted and not any(text in model for text in wanted):
            continue
        notebook = spec.get("notebook", model) + ".ipynb"
        out = run(upstream / notebook, spec["capture"], spec.get("skip", ()), spec.get("replace", ()), spec.get("stop"))
        entry = {"source": notebook, "kind": "executed"}
        entry |= {key: spec[key] for key in ("note", "rtol", "atol") if key in spec}
        expected[f"models/{model}.py"] = entry | {"expected": nested(out)}
        print(model, json.dumps(out)[:300], file=sys.stderr)
    EXPECTED.write_text(json.dumps(dict(sorted(expected.items())), indent=2) + "\n")


if __name__ == "__main__":
    main()
