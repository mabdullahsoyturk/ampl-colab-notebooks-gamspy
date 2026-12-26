"""Reference values printed in the saved outputs of the upstream notebooks, for models that cannot be run here.

    python oracle/a_published.py

Most of these models exceed the limits of the AMPL demo licence (500 variables and constraints for linear, 300 for
nonlinear models). The values are copied from the cells named in the note.
"""

import json
from pathlib import Path

EXPECTED = Path(__file__).resolve().parent / "expected_a.json"
GLEB, EDUARDO, FILIPE = "authors/glebbelov/", "authors/eduardosalaz/", "authors/fdabrandao/"

# model: (note, tolerances, expected)
PUBLISHED = {
    FILIPE + "cookbook/batch_processessing": (
        "Cell 34, printed with two decimals.",
        {"atol": 0.005},
        {"objective": 4870.33},
    ),
    FILIPE + "vpsolver/vpsolver": ("Cell 12.", {}, {"objective": 33}),
    GLEB + "conic/logistic_regression": (
        "Cell 35, conic model solved with MOSEK; the direct formulation is equivalent.",
        {},
        {"conic": {"0_1": 9.118865748, "1": 18.77638933, "10": 39.26932934}},
    ),
    GLEB + "modeling-practice/declared_bounds_bigm": (
        "Cell 8, printed with one decimal.",
        {"atol": 0.05},
        {
            "implication_on_sum": {"root_bound": 14587.8, "optimum": 21626.7},
            "named_and_bounded": {"root_bound": 19743.6, "optimum": 21626.7},
        },
    ),
    GLEB + "modeling-practice/model_as_evaluator": (
        "Cells 9, 11 and 13. The entering state is printed with two decimals.",
        {"atol": 0.005},
        {
            "closing_plain": "infeasible",
            "closing_elastic": 289639.816792,
            "entering_state": 20873.31,
            "status_quo": 18273.191743,
            "objective": 14660.957336,
            "open": [1, 2, 4, 5, 7, 9, 10, 11, 13],
            "evaluations": 55,
        },
    ),
    GLEB + "modeling-practice/perspective_unit_commitment": (
        "Cell 10, printed with one decimal; there the MIP gap is 1e-6 or less.",
        {"atol": 0.05},
        {
            "10x48": {
                "binary_epigraph": {"root_bound": 676889.1, "optimum": 711374.8},
                "binary_perspective": {"root_bound": 711143.2, "optimum": 711374.8},
            },
            "20x96": {
                "binary_epigraph": {"root_bound": 2427424.7, "optimum": 2592323.0},
                "binary_perspective": {"root_bound": 2591724.1, "optimum": 2592323.0},
            },
        },
    ),
    GLEB + "modeling-tips/tip8_aircrew_trainees_seniority": (
        "Cells 33, 36 and 40; the averages are printed with four digits.",
        {"atol": 5.1e-5},
        {
            "ranked": {
                "average_violation": 0.5183,
                "unwanted_seniority1": 132,
                "unwanted_seniority2": 62,
            },
            "averaged": {"average_violation": 0.4767, "unwanted2": 0, "imbalance": 0},
        },
    ),
    GLEB + "nonlinear/min_pairwise_distance_ratio/min_pairw_dist_ratio": (
        "Cell 21, best solution of Xpress Global within 30 s, not proven optimal upstream.",
        {},
        {"objective": 0.2763932056861722},
    ),
    GLEB + "nonlinear/pooling/pooling": (
        "Cells 25 and 32, local optima printed with six digits.",
        {"atol": 5},
        {"linear": 4233070, "exponential": 4810820},
    ),
    GLEB + "portfolio/portfolio_factor_model": (
        "Cell 27 (HiGHS), instance with 100 assets.",
        {},
        {"covariance_model": 2.889499379, "factor_model": 2.889499379},
    ),
    GLEB + "scheduling/color_change/color_change_scheduling": ("Cell 20.", {}, {"objective": 16.92832484}),
    GLEB + "scheduling/party1/party1": (
        "Feasibility problem with many solutions, solved upstream in cell 10. The model file checks the schedule.",
        {},
        {"visits": 78},
    ),
    GLEB + "solver-features/diverse_alternatives_mga": (
        "Cells 8, 15, 22 and 27. Only the first alternatives are compared: the later distances depend on which plan is "
        "returned. The distance with output is printed with two decimals and has a MIP gap of 1e-4.",
        {"atol": 0.01},
        {"objective": 483106, "first_distance": {"decision": 26, "type": 8, "output": 40.25}},
    ),
    EDUARDO + "hydrogen/hydrogen_operations": ("Cell 14.", {}, {"objective": 16916.22954}),
    EDUARDO + "minelib/MineLib_AMPL": (
        "Cells 19 to 21.",
        {},
        {"upit": 26086899.03, "cpit": 24176864.82, "pcpsp": 24176864.82},
    ),
}


def main():
    expected = json.loads(EXPECTED.read_text())
    for model, (note, tolerances, values) in PUBLISHED.items():
        entry = {"source": f"{model}.ipynb", "kind": "published", "note": note}
        expected[f"models/{model}.py"] = entry | tolerances | {"expected": values}
    EXPECTED.write_text(json.dumps(dict(sorted(expected.items())), indent=2) + "\n")


if __name__ == "__main__":
    main()
