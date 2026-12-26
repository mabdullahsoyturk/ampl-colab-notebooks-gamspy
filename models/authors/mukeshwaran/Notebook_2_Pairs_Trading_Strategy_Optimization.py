"""Thresholds of pairs trading (authors/mukeshwaran/Notebook_2_Pairs_Trading_Strategy_Optimization.ipynb).

For each pair of stocks, the Sharpe ratios of a few simulated thresholds are
interpolated with Gaussian kernels, and the interpolation is maximized. The
samples come from backtests on the synthetic prices of the notebook. The
function has several local maxima; SCIP finds the global one
and CONOPT polishes it (upstream: Knitro, a local solver).
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[3] / "data" / "mukeshwaran" / "notebook_2.json"
SIGMA = 0.3


def solve():
    samples = json.loads(DATA.read_text())
    m = gp.Container()
    s = gp.Set(m, "s", records=range(max(map(len, samples.values()))), description="samples")
    at_entry, at_exit, sharpe = (gp.Parameter(m, name, domain=s) for name in ("at_entry", "at_exit", "sharpe"))
    entry, exit_ = gp.Variable(m, "entry"), gp.Variable(m, "exit")
    entry.lo, entry.up, exit_.lo, exit_.up = 0.5, 2.5, 0.1, 1.5
    order = gp.Equation(m, "order")
    order[...] = entry >= exit_
    kernel = gp.Variable(m, "kernel", type="positive", domain=s)
    kernel.up[s] = 1
    define_kernel = gp.Equation(m, "define_kernel", domain=s)
    define_kernel[s] = kernel[s] == gp.math.exp(
        -(gp.math.sqr(entry - at_entry[s]) + gp.math.sqr(exit_ - at_exit[s])) / (2 * SIGMA**2)
    )
    predicted = gp.Variable(m, "predicted")
    define_predicted = gp.Equation(m, "define_predicted")
    define_predicted[...] = predicted * gp.Sum(s, kernel[s]) == gp.Sum(s, sharpe[s] * kernel[s])
    thresholds = gp.Model(m, "thresholds", equations=m.getEquations(), problem="NLP", sense="max", objective=predicted)

    result = {}
    for pair, rows in samples.items():
        for column, parameter in enumerate((at_entry, at_exit, sharpe)):
            parameter.setRecords([(n, row[column]) for n, row in enumerate(rows)])
        predicted.lo, predicted.up = min(row[2] for row in rows), max(row[2] for row in rows)
        thresholds.solve(
            solver="SCIP",
            options=gp.Options(relative_optimality_gap=1e-6, time_limit=60),
        )
        assert thresholds.status == gp.ModelStatus.OptimalGlobal, thresholds.status
        thresholds.solve(solver="CONOPT")  # from this point, for a smaller error of the constraints
        assert thresholds.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal), thresholds.status
        result[pair] = {
            "objective": thresholds.objective_value,
            "entry": float(entry.toValue()),
            "exit": float(exit_.toValue()),
        }
    return result


if __name__ == "__main__":
    print(solve())
