"""Three functions of one variable (authors/gomfy/ampl-lecture/intro_to_optimization.ipynb).

The multimodal function is minimised with the local solver KNITRO from 0 and from 1.5, and to global optimality with
SCIP (upstream: Ipopt and Gurobi). For SCIP the variable is bounded to [-100, 100].
"""

import math

import gamspy as gp
import gamspy.math as gpm


def solve():
    m = gp.Container()
    x = gp.Variable(m, "x")
    not_so_easy = gp.Model(m, "not_so_easy", problem="NLP", sense="min", objective=(x - 1) ** 2 + x)
    difficult = gp.Model(m, "difficult", problem="NLP", sense="min", objective=(x - 1) ** 2 - gpm.log(x + 1))
    waves = 1 + (x - 2) ** 2 - gpm.cos(2 * math.pi * x)
    non_convex = gp.Model(m, "non_convex", problem="NLP", sense="min", objective=waves)
    non_convex_global = gp.Model(m, "non_convex_global", problem="MINLP", sense="min", objective=waves)

    def local(model, start=0.0):
        x.l[...] = start
        model.solve(solver="KNITRO")
        assert model.status == gp.ModelStatus.OptimalLocal
        return {"objective": model.objective_value, "x": float(x.toValue())}

    result = {
        "not_so_easy": local(not_so_easy),
        "difficult": local(difficult),
        "non_convex_from_0": local(non_convex),
        "non_convex_from_1_5": local(non_convex, 1.5),
    }
    x.lo[...], x.up[...] = -100, 100
    # The optimum is 0, so a relative gap is meaningless: SCIP stops at the absolute gap and reports 'feasible'.
    non_convex_global.solve(solver="SCIP", options=gp.Options(absolute_optimality_gap=1e-7))
    assert non_convex_global.objective_value - non_convex_global.objective_estimation <= 1e-7
    result["non_convex_global"] = {"objective": non_convex_global.objective_value, "x": float(x.toValue())}
    return result


if __name__ == "__main__":
    print(solve())
