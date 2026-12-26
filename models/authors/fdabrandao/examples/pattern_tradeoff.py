"""Roll cutting: number of rolls against waste (authors/fdabrandao/examples/pattern_tradeoff.ipynb).

Revision 1 minimises either objective with unlimited overruns. Revision 2 minimises the waste while the overrun limit
is lowered from 9 until the roll count reaches its minimum.
"""

import gamspy as gp
import pandas as pd

ROLL_WIDTH = 64.5
ORDERS = {6.77: 10, 7.56: 40, 17.46: 33, 18.76: 10}
PATTERNS = pd.DataFrame(
    [
        [0, 1, 1, 0, 3, 2, 0, 1, 4],
        [1, 0, 2, 1, 1, 4, 6, 5, 2],
        [0, 1, 0, 2, 1, 0, 1, 1, 1],
        [3, 2, 2, 1, 1, 1, 0, 0, 0],
    ],
    index=[str(w) for w in ORDERS],
    columns=[str(n) for n in range(1, 10)],
)


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=PATTERNS.index, description="widths")
    j = gp.Set(m, "j", records=PATTERNS.columns, description="patterns")
    orders = gp.Parameter(m, "orders", domain=i, records=[(str(w), n) for w, n in ORDERS.items()])
    nbr = gp.Parameter(m, "nbr", domain=[i, j], records=PATTERNS, uels_on_axes=True)
    over_lim = gp.Parameter(m, "over_lim", records=10)

    cut = gp.Variable(m, "cut", type="integer", domain=j)
    fulfill = gp.Equation(m, "fulfill", domain=i)
    fulfill[i] = gp.Sum(j, nbr[i, j] * cut[j]) >= orders[i]
    limit_overrun = gp.Equation(m, "limit_overrun", domain=i)
    limit_overrun[i] = gp.Sum(j, nbr[i, j] * cut[j]) <= orders[i] + over_lim

    number = gp.Sum(j, cut[j])
    waste = gp.Sum(j, cut[j] * (ROLL_WIDTH - gp.Sum(i, i.val * nbr[i, j])))
    infeasible = (
        gp.ModelStatus.InfeasibleGlobal,
        gp.ModelStatus.IntegerInfeasible,
        gp.ModelStatus.InfeasibleNoSolution,
    )

    def minimize(name, objective, equations):
        model = gp.Model(m, name, equations=equations, problem="MIP", sense="min", objective=objective)
        model.solve(options=gp.Options(relative_optimality_gap=0))
        if model.status in infeasible:
            return None
        assert model.status == gp.ModelStatus.OptimalGlobal
        rolls = sum(cut.toDict().values())
        return model.objective_value, round(rolls)

    result = {
        "min_number": minimize("number1", number, [fulfill])[0],
        "min_waste": minimize("waste1", waste, [fulfill])[0],
    }

    # Several plans have the same waste and the notebook reports the roll count of whichever one the solver returns.
    # Here a second solve finds the smallest number of rolls for that waste.
    bounded = [fulfill, limit_overrun]
    fewest = minimize("number2", number, bounded)[0]
    keep_waste = gp.Equation(m, "keep_waste")
    waste_by_limit, number_by_limit = {}, {}
    for limit in range(9, -1, -1):
        over_lim.setRecords(limit)
        solution = minimize("waste2", waste, bounded)
        if solution is None:
            break
        waste_by_limit[str(limit)] = solution[0]
        keep_waste[...] = waste <= solution[0] + 1e-6
        rolls = minimize("number3", number, [*bounded, keep_waste])[0]
        number_by_limit[str(limit)] = rolls
        if rolls <= fewest + 1e-6:
            break
    return {**result, "fewest_rolls": fewest, "waste_by_limit": waste_by_limit, "number_by_limit": number_by_limit}


if __name__ == "__main__":
    print(solve())
