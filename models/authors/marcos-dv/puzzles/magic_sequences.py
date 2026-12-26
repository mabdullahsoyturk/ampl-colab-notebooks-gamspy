"""Magic sequences: number i occurs s[i] times (authors/marcos-dv/puzzles/magic_sequences.ipynb).

Upstream writes the definition with the counting operator `exactly`. The MIP
uses a binary b[i, j] for s[j] = i, so that s[i] is a sum of binaries, plus the
two redundant sums of the reinforced model. With b, the distance |s - s0| to
the first solution is linear, and maximizing it shows if a second one exists.
"""

import gamspy as gp


def sequences(n):
    """The magic sequence of length n and the one farthest from it, None if there is none."""
    m = gp.Container()
    j = gp.Set(m, "j", records=range(n), description="positions and numbers")
    i = gp.Alias(m, "i", j)
    value = gp.Parameter(m, "value", domain=j)
    value[j] = gp.Ord(j) - 1
    b = gp.Variable(m, "b", type="binary", domain=[i, j], description="number i is at position j")
    s = gp.Variable(m, "s", type="positive", domain=j)

    one_number = gp.Equation(m, "one_number", domain=j)
    one_number[j] = gp.Sum(i, b[i, j]) == 1
    number = gp.Equation(m, "number", domain=j)
    number[j] = s[j] == gp.Sum(i, value[i] * b[i, j])
    count = gp.Equation(m, "count", domain=i)
    count[i] = s[i] == gp.Sum(j, b[i, j])
    sum_elements = gp.Equation(m, "sum_elements")
    sum_elements[...] = gp.Sum(j, s[j]) == n
    sum_positions = gp.Equation(m, "sum_positions")
    sum_positions[...] = gp.Sum(j, value[j] * s[j]) == n

    s0 = gp.Parameter(m, "s0", domain=j)
    magic = gp.Model(
        m,
        "magic",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum([i, j], gp.math.abs(value[i] - s0[j]) * b[i, j]),
    )
    magic.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=1))
    if magic.status in (
        gp.ModelStatus.IntegerInfeasible,
        gp.ModelStatus.InfeasibleGlobal,
        gp.ModelStatus.InfeasibleNoSolution,
    ):
        return None, None
    assert magic.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), magic.status
    s0[j] = gp.math.Round(s.l[j])
    first = [round(s0.toDict().get(str(k), 0)) for k in range(n)]
    magic.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=0))
    assert magic.status == gp.ModelStatus.OptimalGlobal, magic.status
    if magic.objective_value < 0.5:
        return first, None
    return first, [round(s.toDict().get(str(k), 0)) for k in range(n)]


def solve(n_max=15):
    found = {n: sequences(n) for n in range(2, n_max + 1)}
    return {
        "sequence": {str(n): first for n, (first, other) in found.items() if other is None},
        "several": {str(n): sorted(pair) for n, pair in found.items() if pair[1] is not None},
    }


if __name__ == "__main__":
    print(solve())
