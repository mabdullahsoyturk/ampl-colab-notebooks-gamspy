"""N queens as a feasibility problem (authors/glebbelov/miscellaneous/nqueens.ipynb).

The three alldiff constraints on the row of each column are written with a binary per square: one queen per column and
row, at most one per diagonal.
"""

import gamspy as gp

N = 20


def solve():
    m = gp.Container()
    d = gp.Set(m, "d", records=range(1 - N, 2 * N + 1), description="diagonals")
    i = gp.Set(m, "i", domain=d, records=range(1, N + 1), description="rows")
    j = gp.Alias(m, "j", i)
    x = gp.Variable(m, "x", type="binary", domain=[i, j], description="1 if a queen is in row i of column j")

    column = gp.Equation(m, "column", domain=j)
    column[j] = gp.Sum(i, x[i, j]) == 1
    row = gp.Equation(m, "row", domain=i)
    row[i] = gp.Sum(j, x[i, j]) == 1
    diagonal = gp.Equation(m, "diagonal", domain=d)
    diagonal[d].where[d.val >= 2] = gp.Sum([i, j], x[i, j].where[i.val + j.val == d.val]) <= 1
    anti_diagonal = gp.Equation(m, "anti_diagonal", domain=d)
    anti_diagonal[d].where[d.val <= N - 1] = gp.Sum([i, j], x[i, j].where[i.val - j.val == d.val]) <= 1

    model = gp.Model(m, "nqueens", equations=m.getEquations(), problem="MIP", sense=gp.Sense.FEASIBILITY)
    model.solve()
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    queens = [(int(r), int(c)) for (r, c), v in x.toDict().items() if v > 0.5]
    lines = [{r for r, _ in queens}, {c for _, c in queens}, {r + c for r, c in queens}, {r - c for r, c in queens}]
    return {"queens": len(queens), "distinct": [len(line) for line in lines], "position": sorted(queens)}


if __name__ == "__main__":
    print(solve())
