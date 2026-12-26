"""Sudoku in a constraint programming and a MIP formulation (authors/mapgccv/miscellaneous/sudoku.ipynb).

GAMS has no all-different operator, so the CP formulation is replaced by its
MIP counterpart, which upstream gives too. The board is the first one that the
notebook draws with seed 1234. It has more than one solution; the objective
maximizes the number in the first cell.
"""

import gamspy as gp

BASE = 3
BOARD = "..7....4. 49....832 8..9...6. 1....4... 9.41..5.6 .7...8491 .29.8.6.. ......... .483.9...".split()


def solve():
    m = gp.Container()
    size = BASE * BASE
    r = gp.Set(m, "r", records=range(1, size + 1), description="rows")
    c = gp.Set(m, "c", records=range(1, size + 1), description="columns")
    n = gp.Set(m, "n", records=range(1, size + 1), description="numbers")
    b = gp.Set(m, "b", records=range(1, size + 1), description="subgrids")
    in_grid = gp.Set(m, "in_grid", domain=[b, r, c])
    in_grid[b, r, c] = gp.math.floor((gp.Ord(r) - 1) / BASE) * BASE + gp.math.floor(
        (gp.Ord(c) - 1) / BASE
    ) + 1 == gp.Ord(b)
    givens = [(i, j, int(v)) for i, row in enumerate(BOARD, 1) for j, v in enumerate(row, 1) if v != "."]
    fixed = gp.Parameter(m, "fixed", domain=[r, c], records=givens)

    cell = gp.Variable(m, "cell", type="integer", domain=[r, c], description="number in a cell")
    cell.lo[r, c] = 1
    cell.up[r, c] = size
    cell.fx[r, c].where[fixed[r, c]] = fixed[r, c]
    present = gp.Variable(m, "present", type="binary", domain=[n, r, c], description="cell holds the number")

    per_cell = gp.Equation(m, "per_cell", domain=[r, c])
    per_cell[r, c] = gp.Sum(n, present[n, r, c]) == 1
    per_row = gp.Equation(m, "per_row", domain=[n, r])
    per_row[n, r] = gp.Sum(c, present[n, r, c]) == 1
    per_column = gp.Equation(m, "per_column", domain=[n, c])
    per_column[n, c] = gp.Sum(r, present[n, r, c]) == 1
    per_grid = gp.Equation(m, "per_grid", domain=[n, b])
    per_grid[n, b] = gp.Sum(in_grid[b, r, c], present[n, r, c]) == 1
    link = gp.Equation(m, "link", domain=[r, c])
    link[r, c] = gp.Sum(n, gp.Ord(n) * present[n, r, c]) == cell[r, c]

    sudoku = gp.Model(m, "sudoku", equations=m.getEquations(), problem="MIP", sense="max", objective=1 * cell["1", "1"])
    sudoku.solve(options=gp.Options(relative_optimality_gap=0))
    assert sudoku.status == gp.ModelStatus.OptimalGlobal
    level = cell.toDict()
    grid = ["".join(str(round(level[i, j])) for j in c.toList()) for i in r.toList()]
    return {"objective": sudoku.objective_value, "grid": grid}


if __name__ == "__main__":
    print(solve())
