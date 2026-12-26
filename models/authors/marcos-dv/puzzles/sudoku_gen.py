"""Generate a sudoku with a unique solution (authors/marcos-dv/puzzles/sudoku_gen.ipynb).

A full board is given. One clue after the other is released and the use of its
digit is minimized: if the minimum is still 1, the clue is not needed. The
order of the tiles is shuffled as in the notebook, with a fixed seed.
"""

import itertools
import random

import gamspy as gp

FIRST_ROWS = ["123456789", "456789123", "789123456", "231564897", "564897231", "897231564"]
BOARD = [*FIRST_ROWS, "312645978", "645978312", "978312645"]


def solve(seed=1):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 10), description="rows")
    j = gp.Set(m, "j", records=range(1, 10), description="columns")
    k = gp.Set(m, "k", records=range(1, 10), description="digits")
    s = gp.Set(m, "s", records=range(9), description="squares")
    in_square = gp.Set(
        m,
        "in_square",
        domain=[s, i, j],
        records=[(r // 3 * 3 + c // 3, r + 1, c + 1) for r in range(9) for c in range(9)],
    )
    x = gp.Variable(m, "x", type="binary", domain=[i, j, k])
    rows = gp.Equation(m, "rows", domain=[i, k])
    rows[i, k] = gp.Sum(j, x[i, j, k]) == 1
    columns = gp.Equation(m, "columns", domain=[j, k])
    columns[j, k] = gp.Sum(i, x[i, j, k]) == 1
    squares = gp.Equation(m, "squares", domain=[s, k])
    squares[s, k] = gp.Sum(in_square[s, i, j], x[i, j, k]) == 1
    tiles = gp.Equation(m, "tiles", domain=[i, j])
    tiles[i, j] = gp.Sum(k, x[i, j, k]) == 1

    clue = gp.Set(
        m, "clue", domain=[i, j, k], records=[(r + 1, c + 1, BOARD[r][c]) for r in range(9) for c in range(9)]
    )
    fill = gp.Equation(m, "fill", domain=[i, j, k])
    fill[clue] = x[clue] == 1
    released = gp.Set(m, "released", domain=[i, j, k])
    sudoku = gp.Model(
        m, "sudoku", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum(released, x[released])
    )

    order = list(itertools.product(range(1, 10), repeat=2))
    random.Random(seed).shuffle(order)
    template = [list(row) for row in BOARD]
    for r, c in order:
        tile = (str(r), str(c), BOARD[r - 1][c - 1])
        released.setRecords([tile])
        clue[tile] = False
        sudoku.solve(solver="CPLEX")
        assert sudoku.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), sudoku.status
        if sudoku.objective_value > 0.5:
            template[r - 1][c - 1] = "."
        else:  # another solution exists without the clue
            clue[tile] = True
    return {"template": ["".join(row) for row in template]}


if __name__ == "__main__":
    print(*solve()["template"], sep="\n")
