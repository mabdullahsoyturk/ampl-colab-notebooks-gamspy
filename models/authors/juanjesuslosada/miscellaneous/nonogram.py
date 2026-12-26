"""Nonogram puzzle as an integer feasibility problem (authors/juanjesuslosada/miscellaneous/nonogram.ipynb).

Binaries choose the first square of every row and column block. The earliest and
latest start of each block are computed from the clues, as upstream.
"""

import gamspy as gp

ROWS = """12|14|4 4|3 2 2 3|4 1 1 4|2 2 2 2 2 2|1 1 1 2 2 1 1 1|1 1 1 1 1 3 1|1 1 2 4 1|1 5 1 1 5 1
|1 2 2 1|4 1 1 4|2 4 2|3 1 1 3|2 2 2|4 5|3 4 5|3 5|3 5|3 6"""
COLUMNS = """5|2 1 2|1 4 1 3|5 3 4|14 3|4 2 6|3 1 1 3|2 1 2 1 1|2 1 3 2 1|2 1 1 1 1
|2 1 1 1|2 1 2 1 2 1|2 1 3 1 1|3 1 1 3|4 2 6 1|14 5|5 5 5|1 4 1 4|2 1 4|5 3"""


def parse(text):
    return [[int(size) for size in line.split()] for line in text.replace("\n", "").split("|")]


def windows(clues, length):
    """Size, earliest and latest start of every block; keys are (line, block)."""
    size, first, last = [], [], []
    for n, blocks in enumerate(clues, 1):
        slack = length + 1 - sum(blocks) - len(blocks)
        start = 1
        for t, block in enumerate(blocks, 1):
            size.append((n, t, block))
            first.append((n, t, start))
            last.append((n, t, start + slack))
            start += block + 1
    return size, first, last


def add_lines(m, prefix, line, square, clues):
    """Variables and constraints that place the blocks of `clues` on each line of squares."""
    t = m["t"]
    k = gp.Alias(m, f"{prefix}_start", square)
    size, first, last = (
        gp.Parameter(m, f"{prefix}_{name}", domain=[line, t], records=records)
        for name, records in zip(("size", "first", "last"), windows(clues, len(square)))
    )
    may_start = gp.Set(m, f"{prefix}_may_start", domain=[line, t, square], description="possible start of a block")
    may_start[line, t, square] = size[line, t] & (gp.Ord(square) >= first[line, t]) & (gp.Ord(square) <= last[line, t])
    covers = gp.Set(m, f"{prefix}_covers", domain=[line, t, square, square], description="start k covers the square")
    covers[line, t, k, square] = (
        may_start[line, t, k] & (gp.Ord(k) <= gp.Ord(square)) & (gp.Ord(square) < gp.Ord(k) + size[line, t])
    )

    place = gp.Variable(m, f"{prefix}_place", type="binary", domain=[line, t, square])
    once = gp.Equation(m, f"{prefix}_once", domain=[line, t])
    once[line, t].where[size[line, t]] = gp.Sum(may_start[line, t, square], place[line, t, square]) == 1
    order = gp.Equation(m, f"{prefix}_order", domain=[line, t, square])
    order[line, t, square].where[may_start[line, t, square] & size[line, t.lead(1)]] = place[line, t, square] <= gp.Sum(
        may_start[line, t.lead(1), k].where[gp.Ord(k) > gp.Ord(square) + size[line, t]], place[line, t.lead(1), k]
    )
    return place, covers, k, [once, order]


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, 21), description="rows")
    j = gp.Set(m, "j", records=range(1, 21), description="columns")
    t = gp.Set(m, "t", records=range(1, 11), description="blocks of a line")
    black = gp.Variable(m, "black", type="binary", domain=[i, j])

    in_row, row_covers, k, row_equations = add_lines(m, "row", i, j, parse(ROWS))
    in_column, column_covers, h, column_equations = add_lines(m, "column", j, i, parse(COLUMNS))

    # A black square is covered by a block of its row and of its column; covered squares are black.
    row_cover = gp.Equation(m, "row_cover", domain=[i, j])
    row_cover[i, j] = black[i, j] <= gp.Sum(row_covers[i, t, k, j], in_row[i, t, k])
    column_cover = gp.Equation(m, "column_cover", domain=[i, j])
    column_cover[i, j] = black[i, j] <= gp.Sum(column_covers[j, t, h, i], in_column[j, t, h])
    row_white = gp.Equation(m, "row_white", domain=[i, t, k, j])
    row_white[row_covers[i, t, k, j]] = in_row[i, t, k] <= black[i, j]
    column_white = gp.Equation(m, "column_white", domain=[j, t, h, i])
    column_white[column_covers[j, t, h, i]] = in_column[j, t, h] <= black[i, j]

    nonogram = gp.Model(
        m,
        "nonogram",
        equations=[*row_equations, *column_equations, row_cover, column_cover, row_white, column_white],
        problem="MIP",
        sense=gp.Sense.FEASIBILITY,
    )
    nonogram.solve()
    assert nonogram.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    level = black.toDict()
    return {"grid": ["".join("X" if level[r, c] > 0.5 else "." for c in j.toList()) for r in i.toList()]}


if __name__ == "__main__":
    print("\n".join(solve()["grid"]))
