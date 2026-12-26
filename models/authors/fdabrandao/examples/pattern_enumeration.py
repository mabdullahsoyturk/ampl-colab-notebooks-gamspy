"""Roll cutting with all maximal patterns enumerated (authors/fdabrandao/examples/pattern_enumeration.ipynb)."""

from math import floor

from _rolls import ORDERS, ROLL_WIDTH, solve_cutting


def enumerate_patterns(roll_width, widths, prefix=()):
    most = floor(roll_width / widths[0])
    if len(widths) == 1:
        return [(*prefix, most)]
    return [
        pattern
        for n in range(most, -1, -1)
        for pattern in enumerate_patterns(roll_width - n * widths[0], widths[1:], (*prefix, n))
    ]


def solve():
    patterns = enumerate_patterns(ROLL_WIDTH, list(ORDERS))
    objective, cut, _ = solve_cutting(patterns, overrun=6)
    used = {patterns[int(n) - 1]: round(v) for n, v in cut.items() if v > 0.5}
    return {"objective": objective, "n_patterns": len(patterns), "patterns": used}


if __name__ == "__main__":
    print(solve())
