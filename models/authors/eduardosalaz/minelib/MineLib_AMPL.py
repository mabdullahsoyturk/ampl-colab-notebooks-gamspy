"""Open pit mining models UPIT, CPIT and PCPSP on MineLib's newman1 (authors/eduardosalaz/minelib/MineLib_AMPL.ipynb).

In the time-indexed models the precedence constraints use the cumulative variables done[b, t], which replace the sums
over periods of the notebook and are the binary variables: x[b, t] = done[b, t] - done[b, t-1] is then integral.
CPIT and PCPSP are solved to a gap of 1e-7.
"""

import gamspy as gp
from _minelib_file import fetch


def read(kind):
    """Header and sections of a MineLib file."""
    header, sections, rows = {}, {}, None
    for line in fetch(f"newman1.{kind}").read_text().splitlines():
        if line.strip() == "EOF":
            break
        key, colon, value = line.partition(":")
        if not colon:
            rows.append(line.split())
        elif value.strip():
            header[key.strip()] = value.strip()
        else:
            rows = sections[key.strip()] = []
    return header, sections


def read_precedences():
    rows = [line.split() for line in fetch("newman1.prec").read_text().splitlines() if line.strip()]
    return [(f"b{row[0]}", f"b{other}") for row in rows for other in row[2:]]


def upit():
    """Ultimate pit limit: closure of largest weight."""
    _, sections = read("upit")
    m = gp.Container()
    b = gp.Set(m, "b", records=[f"b{row[0]}" for row in sections["OBJECTIVE_FUNCTION"]], description="blocks")
    a = gp.Alias(m, "a", b)
    before = gp.Set(m, "before", domain=[b, a], records=read_precedences(), description="a is removed before b")
    value = gp.Parameter(m, "value", domain=b, records=[(f"b{k}", float(v)) for k, v in sections["OBJECTIVE_FUNCTION"]])
    x = gp.Variable(m, "x", type="binary", domain=b)
    precedence = gp.Equation(m, "precedence", domain=[b, a])
    precedence[before[b, a]] = x[b] <= x[a]
    model = gp.Model(
        m, "upit", equations=[precedence], problem="MIP", sense="max", objective=gp.Sum(b, value[b] * x[b])
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def scheduled(kind):
    """CPIT, or PCPSP where a block may be split between processing and waste."""
    header, sections = read(kind)
    destinations = range(int(header.get("NDESTINATIONS", 1)))
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{k}" for k in range(int(header["NPERIODS"]))], description="periods")
    b = gp.Set(m, "b", records=[f"b{row[0]}" for row in sections["OBJECTIVE_FUNCTION"]], description="blocks")
    a = gp.Alias(m, "a", b)
    d = gp.Set(m, "d", records=[f"d{k}" for k in destinations], description="destinations")
    r = gp.Set(m, "r", records=[f"r{k}" for k in range(int(header["NRESOURCE_SIDE_CONSTRAINTS"]))])
    before = gp.Set(m, "before", domain=[b, a], records=read_precedences(), description="a is removed before b")
    rows = [(f"b{row[0]}", f"d{k}", float(row[1 + k])) for row in sections["OBJECTIVE_FUNCTION"] for k in destinations]
    value = gp.Parameter(m, "value", domain=[b, d], records=rows)
    limits = sections["RESOURCE_CONSTRAINT_LIMITS"]
    assert all(row[2] == "L" for row in limits)  # upper limits only
    limit = gp.Parameter(m, "limit", domain=[r, t], records=[(f"r{i}", f"t{j}", float(v)) for i, j, _, v in limits])
    rows = sections["RESOURCE_CONSTRAINT_COEFFICIENTS"]
    if kind == "cpit":
        rows = [(block, "0", resource, v) for block, resource, v in rows]
    rows = [(f"b{block}", f"d{k}", f"r{resource}", float(v)) for block, k, resource, v in rows]
    use = gp.Parameter(m, "use", domain=[b, d, r], records=rows)
    discount = gp.Parameter(m, "discount", domain=t)
    discount[t] = (1 + float(header["DISCOUNT_RATE"])) ** (1 - t.ord)

    x = gp.Variable(m, "x", type="positive", domain=[b, t], description="block is removed in the period")
    y = gp.Variable(m, "y", type="positive", domain=[b, d, t], description="part of the block sent to a destination")
    done = gp.Variable(m, "done", type="binary", domain=[b, t], description="block is removed by the period")
    resource = gp.Equation(m, "resource", domain=[r, t])
    resource[r, t] = gp.Sum([b, d], use[b, d, r] * y[b, d, t]) <= limit[r, t]
    destination = gp.Equation(m, "destination", domain=[b, t])
    destination[b, t] = gp.Sum(d, y[b, d, t]) == x[b, t]
    cumulative = gp.Equation(m, "cumulative", domain=[b, t])
    cumulative[b, t] = done[b, t] == done[b, t.lag(1)] + x[b, t]
    precedence = gp.Equation(m, "precedence", domain=[b, a, t])
    precedence[before[b, a], t] = done[b, t] <= done[a, t]
    model = gp.Model(
        m,
        kind,
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum([b, d, t], discount[t] * value[b, d] * y[b, d, t]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=1e-7, threads=4, time_limit=900))
    assert model.solve_status == gp.SolveStatus.NormalCompletion  # stopped by the gap, not by the time limit
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return model.objective_value


def solve():
    return {"upit": upit(), "cpit": scheduled("cpit"), "pcpsp": scheduled("pcpsp")}


if __name__ == "__main__":
    print(solve())
