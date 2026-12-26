"""Largest stable matching with ties (authors/marcos-dv/miscellaneous/hospitals_residents.ipynb)."""

import gamspy as gp

CAPACITY = {"Porto Hosp": 2, "Madrid 12 Oct": 2, "Hosp. East Boston": 2, "Melbourne Medical Center": 1}
RESIDENTS = ["Christian", "Meg", "Nicolau", "Gleb", "Bob", "Martin", "Melinh"]
HOSPITAL_RANKS = {  # rank of the residents, in the order above; 0 is not acceptable
    "Porto Hosp": (1, 1, 2, 3, 2, 4, 0),
    "Madrid 12 Oct": (1, 1, 3, 4, 0, 0, 2),
    "Hosp. East Boston": (1, 2, 4, 4, 1, 4, 3),
    "Melbourne Medical Center": (2, 3, 1, 1, 3, 0, 4),
}
RESIDENT_RANKS = {  # rank of the hospitals
    "Porto Hosp": (1, 1, 1, 2, 1, 2, 0),
    "Madrid 12 Oct": (2, 2, 1, 1, 0, 0, 0),
    "Hosp. East Boston": (3, 2, 2, 2, 2, 1, 0),
    "Melbourne Medical Center": (3, 2, 2, 3, 3, 0, 1),
}


def solve():
    m = gp.Container()
    r = gp.Set(m, "r", records=RESIDENTS)
    h = gp.Set(m, "h", records=list(CAPACITY), description="hospitals")
    rr, hh = gp.Alias(m, "rr", r), gp.Alias(m, "hh", h)
    capacity = gp.Parameter(m, "capacity", domain=h, records=list(CAPACITY.items()))
    rank_h, rank_r = (
        gp.Parameter(
            m, name, domain=[r, h], records=[(s, k, v) for k, row in table.items() for s, v in zip(RESIDENTS, row)]
        )
        for name, table in (("rank_by_hospital", HOSPITAL_RANKS), ("rank_by_resident", RESIDENT_RANKS))
    )
    pair = gp.Set(m, "pair", domain=[r, h], description="acceptable pairs")
    pair[r, h] = rank_h[r, h] & rank_r[r, h]

    x = gp.Variable(m, "x", type="binary", domain=[r, h], description="resident is assigned to hospital")
    one_hospital = gp.Equation(m, "one_hospital", domain=r)
    one_hospital[r] = gp.Sum(pair[r, h], x[r, h]) <= 1
    places = gp.Equation(m, "places", domain=h)
    places[h] = gp.Sum(pair[r, h], x[r, h]) <= capacity[h]
    stable = gp.Equation(m, "stable", domain=[r, h], description="no blocking pair")
    stable[r, h].where[pair[r, h]] = (
        capacity[h] * gp.Sum(pair[r, hh].where[rank_r[r, hh] <= rank_r[r, h]], x[r, hh])
        + gp.Sum(pair[rr, h].where[rank_h[rr, h] <= rank_h[r, h]], x[rr, h])
        >= capacity[h]
    )

    matching = gp.Model(
        m,
        "matching",
        equations=[one_hospital, places, stable],
        problem="MIP",
        sense="max",
        objective=gp.Sum(pair, x[pair]),
    )
    matching.solve(options=gp.Options(relative_optimality_gap=0))
    assert matching.status == gp.ModelStatus.OptimalGlobal
    return {"objective": matching.objective_value, "matching": {a: b for (a, b), v in x.toDict().items() if v > 0.5}}


if __name__ == "__main__":
    print(solve())
