"""Organ exchange with two donors per transplant (authors/mikhail/Medicine/Dual-Donor_Organ_Exchange.ipynb).

Operations happen in clusters, one per patient. Donor j of patient h can give an
organ to patient i if the type of transplant and the blood types agree.
"""

import gamspy as gp

PATIENTS = {"p1": "O", "p2": "A", "p3": "AB", "p4": "A", "p5": "O"}
DONORS = {  # donor: patient, blood type
    "d01": ("p2", "O"), "d02": ("p2", "A"), "d03": ("p1", "B"), "d04": ("p1", "A"), "d05": ("p3", "AB"),
    "d06": ("p5", "AB"), "d07": ("p4", "A"), "d08": ("p5", "O"), "d09": ("p3", "O"), "d10": ("p1", "AB"),
}  # fmt: skip
TRANSPLANTS = {
    "liver": ("d01", "d03", "d04", "d06", "d07", "d09", "d10", "p2", "p3", "p4", "p5"),
    "kidney": ("d05", "d07", "d08", "p2", "p4"),
    "lung": ("d01", "d02", "d04", "d07", "d10", "p1", "p2"),
}
RECEIVES = {"O": ("O",), "A": ("O", "A"), "B": ("O", "B"), "AB": ("O", "A", "B", "AB")}


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(PATIENTS), description="patients")
    c = gp.Set(m, "c", records=[f"c{n}" for n in range(1, len(PATIENTS) + 1)], description="clusters")
    j = gp.Set(m, "j", records=list(DONORS), description="donors")
    k = gp.Set(m, "k", records=list(TRANSPLANTS), description="types of transplant")
    b = gp.Set(m, "b", records=list(RECEIVES), description="blood types of the patients")
    d = gp.Alias(m, "d", b)
    accepts = gp.Set(m, "accepts", domain=[b, d], records=[(x, y) for x, row in RECEIVES.items() for y in row])
    needs = gp.Set(
        m,
        "needs",
        domain=[i, k, b],
        records=[(p, x, PATIENTS[p]) for x, row in TRANSPLANTS.items() for p in row if p in PATIENTS],
    )
    gives = gp.Set(
        m,
        "gives",
        domain=[j, k, d],
        records=[(p, x, DONORS[p][1]) for x, row in TRANSPLANTS.items() for p in row if p in DONORS],
    )
    # the patient of a donor does not restrict the assignment, as in the notebook
    link = gp.Set(m, "link", domain=[j, i, k, b], description="possible donations")
    link[j, i, k, b] = needs[i, k, b] & gp.Sum(gives[j, k, d], accepts[b, d])

    treated = gp.Variable(m, "treated", type="binary", domain=[i, c])
    given = gp.Variable(m, "given", type="binary", domain=[j, i, k, b, c])
    supply = gp.Equation(m, "supply", domain=[c, k, b])
    supply[c, k, b] = gp.Sum(link[j, i, k, b], given[j, i, k, b, c]) >= gp.Sum(needs[i, k, b], treated[i, c])
    once = gp.Equation(m, "once", domain=i)
    once[i] = gp.Sum(c, treated[i, c]) <= 1
    one_donor = gp.Equation(m, "one_donor", domain=[i, k])
    one_donor[i, k] = gp.Sum([link[j, i, k, b], c], given[j, i, k, b, c]) <= 1
    three_patients = gp.Equation(m, "three_patients", domain=c)
    three_patients[c] = gp.Sum(i, treated[i, c]) <= 3
    one_donation = gp.Equation(m, "one_donation", domain=[j, k])
    one_donation[j, k] = gp.Sum([link[j, i, k, b], c], given[j, i, k, b, c]) <= 1
    operations = gp.Equation(m, "operations", domain=c, description="six operations, two per donation")
    operations[c] = gp.Sum(link[j, i, k, b], 2 * given[j, i, k, b, c]) <= 6

    exchange = gp.Model(
        m, "exchange", equations=m.getEquations(), problem="MIP", sense="max", objective=gp.Sum([i, c], treated[i, c])
    )
    exchange.solve(options=gp.Options(relative_optimality_gap=0))
    assert exchange.status == gp.ModelStatus.OptimalGlobal
    return {"objective": exchange.objective_value}


if __name__ == "__main__":
    print(solve())
