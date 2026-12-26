"""AC optimal power flow with controllable transformers (authors/nfbvs/opf/opf4.ipynb).

The phase angle of branch 3-4 and the voltage ratio of branch 3-5 are
variables, therefore the elements of the admittance matrix are variables too.
"""

import math

import gamspy as gp
from _network import Network, degrees


def solve():
    network = Network()
    m, i, k, e = network.m, network.i, network.k, network.e
    v, delta = network.voltages()
    g, p, q, cost = network.generation()
    ratio, angle = gp.Variable(m, "transformer_ratio", domain=e), gp.Variable(m, "transformer_angle", domain=e)
    ratio.fx[e], angle.fx[e] = network.ratio[e], network.angle[e]
    ratio.lo["b5"], ratio.up["b5"] = 0.95, 1.05
    angle.lo["b4"], angle.up["b4"] = -math.pi / 6, math.pi / 6

    equations, matrix = [], []
    start = network.admittance()
    for name, level, on, off in zip(
        ("G", "B"), start, network.diagonal(i, ratio), network.off_diagonal(i, k, ratio, angle)
    ):
        part = gp.Variable(m, f"v_{name}", domain=[i, k])
        part.l[i, k] = level[i, k]
        diagonal = gp.Equation(m, f"diagonal_{name}", domain=i)
        diagonal[i] = part[i, i] == on
        off_diagonal = gp.Equation(m, f"off_diagonal_{name}", domain=[i, k])
        off_diagonal[i, k].where[network.linked[i, k]] = part[i, k] == off
        equations += [diagonal, off_diagonal]
        matrix.append(part)

    real, reactive = network.injections(*matrix, v, delta)
    p_flow = gp.Equation(m, "p_flow", domain=i)
    p_flow[i] = real == p[i].where[g[i]] - network.p_load[i]
    q_flow = gp.Equation(m, "q_flow", domain=i)
    q_flow[i] = reactive == q[i].where[g[i]] - network.q_load[i]

    opf = gp.Model(m, "opf", equations=[*equations, p_flow, q_flow], problem="NLP", sense="min", objective=cost)
    opf.solve(solver="IPOPT")
    assert opf.status == gp.ModelStatus.OptimalLocal
    return {
        "objective": opf.objective_value,
        "phase_angle_3_4": degrees(angle)["b4"],
        "voltage_ratio_3_5": ratio.toDict()["b5"],
        "voltage": v.toDict(),
        "PG": p.toDict(),
        "QG": q.toDict(),
    }


if __name__ == "__main__":
    print(solve())
