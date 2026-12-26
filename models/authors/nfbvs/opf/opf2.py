"""AC optimal power flow, bus injection model (authors/nfbvs/opf/opf2.ipynb)."""

import gamspy as gp
from _network import Network, degrees


def solve():
    network = Network()
    m, i = network.m, network.i
    v, delta = network.voltages()
    g, p, q, cost = network.generation()
    real, reactive = network.injections(*network.admittance(), v, delta)

    p_flow = gp.Equation(m, "p_flow", domain=i)
    p_flow[i] = real == p[i].where[g[i]] - network.p_load[i]
    q_flow = gp.Equation(m, "q_flow", domain=i)
    q_flow[i] = reactive == q[i].where[g[i]] - network.q_load[i]

    opf = gp.Model(m, "opf", equations=[p_flow, q_flow], problem="NLP", sense="min", objective=cost)
    opf.solve(solver="IPOPT")
    assert opf.status == gp.ModelStatus.OptimalLocal
    return {
        "objective": opf.objective_value,
        "voltage": v.toDict(),
        "angle": degrees(delta),
        "PG": p.toDict(),
        "QG": q.toDict(),
    }


if __name__ == "__main__":
    print(solve())
