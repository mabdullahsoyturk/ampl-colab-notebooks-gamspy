"""Conventional power flow on a 5-bus network (authors/nfbvs/opf/opf1.ipynb).

A square system of nonlinear equations without objective, solved as CNS.
"""

import gamspy as gp
from _network import Network, degrees

SETPOINT = {3: (0.195, 0.964), 4: (0.058, 0.970)}  # generation and voltage at the voltage-controlled buses


def solve():
    network = Network()
    m, i = network.m, network.i
    v, delta = gp.Variable(m, "v", domain=i), gp.Variable(m, "delta", domain=i)
    v.l[i] = 1
    v.fx["1"], delta.fx["1"] = 1, 0  # slack bus
    generation = gp.Parameter(m, "generation", domain=i, records=[(bus, p) for bus, (p, _) in SETPOINT.items()])
    for bus, (_, voltage) in SETPOINT.items():
        v.fx[str(bus)] = voltage
    p_given = gp.Set(m, "p_given", domain=i, records=[2, 3, 4, 5])
    q_given = gp.Set(m, "q_given", domain=i, records=[2, 5])

    real, reactive = network.injections(*network.admittance(), v, delta)
    p_flow = gp.Equation(m, "p_flow", domain=i)
    p_flow[i].where[p_given[i]] = real == generation[i] - network.p_load[i]
    q_flow = gp.Equation(m, "q_flow", domain=i)
    q_flow[i].where[q_given[i]] = reactive == -network.q_load[i]

    power_flow = gp.Model(m, "power_flow", equations=[p_flow, q_flow], problem="CNS")
    power_flow.solve(solver="CONOPT")
    assert power_flow.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique)
    p, q = gp.Parameter(m, "p", domain=i), gp.Parameter(m, "q", domain=i)
    levels = network.injections(network.m["G"], network.m["B"], v.l, delta.l)
    p[i], q[i] = levels
    return {"voltage": v.toDict(), "angle": degrees(delta), "P": p.toDict(), "Q": q.toDict()}


if __name__ == "__main__":
    print(solve())
