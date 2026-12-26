"""DC optimal power flow, the linear approximation of the AC model (authors/nfbvs/opf/opf3.ipynb).

Without resistances the matrix G is zero, except for the bus shunts, and the
phase angle of a transformer only enters through its cosine.
"""

import gamspy as gp
from _network import Network, degrees


def solve():
    network = Network(resistance=False)
    m, i, k = network.m, network.i, network.k
    _, B = network.admittance()
    _, delta = network.voltages()
    g, p, _, cost = network.generation()

    p_flow = gp.Equation(m, "p_flow", domain=i)
    p_flow[i] = (
        gp.Sum(k.where[network.linked[i, k]], B[i, k] * (delta[i] - delta[k])) == p[i].where[g[i]] - network.p_load[i]
    )
    dc_opf = gp.Model(m, "dc_opf", equations=[p_flow], problem="QCP", sense="min", objective=cost)
    dc_opf.solve(solver="IPOPT")
    assert dc_opf.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)
    return {"objective": dc_opf.objective_value, "angle": degrees(delta), "PG": p.toDict()}


if __name__ == "__main__":
    print(solve())
