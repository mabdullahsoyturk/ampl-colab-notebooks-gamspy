"""Bus admittance matrix of a 5-bus network (authors/nfbvs/opf/opf0.ipynb).

The notebook has no optimization problem, it computes the matrix used by the
other notebooks of the series. The common parts are in _network.py.
"""

from _network import Network


def solve():
    network = Network()
    G, B = network.admittance()
    series = {b: [network.g_series.toDict().get(b, 0), v] for b, v in network.b_series.toDict().items()}
    return {
        "series": series,
        **{name: {f"{i},{k}": v for (i, k), v in part.toDict().items()} for name, part in (("G", G), ("B", B))},
    }


if __name__ == "__main__":
    print(solve())
