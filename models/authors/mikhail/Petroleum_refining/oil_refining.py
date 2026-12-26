"""Production plan of an oil refinery over a year (authors/mikhail/Petroleum_refining/oil_refining.ipynb).

The notebook oil_refining_powerbi.ipynb has the same model and data (read from a
Power BI report). The model is in _refinery.py.
"""

from _refinery import refinery


def solve():
    return refinery("oil_refining", minimum_for_lube=False)


if __name__ == "__main__":
    print(solve())
