"""Production plan of an oil refinery, other data (authors/mikhail/Petroleum_refining/oil_refining_ampl_only.ipynb).

Besides other data, this version requires a minimum demand for lube oil as
well, and its constraint FuelOilRatio multiplies by the ratio where the other
notebooks divide. Fuel oil therefore contains 1/10 barrel of light oil per
barrel of residuum, not 10 as in the text; the port keeps this.
"""

from _refinery import refinery


def solve():
    return refinery("oil_refining_ampl_only", minimum_for_lube=True)


if __name__ == "__main__":
    print(solve())
