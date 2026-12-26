"""Price and supply of avocados with a fitted demand function (authors/marcos-dv/miscellaneous/predict_avocado.ipynb).

The demand of a region is linear in the price. The notebook fits it to a Kaggle
table; data/marcos-dv/avocado.json holds the fitted coefficients. Sales are the
smaller of demand and supply. Because the price is positive and revenue is
maximized, two inequalities replace the minimum. The products of price and
sales make the problem a nonconvex QCP, which SCIP solves to global optimality.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "marcos-dv" / "avocado.json"


def solve():
    data = json.loads(DATA.read_text())
    m = gp.Container()
    r = gp.Set(m, "r", records=data["R"], description="regions")

    def parameter(name, key):
        return gp.Parameter(m, name, domain=r, records=list(data[key].items()))

    region = parameter("region", "coefficients_region")
    transport = parameter("transport", "cost_transport")
    base = (
        data["coefficients_intercept"]
        + data["coefficients_year_index"] * (data["data_year"] - 2015)
        + data["coefficients_peak"] * data["data_peak"]
    )

    price = gp.Variable(m, "price", domain=r)
    price.lo[r] = data["price_min"]
    price.up[r] = data["price_max"]
    quantity = gp.Variable(m, "quantity", domain=r)
    quantity.lo[r] = parameter("quantity_min", "quantity_min")[r]
    quantity.up[r] = parameter("quantity_max", "quantity_max")[r]
    sales = gp.Variable(m, "sales", domain=r)
    demand = gp.Variable(m, "demand", domain=r)

    demand_curve = gp.Equation(m, "demand_curve", domain=r)
    demand_curve[r] = demand[r] == base + region[r] + data["coefficients_price"] * price[r]
    sales_demand = gp.Equation(m, "sales_demand", domain=r)
    sales_demand[r] = sales[r] <= demand[r]
    sales_supply = gp.Equation(m, "sales_supply", domain=r)
    sales_supply[r] = sales[r] <= quantity[r]
    supply = gp.Equation(m, "supply")
    supply[...] = gp.Sum(r, quantity[r]) == data["total_amount_of_supply"]

    profit = gp.Sum(
        r, sales[r] * price[r] - data["cost_waste"] * (quantity[r] - demand[r]) - transport[r] * quantity[r]
    )
    avocados = gp.Model(
        m,
        "avocados",
        equations=[demand_curve, sales_demand, sales_supply, supply],
        problem="QCP",
        sense="max",
        objective=profit,
    )
    avocados.solve(solver="SCIP", options=gp.Options(relative_optimality_gap=0))
    assert avocados.status == gp.ModelStatus.OptimalGlobal
    return {"objective": avocados.objective_value, "price": price.toDict(), "quantity": quantity.toDict()}


if __name__ == "__main__":
    print(solve())
