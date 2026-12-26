"""Lemonade and mulled wine stands (authors/gomfy/ampl-lecture/intro_to_linear_programming.ipynb).

The nonlinear example of the notebook, (x-1)^2 - log(x+1), is in intro_to_optimization.py.
"""

import gamspy as gp

FEE = 2


def maximize(m, profit):
    model = gp.Model(m, "stand", equations=m.getEquations(), problem="MIP", sense="max", objective=profit)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def lemonade_stand():
    m = gp.Container()
    lemonade = gp.Variable(m, "lemonade", type="integer")
    iced_tea = gp.Variable(m, "iced_tea", type="integer")
    gp.Equation(m, "lemons", definition=lemonade <= 10)
    gp.Equation(m, "tea_bags", definition=iced_tea <= 8)
    gp.Equation(m, "sugar", definition=2 * lemonade + iced_tea <= 20)
    profit = maximize(m, 1.5 * lemonade + iced_tea - FEE)
    return {"objective": profit, "lemonade": float(lemonade.toValue()), "iced_tea": float(iced_tea.toValue())}


def mulled_wine_stand():
    m = gp.Container()
    mulled_wine = gp.Variable(m, "mulled_wine", type="integer")
    hot_tea = gp.Variable(m, "hot_tea", type="integer")
    gp.Equation(m, "spice", definition=2 * mulled_wine <= 12)
    gp.Equation(m, "tea_bags", definition=hot_tea <= 8)
    gp.Equation(m, "sugar", definition=4 * mulled_wine + 2 * hot_tea <= 30)
    gp.Equation(m, "wine", definition=2 * mulled_wine <= 15)
    profit = maximize(m, 2 * mulled_wine + 1.5 * hot_tea - FEE)
    return {"objective": profit, "mulled_wine": float(mulled_wine.toValue()), "hot_tea": float(hot_tea.toValue())}


def solve():
    return {"lemonade_stand": lemonade_stand(), "mulled_wine_stand": mulled_wine_stand()}


if __name__ == "__main__":
    print(solve())
