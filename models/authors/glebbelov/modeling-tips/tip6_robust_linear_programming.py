"""Diet problem with ellipsoidal cost uncertainty
(authors/glebbelov/modeling-tips/tip6_robust_linear_programming.ipynb)."""

import gamspy as gp

COST = {"BEEF": 1, "CHK": 1}
CALORIES = {"BEEF": 250, "CHK": 239}
MIN_CALORIES, MAX_CALORIES = 2000, 2500
RADIUS = 0.4  # half axis of the ellipsoid relative to the cost


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=list(COST), description="food")
    cost = gp.Parameter(m, "cost", domain=j, records=list(COST.items()))
    calories = gp.Parameter(m, "calories", domain=j, records=list(CALORIES.items()))
    buy = gp.Variable(m, "buy", type="positive", domain=j)
    t = gp.Variable(m, "t", type="positive", description="worst case extra cost")

    calories_min = gp.Equation(m, "calories_min")
    calories_min[...] = gp.Sum(j, calories[j] * buy[j]) >= MIN_CALORIES
    calories_max = gp.Equation(m, "calories_max")
    calories_max[...] = gp.Sum(j, calories[j] * buy[j]) <= MAX_CALORIES
    ellipsoid = gp.Equation(m, "ellipsoid", description="second-order cone")
    ellipsoid[...] = gp.math.sqr(t) >= gp.Sum(j, gp.math.sqr(RADIUS * cost[j] * buy[j]))

    total_cost = gp.Sum(j, cost[j] * buy[j]) + t
    nominal = gp.Model(
        m, "nominal", equations=[calories_min, calories_max], problem="LP", sense="min", objective=total_cost
    )
    nominal.solve()
    assert nominal.status == gp.ModelStatus.OptimalGlobal
    result = {"nominal": nominal.objective_value}

    robust = gp.Model(m, "robust", equations=m.getEquations(), problem="QCP", sense="min", objective=total_cost)
    t.l[...] = 1
    robust.solve(solver="CONOPT")  # convex
    assert robust.status == gp.ModelStatus.OptimalLocal
    return {**result, "objective": robust.objective_value, "buy": buy.toDict(), "cost": sum(buy.toDict().values())}


if __name__ == "__main__":
    print(solve())
