"""Pizza ingredients of the Google Hash Code 2022 practice problem (authors/marcos-dv/hashcode/practice_problem.ipynb).

Two formulations: choose the ingredients, or find the largest clique of
compatible customers. Upstream solves input c; the inputs a and b are added.
The inputs d and e are not included, upstream reports hours for them.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "marcos-dv" / "pizza.json"


def build(preferences):
    m = gp.Container()
    ingredients = sorted({name for lists in preferences.values() for names in lists for name in names})
    j = gp.Set(m, "j", records=range(1, len(preferences["likes"]) + 1), description="customers")
    i = gp.Set(m, "i", records=ingredients, description="ingredients")
    likes, dislikes = (
        gp.Set(m, k, domain=[j, i], records=[(c, name) for c, names in enumerate(preferences[k], 1) for name in names])
        for k in ("likes", "dislikes")
    )
    return m, j, i, likes, dislikes


def by_ingredients(preferences):
    m, j, i, likes, dislikes = build(preferences)
    x = gp.Variable(m, "x", type="binary", domain=i, description="ingredient is on the pizza")
    y = gp.Variable(m, "y", type="binary", domain=j, description="customer comes")
    liked = gp.Equation(m, "liked", domain=j)
    liked[j] = gp.Sum(likes[j, i], 1) * y[j] <= gp.Sum(likes[j, i], x[i])
    disliked = gp.Equation(m, "disliked", domain=j)
    disliked[j] = gp.Sum(dislikes[j, i], x[i]) <= 0.5 + (gp.Sum(dislikes[j, i], 1) + 0.5) * (1 - y[j])
    return gp.Model(m, "pizza", equations=[liked, disliked], problem="MIP", sense="max", objective=gp.Sum(j, y[j]))


def by_clique(preferences):
    m, j, i, likes, dislikes = build(preferences)
    k = gp.Alias(m, "k", j)
    x = gp.Variable(m, "x", type="binary", domain=j, description="customer comes")
    conflict = gp.Set(m, "conflict", domain=[j, k])
    conflict[j, k].where[gp.Ord(j) < gp.Ord(k)] = gp.Sum(
        i.where[(likes[j, i] & dislikes[k, i]) | (likes[k, i] & dislikes[j, i])], 1
    )
    compatible = gp.Equation(m, "compatible", domain=[j, k])
    compatible[conflict[j, k]] = x[j] + x[k] <= 1
    return gp.Model(m, "clique", equations=[compatible], problem="MIP", sense="max", objective=gp.Sum(j, x[j]))


def solve():
    result = {}
    for name, preferences in json.loads(DATA.read_text()).items():
        result[name] = {}
        for build_model in (by_ingredients, by_clique):
            if build_model is by_clique and not any(preferences["dislikes"]):
                continue  # everybody is compatible, there is no constraint to generate
            model = build_model(preferences)
            model.solve(options=gp.Options(relative_optimality_gap=0))
            assert model.status == gp.ModelStatus.OptimalGlobal
            result[name][build_model.__name__] = model.objective_value
    return result


if __name__ == "__main__":
    print(solve())
