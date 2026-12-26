"""Least squares rating of the 32 NFL teams (authors/marcos-dv/educational/NFL_Team_Rating.ipynb)."""

import json
from pathlib import Path

import gamspy as gp

DATA = Path(__file__).resolve().parents[4] / "data" / "marcos-dv" / "nfl_2015.json"


def solve():
    data = json.loads(DATA.read_text())
    names = data["teams"]
    m = gp.Container()
    i = gp.Set(m, "i", records=names, description="teams")
    j = gp.Alias(m, "j", i)
    t = gp.Set(m, "t", records=range(1, len(data["games"]) + 1), description="games")
    games = [(names[home - 1], names[away - 1], n, spread) for n, (home, away, spread) in enumerate(data["games"], 1)]
    played = gp.Set(m, "played", domain=[i, j, t], records=[g[:3] for g in games])
    p = gp.Parameter(m, "p", domain=[i, j, t], records=games, description="point spread")

    x = gp.Variable(m, "x", type="positive", domain=i, description="rating")
    y = gp.Variable(m, "y", type="positive", description="home advantage")
    average = gp.Equation(m, "average")
    average[...] = gp.Sum(i, x[i]) == 85 * gp.Card(i)

    rating = gp.Model(
        m,
        "rating",
        equations=[average],
        problem="QCP",
        sense="min",
        objective=gp.Sum(played[i, j, t], gp.math.sqr(x[i] + y - x[j] - p[i, j, t])),
    )
    rating.solve()
    assert rating.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)
    return {"objective": rating.objective_value, "home_advantage": float(y.toValue()), "rating": x.toDict()}


if __name__ == "__main__":
    print(solve())
