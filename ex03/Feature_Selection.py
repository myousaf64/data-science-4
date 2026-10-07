"""Exercise 03: drop the skills that repeat each other.

The heatmap of exercise 01 shows skills that move together. When one
skill can be rebuilt from the others, a model cannot tell which of
them did the work, and its coefficients stop meaning anything. That is
multicollinearity.

The Variance Inflation Factor measures it. For each skill, the other
skills try to predict it with a linear regression:

    VIF = 1 / (1 - R squared)
    Tolerance = 1 / VIF = 1 - R squared

An R squared of 0 gives a VIF of 1, meaning the skill stands alone. An
R squared of 0.8 gives a VIF of 5, the usual line in the sand.

The program prints the VIF of every skill, then removes the worst one
and measures again, until every skill left sits under 5. Removing one
at a time matters: dropping one skill often brings several others back
under the line on its own.

    uv run python ex03/Feature_Selection.py [train_csv] [threshold]
"""

import os
import sys

import pandas as pd
from sklearn.linear_model import LinearRegression

TARGET = "knight"
DEFAULT_THRESHOLD = 5.0


def find_csv(name: str) -> str:
    """Return the path of a data file, searched in the usual places."""
    folders = (".", "resources", "..", "../resources", "../..")
    for folder in folders:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"cannot find {name}")


def vif_table(skills: pd.DataFrame) -> pd.DataFrame:
    """Return the VIF and the tolerance of every column."""
    rows = {}
    for name in skills.columns:
        others = skills.drop(columns=[name])
        model = LinearRegression().fit(others, skills[name])
        explained = model.score(others, skills[name])
        if explained >= 1.0:
            rows[name] = (float("inf"), 0.0)
        else:
            factor = 1.0 / (1.0 - explained)
            rows[name] = (factor, 1.0 / factor)
    return pd.DataFrame.from_dict(rows, orient="index",
                                  columns=["VIF", "Tolerance"])


def prune(skills: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Drop the worst skill until every VIF sits under the threshold."""
    kept = skills
    while kept.shape[1] > 1:
        table = vif_table(kept)
        worst = table["VIF"].idxmax()
        if table.loc[worst, "VIF"] < threshold:
            return table
        print(f"dropping {worst} (VIF {table.loc[worst, 'VIF']:.2f})")
        kept = kept.drop(columns=[worst])
    return vif_table(kept)


def main() -> None:
    """Print the VIF of the data, then of the skills that survive."""
    try:
        name = sys.argv[1] if len(sys.argv) > 1 else "Train_knight.csv"
        threshold = float(sys.argv[2]) if len(sys.argv) > 2 \
            else DEFAULT_THRESHOLD
        if threshold <= 1.0:
            raise ValueError("the threshold must be larger than 1")
        path = name if os.path.isfile(name) else find_csv(name)
        skills = pd.read_csv(path).drop(columns=[TARGET], errors="ignore")
        if skills.empty:
            raise ValueError(f"{path} holds no skill")
    except (OSError, ValueError, pd.errors.ParserError) as error:
        print(f"error: {error}", file=sys.stderr)
        return

    print("VIF of every skill:")
    print(vif_table(skills))
    print(f"\nremoving skills until every VIF sits under {threshold}:")
    survivors = prune(skills, threshold)
    print("\nskills kept:")
    print(survivors)


if __name__ == "__main__":
    main()
