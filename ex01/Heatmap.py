"""Exercise 01: a heatmap of the correlation coefficients.

Every pair of columns gets a Pearson coefficient, and the grid shows
them all at once. The target is turned into a number, Jedi 1 and Sith
0, so the last row and column read as "how strongly does this skill
track the side of the force".

The bright squares away from the diagonal are the warning of the next
exercise: those skills carry the same information twice.

    uv run python ex01/Heatmap.py [train_csv]
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

TARGET = "knight"


def find_csv(name: str) -> str:
    """Return the path of a data file, searched in the usual places."""
    folders = (".", "resources", "..", "../resources", "../..")
    for folder in folders:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"cannot find {name}")


def numeric_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Return the data with the target column turned into 0 and 1."""
    numeric = data.copy()
    if TARGET in numeric.columns:
        numeric[TARGET] = (numeric[TARGET] == "Jedi").astype(int)
    return numeric


def main() -> None:
    """Draw the heatmap of the correlation coefficients."""
    try:
        name = sys.argv[1] if len(sys.argv) > 1 else "Train_knight.csv"
        path = name if os.path.isfile(name) else find_csv(name)
        data = numeric_frame(pd.read_csv(path))
        coefficients = data.corr()
    except (OSError, ValueError, pd.errors.ParserError) as error:
        print(f"error: {error}", file=sys.stderr)
        return

    figure, axis = plt.subplots(figsize=(13, 11))
    sns.heatmap(coefficients, ax=axis, cmap="rocket", square=True,
                vmin=-1, vmax=1, cbar_kws={"shrink": 0.7})
    axis.set_title(f"Correlation coefficients, {os.path.basename(path)}")
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
