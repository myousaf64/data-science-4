"""Exercise 02: how much of the information each component carries.

The skills arrive on very different scales, so they are standardized
first. Without that step one single component swallows 98 percent of
the variance, and that number says nothing about the knights: it only
says that Sprint counts in the thousands while Midi-chlorien counts in
hundredths.

On standardized data, a principal component analysis reports how much
variance each new axis carries. Adding them up shows how many axes are
needed before 90 percent of the information is covered.

    uv run python ex02/variances.py [train_csv]
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

TARGET = "knight"
THRESHOLD = 90.0


def find_csv(name: str) -> str:
    """Return the path of a data file, searched in the usual places."""
    folders = (".", "resources", "..", "../resources", "../..")
    for folder in folders:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"cannot find {name}")


def variance_shares(data: pd.DataFrame):
    """Return the variance of each component, as a percentage."""
    skills = data.drop(columns=[TARGET], errors="ignore")
    scaled = StandardScaler().fit_transform(skills)
    analysis = PCA().fit(scaled)
    return analysis.explained_variance_ratio_ * 100


def main() -> None:
    """Print the variances and draw the cumulative curve."""
    try:
        name = sys.argv[1] if len(sys.argv) > 1 else "Train_knight.csv"
        path = name if os.path.isfile(name) else find_csv(name)
        shares = variance_shares(pd.read_csv(path))
    except (OSError, ValueError, pd.errors.ParserError) as error:
        print(f"error: {error}", file=sys.stderr)
        return

    cumulative = shares.cumsum()
    needed = int((cumulative < THRESHOLD).sum()) + 1
    print("Variances (Percentage):")
    print(shares)
    print("Cumulative Variances (Percentage):")
    print(cumulative)
    print(f"\n{needed} components reach {THRESHOLD:.0f} percent "
          f"({cumulative[needed - 1]:.2f} percent), out of {len(shares)}.")

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(range(1, len(cumulative) + 1), cumulative, marker="o")
    axis.axhline(THRESHOLD, color="tab:red", linestyle="--",
                 label=f"{THRESHOLD:.0f} percent")
    axis.axvline(needed, color="tab:green", linestyle="--",
                 label=f"{needed} components")
    axis.set_xlabel("number of components")
    axis.set_ylabel("cumulative variance (percentage)")
    axis.set_title("How many components carry the information")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
