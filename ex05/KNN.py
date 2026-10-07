"""Exercise 05: k nearest neighbours.

A new knight is judged by the knights closest to him. "Closest" means
a distance, and a distance over raw skills would be decided almost
entirely by Sprint, which counts in the thousands, while
Midi-chlorien counts in hundredths. So the skills are standardized
first, inside a pipeline, which keeps the scaling fitted on the
training part only and never lets the held-out part leak into it.

The program sweeps k from 1 to 30, draws the score against k, and
keeps the k that scores best on the held-out knights. It then refits
on the whole training file and writes KNN.txt.

    uv run python ex05/KNN.py Train_knight.csv Test_knight.csv
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import f1_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "knight"
OUTPUT = "KNN.txt"
SEED = 42
REQUIRED_F1 = 0.92
MAX_K = 30


def find_csv(name: str) -> str:
    """Return the path of a data file, searched in the usual places."""
    folders = (".", "resources", "..", "../resources", "../..")
    for folder in folders:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"cannot find {name}")


def optional_csv(name: str) -> pd.DataFrame | None:
    """Return a table if the file exists, otherwise nothing."""
    try:
        return pd.read_csv(find_csv(name))
    except (OSError, ValueError):
        return None


def split_for_scoring(train: pd.DataFrame):
    """Return a part to learn from and a part to be scored on."""
    ready = optional_csv("Training_knight.csv")
    held_out = optional_csv("Validation_knight.csv")
    if ready is not None and held_out is not None:
        print("using Training_knight.csv and Validation_knight.csv "
              "from module 03")
        return ready, held_out
    print("splitting the training file 80/20, keeping the balance")
    return train_test_split(train, test_size=0.2, random_state=SEED,
                            stratify=train[TARGET])


def features(table: pd.DataFrame) -> pd.DataFrame:
    """Return the skills of a table, without the target column."""
    return table.drop(columns=[TARGET], errors="ignore")


def model(neighbours: int):
    """Return a scaler and a k nearest neighbours model, chained."""
    return make_pipeline(StandardScaler(),
                         KNeighborsClassifier(n_neighbors=neighbours))


def sweep(learn: pd.DataFrame, score_on: pd.DataFrame) -> pd.DataFrame:
    """Return the precision and the f1-score for every k that was tried."""
    rows = []
    for neighbours in range(1, MAX_K + 1):
        fitted = model(neighbours).fit(features(learn), learn[TARGET])
        guessed = fitted.predict(features(score_on))
        rows.append({
            "k": neighbours,
            "precision": precision_score(score_on[TARGET], guessed,
                                         average="weighted",
                                         zero_division=0),
            "f1": f1_score(score_on[TARGET], guessed, average="weighted"),
        })
    return pd.DataFrame(rows).set_index("k")


def main() -> None:
    """Pick k, draw the sweep, and write the predictions."""
    try:
        train_name = sys.argv[1] if len(sys.argv) > 1 else "Train_knight.csv"
        test_name = sys.argv[2] if len(sys.argv) > 2 else "Test_knight.csv"
        train = pd.read_csv(find_csv(train_name))
        test = pd.read_csv(find_csv(test_name))
        if TARGET not in train.columns:
            raise ValueError(f"{train_name} has no {TARGET} column")
        learn, score_on = split_for_scoring(train)
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return

    scores = sweep(learn, score_on)
    best = int(scores["f1"].idxmax())
    print(scores.round(4).to_string())
    print(f"\nbest k = {best}, f1-score {scores.loc[best, 'f1']:.4f}")
    if scores.loc[best, "f1"] < REQUIRED_F1:
        print(f"warning: below the {REQUIRED_F1:.0%} the subject asks for",
              file=sys.stderr)

    final = model(best).fit(features(train), train[TARGET])
    predictions = final.predict(features(test))
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(predictions) + "\n")
    counts = pd.Series(predictions).value_counts().to_dict()
    print(f"{OUTPUT}: {len(predictions)} predictions {counts}")

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(scores.index, 100 * scores["precision"], marker="o",
              label="precision")
    axis.plot(scores.index, 100 * scores["f1"], marker="s", label="f1-score")
    axis.axvline(best, color="tab:red", linestyle="--",
                 label=f"chosen k = {best}")
    axis.set_title("Score against the number of neighbours")
    axis.set_xlabel("k values")
    axis.set_ylabel("percentage")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
