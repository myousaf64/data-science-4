"""Exercise 04: a decision tree that tells a Jedi from a Sith.

The model is a single decision tree, not a forest, so the picture the
program draws is the model itself and not one sample of it. Every node
in that picture is a question about one skill, and the path from the
root to a leaf is the whole reasoning.

The score is measured on data the tree never saw. If
Training_knight.csv and Validation_knight.csv from module 03 are
around, those are used. Otherwise the training file is split 80/20,
keeping the balance of the two sides.

The tree is then refitted on the whole training file, because a model
that will be judged on new knights should learn from every knight
available, and it writes one prediction per line into Tree.txt.

    uv run python ex04/Tree.py Train_knight.csv Test_knight.csv
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

TARGET = "knight"
OUTPUT = "Tree.txt"
SEED = 42
REQUIRED_F1 = 0.90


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


def main() -> None:
    """Score the tree, draw it, and write the predictions."""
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

    tree = DecisionTreeClassifier(random_state=SEED)
    tree.fit(features(learn), learn[TARGET])
    guessed = tree.predict(features(score_on))
    score = f1_score(score_on[TARGET], guessed, average="weighted")
    print(f"f1-score on the held-out knights: {score:.4f}")
    if score < REQUIRED_F1:
        print(f"warning: below the {REQUIRED_F1:.0%} the subject asks for",
              file=sys.stderr)

    final = DecisionTreeClassifier(random_state=SEED)
    final.fit(features(train), train[TARGET])
    predictions = final.predict(features(test))
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(predictions) + "\n")
    counts = pd.Series(predictions).value_counts().to_dict()
    print(f"{OUTPUT}: {len(predictions)} predictions {counts}")

    figure, axis = plt.subplots(figsize=(22, 11))
    plot_tree(final, feature_names=list(features(train).columns),
              class_names=list(final.classes_), filled=True, fontsize=7,
              ax=axis)
    axis.set_title("The decision tree")
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
