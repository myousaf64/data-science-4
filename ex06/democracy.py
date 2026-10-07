"""Exercise 06: let three models vote.

Three models that make different mistakes are better together than
any of them alone, because a mistake only survives when two of the
three agree on it.

* a random forest, which cuts the space into boxes and sees
  interactions between skills
* k nearest neighbours, which looks at who a knight resembles
* a logistic regression, which draws one straight boundary

The vote is soft: each model gives a probability, the probabilities
are averaged, and the higher one wins. That beats counting raw votes,
because a model that is barely unsure no longer carries the same
weight as a model that is certain.

The two models that need a comparable scale carry their own scaler, so
the scaling is always fitted on the training part alone.

    uv run python ex06/democracy.py Train_knight.csv Test_knight.csv
"""

import os
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "knight"
OUTPUT = "Voting.txt"
SEED = 42
REQUIRED_F1 = 0.94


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


def assembly() -> VotingClassifier:
    """Return the three models, wired to vote on their probabilities."""
    return VotingClassifier(
        estimators=[
            ("forest", RandomForestClassifier(n_estimators=300,
                                              random_state=SEED)),
            ("neighbours", make_pipeline(
                StandardScaler(), KNeighborsClassifier(n_neighbors=5))),
            ("regression", make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=5000, random_state=SEED))),
        ],
        voting="soft",
    )


def main() -> None:
    """Score each model and the vote, then write the predictions."""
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

    committee = assembly()
    for name, member in committee.estimators:
        member.fit(features(learn), learn[TARGET])
        guessed = member.predict(features(score_on))
        alone = f1_score(score_on[TARGET], guessed, average="weighted")
        print(f"{name:<12}f1-score {alone:.4f}")

    committee.fit(features(learn), learn[TARGET])
    guessed = committee.predict(features(score_on))
    score = f1_score(score_on[TARGET], guessed, average="weighted")
    print(f"{'the vote':<12}f1-score {score:.4f}")
    if score < REQUIRED_F1:
        print(f"warning: below the {REQUIRED_F1:.0%} the subject asks for",
              file=sys.stderr)

    final = assembly().fit(features(train), train[TARGET])
    predictions = final.predict(features(test))
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(predictions) + "\n")
    counts = pd.Series(predictions).value_counts().to_dict()
    print(f"{OUTPUT}: {len(predictions)} predictions {counts}")


if __name__ == "__main__":
    main()
