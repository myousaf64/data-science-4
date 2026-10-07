"""Exercise 00: the confusion matrix, counted by hand.

The subject allows a library for the picture only, so every number
below is counted from the two files.

A confusion matrix puts the truth on the rows and the prediction on
the columns. For the class Jedi:

    true positive  = truth Jedi, predicted Jedi
    false positive = truth Sith, predicted Jedi
    false negative = truth Jedi, predicted Sith

    precision = true positive / (true positive + false positive)
    recall    = true positive / (true positive + false negative)
    f1-score  = 2 * precision * recall / (precision + recall)
    accuracy  = correct predictions / all predictions

Precision answers "when the model said Jedi, how often was it right".
Recall answers "of all the real Jedi, how many did it find". The
f1-score is their harmonic mean, so a model cannot buy a good score by
being timid on one side.

    uv run python ex00/Confusion_Matrix.py predictions.txt truth.txt
"""

import os
import sys

import matplotlib.pyplot as plt

CLASSES = ("Jedi", "Sith")


def find_file(name: str) -> str:
    """Return the path of a data file, searched in the usual places."""
    folders = (".", "resources", "..", "../resources", "../..")
    for folder in folders:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"cannot find {name}")


def read_labels(path: str) -> list[str]:
    """Return the labels of a file, one per line."""
    with open(path, encoding="utf-8") as handle:
        labels = [line.strip() for line in handle if line.strip()]
    unknown = sorted(set(labels) - set(CLASSES))
    if unknown:
        raise ValueError(f"{path} holds unknown labels: {unknown}")
    if not labels:
        raise ValueError(f"{path} is empty")
    return labels


def confusion_matrix(truth: list[str],
                     predicted: list[str]) -> list[list[int]]:
    """Return the counts, with the truth on rows and the guess on columns."""
    index = {name: position for position, name in enumerate(CLASSES)}
    counts = [[0 for _ in CLASSES] for _ in CLASSES]
    for actual, guess in zip(truth, predicted):
        counts[index[actual]][index[guess]] += 1
    return counts


def scores(counts: list[list[int]], position: int) -> tuple[float, ...]:
    """Return precision, recall, f1-score and support for one class."""
    true_positive = counts[position][position]
    predicted_as = sum(row[position] for row in counts)
    actually = sum(counts[position])
    precision = true_positive / predicted_as if predicted_as else 0.0
    recall = true_positive / actually if actually else 0.0
    total = precision + recall
    f1 = 2 * precision * recall / total if total else 0.0
    return precision, recall, f1, actually


def report(counts: list[list[int]]) -> None:
    """Print the table of scores, then the matrix itself."""
    everything = sum(sum(row) for row in counts)
    correct = sum(counts[i][i] for i in range(len(CLASSES)))
    print(f"{'':<10}{'precision':>10}{'recall':>8}{'f1-score':>10}"
          f"{'total':>9}")
    for position, name in enumerate(CLASSES):
        precision, recall, f1, total = scores(counts, position)
        print(f"{name:<10}{precision:>10.2f}{recall:>8.2f}{f1:>10.2f}"
              f"{total:>9d}")
    accuracy = correct / everything if everything else 0.0
    print(f"{'accuracy':<10}{'':>10}{'':>8}{accuracy:>10.2f}"
          f"{everything:>9d}")
    print(as_block(counts))


def as_block(counts: list[list[int]]) -> str:
    """Return the matrix laid out in columns, inside square brackets."""
    width = max(len(str(value)) for row in counts for value in row)
    lines = [" ".join(f"{value:>{width}}" for value in row)
             for row in counts]
    if len(lines) == 1:
        return f"[[{lines[0]}]]"
    body = "\n".join(f" [{line}]" for line in lines[1:-1])
    middle = f"{body}\n" if body else ""
    return f"[[{lines[0]}]\n{middle} [{lines[-1]}]]"


def draw(counts: list[list[int]]) -> None:
    """Draw the confusion matrix as a coloured grid."""
    figure, axis = plt.subplots(figsize=(5, 4.5))
    image = axis.imshow(counts, cmap="viridis")
    axis.set_xticks(range(len(CLASSES)), CLASSES)
    axis.set_yticks(range(len(CLASSES)), CLASSES)
    axis.set_xlabel("predicted")
    axis.set_ylabel("truth")
    axis.set_title("Confusion matrix")
    middle = (max(max(row) for row in counts) + min(min(row)
              for row in counts)) / 2
    for i, row in enumerate(counts):
        for j, value in enumerate(row):
            colour = "black" if value > middle else "white"
            axis.text(j, i, str(value), ha="center", va="center",
                      color=colour)
    figure.colorbar(image, ax=axis)
    figure.tight_layout()


def main() -> None:
    """Read the two files, print the report and draw the matrix."""
    try:
        names = sys.argv[1:3] or ["predictions.txt", "truth.txt"]
        if len(names) != 2:
            raise ValueError("give a predictions file and a truth file")
        predicted = read_labels(find_file(names[0]))
        truth = read_labels(find_file(names[1]))
        if len(predicted) != len(truth):
            raise ValueError("the two files hold a different number of rows")
        counts = confusion_matrix(truth, predicted)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return
    report(counts)
    draw(counts)
    plt.show()


if __name__ == "__main__":
    main()
