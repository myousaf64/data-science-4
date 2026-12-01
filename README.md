# Business intelligence platform (module 4)

Classification models with an evaluation step: from feature selection to an ensemble vote.

## Technical details

42 Abu Dhabi, Data Science Piscine, module 4: machine learning on the knight dataset (Jedi or Sith).

| Exercise | File | What it does |
|---|---|---|
| ex00 | `Confusion_Matrix.py` | Confusion matrix, counted by hand |
| ex01 | `Heatmap.py` | Heatmap of the correlation coefficients |
| ex02 | `variances.py` | Variance carried by each principal component |
| ex03 | `Feature_Selection.py` | Drop the skills that repeat each other |
| ex04 | `Tree.py` | Decision tree classifier |
| ex05 | `KNN.py` | k-nearest-neighbours classifier |
| ex06 | `democracy.py` | Three models vote |

Stack: Python, pandas, matplotlib, seaborn, scikit-learn.

The predictions are in `Tree.txt`, `KNN.txt` and `Voting.txt`.

```sh
uv sync
uv run python ex04/Tree.py
```

TODO: add the F1 scores from the evaluation.
