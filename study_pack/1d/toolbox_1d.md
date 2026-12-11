# Toolbox 1D — Validation design and baseline

> Toolbox only: where to study, what the words mean, which tools exist. No answers.
> Sources: Study Plan §1, §3, §4, §6 · Delivery Plan §3, §4 (1D), §5 · `topic4_validation_baseline.md` (this folder)

## 1. What to study

| Priority | Material | Focus |
|---|---|---|
| **MUST** | **W1 lecture s20, s24–25, s39** | **Match the split to future use**; baseline gives a score meaning; why 95% accuracy can catch 0 failures |
| **MUST** | **W8 lecture s21–35 ("Robust evaluation")** | Train/validation/test roles; stratified vs group vs time folds; **mean ± SD**; s26 time splits; s28–29 metrics |
| **MUST** | **W8 RF student workshop 2B, 4B** | Dummy baseline; grouped/temporal split checks |
| **MUST** | **Self-study (Study Plan §3)** | **Date-based CV with a 7-day gap**; choosing one primary metric |
| USEFUL | W2 kNN lecture s20–22 | Grouped vs chronological splits; adjacent days share a failure; precision/recall with inspection capacity |
| READ FIRST | `topic4_validation_baseline.md` | Your prepared guide (includes TimeSeriesSplit correction) |

- **Notebook asks 5 questions:** scenario, fold diagnostics, 7-day overlap, baseline behaviour, metric choice.

## 2. Glossary

- **Deployment scenario**: who/what is predicted, when, with what information, and what action follows.
- **Validation design**: the rule deciding which rows train and which rows judge the model.
- **Cross-validation (CV)**: repeating train/validate on several splits and averaging the scores.
- **Fold**: one train/validation split within CV.
- **Random split**: rows assigned to folds at random; over-optimistic with repeated machines.
- **Stratified split**: each fold keeps the same class mix.
- **Grouped split**: all rows of one group (machine) stay on one side.
- **Time-based (chronological) split**: train on earlier dates, validate on later dates.
- **Expanding window**: each fold's training period grows to include all earlier dates.
- **Gap (embargo)**: days left out between training and validation so labels cannot peek across.
- **Label overlap**: a training row's 7-day label depending on failures inside the validation period.
- **Fold diagnostics**: a table of each fold's dates, rows, positives and machines.
- **Baseline**: the simplest reasonable predictor any real model must beat.
- **Primary metric**: the single score fixed in advance to choose models.
- **Precision**: of predicted failures, the share that were real.
- **Recall**: of real failures, the share that were caught.
- **F1 score**: the harmonic mean of precision and recall.
- **Balanced accuracy**: the average of recall for each class.
- **Average precision (PR-AUC)**: summary of precision across all recall levels; suited to rare positives.
- **Accuracy paradox**: high accuracy from always predicting the majority class.
- **Mean ± SD across folds**: average score and how much it varied between folds (not a confidence interval).

## 3. Python tools

| Library | Method | Use |
|---|---|---|
| `pandas` | `.sort_values('timestamp')`, `.dt.normalize()`, `.unique()` | Ordered unique dates |
| `pandas` | `pd.Timedelta(days=7)` | Gap arithmetic on dates |
| `numpy` | `np.where(mask)[0]`, `np.flatnonzero()` | Row indices for a date range |
| — | list of `(train_idx, val_idx)` tuples | Custom date folds; accepted as `cv=` |
| `sklearn.model_selection` | `TimeSeriesSplit(n_splits, gap)` | **`gap` counts rows, not days** — read Topic 4 §0.1 |
| `sklearn.model_selection` | `GroupKFold()` | Unseen-machine comparison (optional) |
| `sklearn.model_selection` | `cross_validate(..., cv=splits, scoring=..., return_train_score=True)` | Score per fold |
| `sklearn.dummy` | `DummyClassifier(strategy='most_frequent' / 'stratified')` | Baseline |
| `sklearn.metrics` | `precision_score`, `recall_score`, `f1_score`, `balanced_accuracy_score`, `average_precision_score` | Candidate metrics |
| `sklearn.metrics` | `make_scorer()`, `get_scorer_names()` | Custom / named scorers (`'f1'`, `'average_precision'`, `'balanced_accuracy'`) |
| `sklearn.metrics` | `zero_division=0` argument | Avoid warnings when baseline predicts no positives |
| `pandas` | `pd.DataFrame(rows)` | Fold summary table |

## 4. Traps for this section

- **Never split a single day across train and validation.**
- **7-day gap before each validation block**, or explain the limitation.
- **Fix the primary metric before tuning** and say what it hides.
- **Build the split once; reuse the same list for every model.**
