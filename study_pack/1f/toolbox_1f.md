# Toolbox 1F — Voting classifier

> Toolbox only: where to study, what the words mean, which tools exist. No answers.
> Sources: Study Plan §1, §3, §4, §5, §6 · Delivery Plan §4 (1F), §5 · `topic6_voting_classifier.pdf` (this folder)

## 1. What to study

| Priority | Material | Focus |
|---|---|---|
| **MUST** | **W10 lecture s3–19, s23, s56–59** | **Hard vs soft voting (s6–7, s23 worked case)**; ensembles help only with different errors (s3, s56); when they fail (s58) |
| **MUST** | **W10 workshop cells 6, 23–25, 30–33** | Shared evaluate(); confusion matrices; **error correlation between models (cell 25)**; cost; fold variability |
| **MUST** | **Self-study (Study Plan §3)** | **`VotingClassifier` is never coded in a workshop**; out-of-fold predictions with time splits |
| USEFUL | W8 lecture s10–11 | Averaging many models to reduce variance |
| USEFUL | W8 RF workshop 5A | Out-of-fold (OOF) predictions |
| USEFUL | W4 lecture s35 | Calibration: probabilities may not match reality (affects soft voting) |
| READ FIRST | `topic6_voting_classifier.pdf` | Your prepared guide for this stage |

- **Skip:** AdaBoost weight maths, gradient derivations, stacking (not required).
- **Notebook asks 5 questions.**

## 2. Glossary

- **Ensemble**: several models combined into one decision.
- **Voting classifier**: an ensemble where member models vote on the final class.
- **Hard voting**: each member predicts a class; the majority wins.
- **Soft voting**: members' predicted probabilities are averaged; the class above threshold wins.
- **Weights**: multipliers giving some members more say; equal unless evidence supports otherwise.
- **Member / base estimator**: one model inside the ensemble.
- **Out-of-fold (OOF) prediction**: a prediction for a row from a model not trained on that row.
- **Pooled predictions**: OOF predictions from all validation folds combined.
- **Disagreement rate**: the share of rows where two models predict different classes.
- **Error correlation**: how often two models are wrong on the same rows.
- **Complementary errors**: models wrong on different rows, so combining them can help.
- **Diversity**: how different members' error patterns are; the source of ensemble gains.
- **Probability output (`predict_proba`)**: a model's confidence for each class; needed for soft voting.
- **Calibration**: whether stated probabilities match observed frequencies.
- **Platt scaling**: the method `SVC(probability=True)` uses to produce probabilities (slower).
- **Decision threshold**: the probability above which a failure is predicted (default 0.5).
- **Best single model**: the strongest individual member, the comparison point for the ensemble.

## 3. Python tools

| Library | Method | Use |
|---|---|---|
| `sklearn.ensemble` | `VotingClassifier(estimators=[(name, pipe), ...], voting='hard'/'soft', weights=...)` | The ensemble |
| `sklearn.base` | `clone()` | Fresh copy of a tuned pipeline per fold |
| — | `for tr, va in splits: m.fit(X.iloc[tr], y.iloc[tr]); pred[va] = m.predict(X.iloc[va])` | OOF loop (pattern only) |
| `sklearn.model_selection` | `cross_val_predict` | **Refuses time splits that don't cover every row** — use the loop |
| model | `.predict()`, `.predict_proba()[:, 1]` | Class / failure probability |
| `sklearn.svm` | `SVC(probability=True)` | Enables `predict_proba` for soft voting |
| `numpy` | `np.full(len(y), np.nan)`, `~np.isnan()` | OOF array; keep only validated rows |
| `numpy` | `np.mean(pred_a != pred_b)` | Disagreement rate |
| `numpy` / `pandas` | `np.corrcoef()`, `DataFrame.corr()` on error indicators | Error correlation table |
| `pandas` | `pd.crosstab()` | Both-wrong / one-wrong counts |
| `sklearn.model_selection` | `cross_validate(voting_clf, X, y, cv=splits, scoring=...)` | Score ensemble on same folds |
| `sklearn.metrics` | `cohen_kappa_score` (optional, not taught) | Agreement beyond chance |
| `sklearn.calibration` | `CalibrationDisplay` (optional) | Check probability reliability |

## 4. Traps for this section

- **Same folds as 1D/1E** for every member and the ensemble.
- **Choose members from evidence** (agreement/error results), not habit.
- **Soft voting needs `predict_proba` from every member.**
- Compare voting against the best single model **and its fold SD** — a gap smaller than the SD is not a win.
