---
title: "Topic 4: Validation Strategy and Baseline"
subtitle: "CMP3751 predictive maintenance: a guide, not a solution"
date: "Version 1 · 9 Dec 2026"
---

# 0. How to use this guide

- **Purpose:** help you *design and justify* your own cross-validation (CV) splits, fold diagnostics, baseline and primary metric. It explains concepts, gives Python tools and skeleton code, and poses questions. It does **not** pick your final design for you.
- **Scope:** development CSV only. **The locked test file is never opened** for any decision in this topic.
- **Builds on:**
    - Topic 0 [topic0_dataset_guide.md](topic0_dataset_guide.md): what a machine-day is, the target, leakage columns.
    - Topic 1 [topic1_environment_inspection.md](topic1_environment_inspection.md): first look at time/group splits.
    - Topic 2 [topic2_data_quality_eda.md](topic2_data_quality_eda.md): duplicates (remove **before** splitting), Section 13.3 (label horizon), 13.4 (positives come in event runs), 14.3 (splits must match deployment).
- **Labels:** **[VERIFIED]** = I ran a light check on the development CSV; re-run it and report your own numbers. **[TO INVESTIGATE]** = run it yourself; no answer given.
- **Terminology:** Section 15. **Links:** Section 16.

## 0.1 Correction to Topic 1 (important)

> **`TimeSeriesSplit(gap=7)` does NOT leave a 7-day gap here.** In scikit-learn, `gap` counts **rows (samples)**, not days. The docs say: *"Number of samples to exclude from the end of each train set before the test set."*

- This dataset has **72 rows per day** (one per machine). So `gap=7` removes 7 rows, about one-tenth of a single day.
- `TimeSeriesSplit` also cuts by row count, so a fold boundary can fall **in the middle of a day** (some machines' 3 March in training, others' in validation).
- **Simplest fix:** define folds by **date**, not by row position (Section 6.1). Topic 1, Section 5 is superseded by this.

## 0.2 Golden rules for this topic

| Rule | Why |
|---|---|
| **1. Decide the design, metric and baseline before tuning** | Choosing them after seeing scores is a form of tuning on validation data. The Week 8 lecture: *"Predefine metric, baseline, acceptable errors… before inspecting results."* |
| **2. The split must imitate deployment** | Week 8: *"Choose folds according to deployment."* Week 1: *"The split should match future use."* |
| **3. One split object, reused by every model** | Fair comparison needs identical validation rows. Store the folds once; pass the same list to every model and search. |
| **4. Show the split, don't just code it** | The brief asks for a fold summary readable *without reading your implementation*. |

---

# 1. What is a deployment scenario?

- **Definition:** the real situation in which the model will be used: **who/what** it predicts for, **when**, **with what information**, and **what action follows**.
- Week 8 lecture: *"An evaluation strategy starts with the prediction unit, target, time and population."*

| Element | In this project | Where to check |
|---|---|---|
| **Prediction unit** | One machine on one day (machine-day) | Topic 0 |
| **Target** | `failure_next_7d`: will this machine fail in the next 7 days? | Data dictionary |
| **Timing** | Predict each day using only data available that day; outcome known 7 days later | Topic 1, "labels mature 7 days late" |
| **Population** | The **same 72 machines**, 3 sites | Brief / workbook |
| **Period** | **Later**: locked test is 18 Jun to 22 Jul 2025, after development (1 Jan to 17 Jun) | Brief |
| **Action** | An alarm sends maintenance staff to inspect | Brief (implied) |

- **Key point:** the locked test = **future days of machines the model has already seen**. That is the deployment scenario your validation should imitate.

---

# 2. What is a validation design?

- **Definition:** the rule that decides **which development rows train the model and which rows judge it**, repeated across several folds.
- It includes:
    - **How rows are assigned** (random, by machine, by date, or a mix).
    - **How many folds** and how big each validation block is.
    - **Exclusions** (e.g. a gap between training and validation).
    - **What is fitted inside folds** (imputer, scaler, encoder: Topic 2, Section 17).
- **Role of validation data** (Week 8, "Three roles for data"):

| Data | Job |
|---|---|
| Training folds | Fit model parameters |
| Validation folds | Choose hyperparameters, preprocessing, thresholds, models |
| Locked test | Estimate performance of the final frozen procedure **once** |

---

# 3. How does a validation design approximate a deployment scenario?

- Each validation fold is a **rehearsal** of deployment: "pretend it is date X; train on what we would have had; predict what comes next."
- A good design makes the **relationship between training and validation rows** the same as the relationship between **development and locked test**.

## 3.1 Future observations of known machines vs unseen machines

| Term | Meaning | Real-world example | Split that imitates it |
|---|---|---|---|
| **Future observations of known machines** | Same machines, **later dates** | Locked test here: same 72 machines, 18 Jun onwards | **Chronological** (train earlier dates, validate later dates) |
| **Unseen machines** | Machines the model **never trained on** | Manufacturer installs new machines or sells the model to another factory | **Grouped** by `machine_id` (`GroupKFold`) |
| **Unseen machines in the future** | New machines **and** later dates | New site opens next year | Grouped **and** chronological together |
| **Unseen site** | Whole site held out | Deploy to a 4th site | Grouped by `site_id` (only 3 groups, so very coarse) |

## 3.2 What scenarios could a validation design approximate?

| Design | Scenario it imitates | Risk if used for this project |
|---|---|---|
| **Random row K-fold** (`KFold`, `StratifiedKFold`) | Rows are independent and exchangeable | **Optimistic.** Neighbouring days of the same machine (near-copies) land on both sides; future predicts past. Week 1: *"Entity overlap: records from the same machine appear in both sets."* |
| **Grouped by machine** (`GroupKFold`, `StratifiedGroupKFold`) | New machines | Still mixes time (trains on June, validates on January). Answers a **different question** to the locked test |
| **Chronological, expanding window** | Retrain on all past data, predict the next period | Closest to locked test. Fewer folds; early folds have little training data |
| **Chronological, sliding window** | Retrain on a fixed recent window | Useful if behaviour drifts; less training data per fold |
| **Chronological + grouped** | New machines, later dates | Strictest; fewer rows per fold; may be a sensitivity check rather than main design |
| **Single holdout** (last N weeks) | One rehearsal of deployment | One number, no variance estimate; easy to overfit |

> **Your decision:** which scenario is the *intended generalisation target*? The brief says the locked test is a later period. If you also want to claim "works on new machines", you need evidence from a grouped design too. **State the target in one sentence before you build folds.**

---

# 4. Candidate designs for this dataset (compare, then choose)

| Property | Random K-fold | GroupKFold (machine) | Date-based expanding window + gap | Date-based + machine groups |
|---|---|---|---|---|
| Respects time order | No | No | **Yes** | **Yes** |
| Machine overlap train/val | Yes | **No** | Yes (by design) | **No** |
| Handles 7-day label overlap | No | No | **Yes, with gap** | **Yes, with gap** |
| Matches locked test scenario | No | No | **Yes** | Stricter than needed |
| Rows per fold | High | High | Grows each fold | Lowest |
| Every row validated once? | Yes | Yes | **No** (earliest block never validated) | No |

**Questions to answer in your write-up:**

1. Which column best matches the locked test scenario, and why?
2. What would you lose with that choice (e.g. no "new machine" evidence, fewer folds)?
3. Would a second design be useful as a **sensitivity check** (not for tuning)?

---

# 5. Seven-day target windows

## 5.1 What is a seven-day target window here?

- `failure_next_7d = 1` on day *d* if the machine fails within the next 7 days.
- **[VERIFIED]** `failure_next_7d` equals `days_to_failure <= 7` exactly, and positive rows have `days_to_failure` 1 to 7 (999 = no failure in horizon). So day *d*'s label depends on what happens on days **d+1 to d+7**.
- **[TO INVESTIGATE]** Confirm the window yourself: is the failure day itself labelled? Is it *d+1..d+7* or *d..d+6*? Your gap length depends on this.
- **Consequence:** each failure creates a **run of ~7 consecutive positive days** (Topic 2, Section 13.4). **[VERIFIED]** ~223 failure events behind ~1,560 positive rows (after removing 97 duplicates).

## 5.2 Can windows overlap a training/validation boundary?

- **Yes.** Picture a boundary between training (up to 31 Mar) and validation (from 1 Apr):

```
Day:                    25 26 27 28 29 30 31 | 1  2  3  4  5  6  7
Role:                   ------ training ---- | ---- validation ---
31 Mar label looks at:                       | 1  2  3  4  5  6  7  (all in validation)
28 Mar label looks at:              29 30 31 | 1  2  3  4           (partly in validation)
```

- The label of 31 March was **decided by a failure inside the validation block**.
- So the model learns "this machine's state on 31 Mar means failure soon" from the **same failure event** it is then asked to predict on 1 to 7 April. That is **leakage**: validation looks easier than real deployment.
- Topic 2, Section 13.3 raised the same issue at the development/locked boundary: 17 June's label looks into 18 to 24 June.

## 5.3 How can a split address the risk?

| Fix | How | Trade-off |
|---|---|---|
| **Gap (embargo)** | Drop training rows whose 7-day window reaches into validation: training ends ≥ 7 days before validation starts | Loses ~7 days × 72 machines ≈ 504 training rows per fold |
| **Purge** | Drop only training rows whose label actually depends on validation-period days (same as gap for a fixed horizon) | Same effect here; more general name |
| **Gap after validation** (only if later data trains a fold) | Not needed in an expanding window, because training is always earlier | Needed in K-fold designs where training data sits after the validation block |
| **Group by machine as well** | Same machine never on both sides | Removes known-machine scenario |

- **Gap arithmetic (check it yourself):** if day *d*'s window is *d+1..d+7* and validation starts on day *v*, the last safe training day is the one where *d + 7 < v*. Work out which days must be dropped.
- **Gap is a fixed rule** (no statistics learned), so it can be set before any modelling.

## 5.4 What limitations remain?

- **Feature look-back is fine; feature look-ahead is not.** Lag/rolling features for early validation days use training-period sensor data. That is realistic (you would have it in deployment). Check no feature uses **future** days.
- **Leakage columns:** `days_to_failure` and `future_alarm_count_7d` must be dropped before any fold work (Topic 0). A gap does not fix these.
- **Global preprocessing decisions** made from full-development EDA (Topic 2, rule 3) still touch validation rows. State this.
- **Same machines, correlated rows:** fold scores are not independent; mean ± SD is **not** a confidence interval (Week 8, slide 25).
- **Few events per fold:** a 3-week validation block may contain only a few dozen failure events. Scores will be noisy.
- **Development/locked boundary:** development labels for 11 to 17 June are decided by events in the locked period. [TO INVESTIGATE] whether to mention this as a limitation, or drop those rows from final training. (Do **not** open the locked file to check.)
- **Distribution shift:** **[VERIFIED]** positive rate varies by month (January ≈ 6%, February to June ≈ 13 to 17%). Earlier folds may look unlike later ones, and unlike the locked period.
- **[TO INVESTIGATE]** positives per day taper in the last days of June (e.g. 13 on 8 Jun, 5 on 17 Jun). Natural variation, or right-censoring of labels near the end? Either way, the last validation fold's prevalence may be affected.

---

# 6. Building the splits in Python

## 6.1 Date-based expanding window with a gap (skeleton)

- **Idea:** produce a list of `(train_idx, val_idx)` pairs. scikit-learn's `cross_validate`, `GridSearchCV` and `RandomizedSearchCV` all accept such a list as `cv=`.
- **You choose:** first training end date, validation block length, number of folds, gap length. Justify each.

```python
import numpy as np
import pandas as pd

# df: development data, exact duplicates removed, leakage columns dropped
df = df.sort_values(["timestamp", "machine_id"]).reset_index(drop=True)
day = pd.to_datetime(df["timestamp"]).dt.normalize()

def date_folds(day, first_val_start, val_days, n_folds, gap_days):
    """Return a list of (train_idx, val_idx) using calendar dates, not row counts."""
    folds = []
    v_start = pd.Timestamp(first_val_start)
    for k in range(n_folds):
        v_end = v_start + pd.Timedelta(days=val_days - 1)
        train_end = v_start - pd.Timedelta(days=gap_days + 1)
        train_idx = np.where(day <= train_end)[0]
        val_idx = np.where((day >= v_start) & (day <= v_end))[0]
        folds.append((train_idx, val_idx))
        v_start = v_end + pd.Timedelta(days=1)
    return folds

# folds = date_folds(day, first_val_start="2025-0?-??", val_days=??, n_folds=?, gap_days=?)
```

- **Things to check:** the last fold must not run past 17 June; every validation block should have enough positives (Section 7).
- **Sliding window variant:** add a `train_start = train_end - window` limit.

## 6.2 Grouped alternative (sensitivity check)

```python
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

cv_group = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
group_folds = list(cv_group.split(X, y, groups=df["machine_id"]))
```

- `StratifiedGroupKFold` tries to balance positive rates while keeping machines together.
- **Note:** this mixes time, so a gap concept does not apply cleanly. It answers the "new machines" question.

## 6.3 Combined (new machines, later dates)

- Take each date fold from 6.1, then also remove from training any machine that appears in that fold's validation block (e.g. assign machines to groups, rotate a group out per fold).
- [TO INVESTIGATE] whether rows per fold stay large enough.

## 6.4 Reproducibility

- Fix and print `random_state` wherever shuffling is used.
- Build the folds **once**, save them (e.g. `pd.to_pickle(folds, "folds.pkl")` or a CSV of `row_id, fold, role`), and reuse them in every later topic.
- Record dates, not just row indices, so a reader can rebuild them.

---

# 7. Fold diagnostics

## 7.1 What to report per fold

| Column | Answers the question |
|---|---|
| Fold | Which rehearsal |
| **Train start / end date** | What history the model had |
| **Gap (days)** and gap dates | Did the embargo happen? |
| **Validation start / end date** | Which future period was judged |
| **n train / n validation** | Sample counts |
| **Positives train / validation** | Positive-class counts |
| **Prevalence train / validation (%)** | Is the class balance stable? |
| **Failure events in validation** | Events, not rows (Topic 2, Section 13.4) |
| **Machines train / validation / overlap** | Machine overlap |
| **Sites in validation** | Site coverage |
| **Rows dropped by gap** | Cost of the embargo |

## 7.2 Template (copy into notebook and fill)

| Fold | Train dates | Gap dates | Val dates | n train | n val | Pos train (%) | Pos val (%) | Events val | Machines train / val / overlap |
|---|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | | / / |
| 2 | | | | | | | | | / / |
| ... | | | | | | | | | / / |

## 7.3 Building it (skeleton)

```python
rows = []
for k, (tr, va) in enumerate(folds, start=1):
    d_tr, d_va = day.iloc[tr], day.iloc[va]
    m_tr, m_va = set(df.loc[tr, "machine_id"]), set(df.loc[va, "machine_id"])
    rows.append({
        "fold": k,
        "train_dates": f"{d_tr.min():%d %b} to {d_tr.max():%d %b}",
        "val_dates":   f"{d_va.min():%d %b} to {d_va.max():%d %b}",
        "gap_days":    (d_va.min() - d_tr.max()).days - 1,
        "n_train": len(tr), "n_val": len(va),
        "pos_train": int(y.iloc[tr].sum()), "pos_val": int(y.iloc[va].sum()),
        "prev_val_%": round(100 * y.iloc[va].mean(), 1),
        "machines_overlap": len(m_tr & m_va),
        # events in validation: how would you count distinct failures? (hint: days_to_failure == 1)
    })
fold_summary = pd.DataFrame(rows)
fold_summary
```

- **Assertions** make the checks visible and automatic:

```python
for tr, va in folds:
    assert set(tr).isdisjoint(va)            # no row on both sides
    assert day.iloc[tr].max() < day.iloc[va].min()   # time order
```

- **Optional plot:** a horizontal bar per fold (training / gap / validation coloured) on a date axis. One figure lets a reader check the whole design at a glance.

## 7.4 What machine overlap means

- **Machine overlap** = number of machines with rows in **both** training and validation for a fold.
- In a chronological design, overlap = 72 is **expected and correct**: it matches the locked test (same machines, later days).
- In a grouped design, overlap must be **0**; anything else is a bug.
- **Report it either way**, so the reader sees you know which scenario you are testing.

## 7.5 What can fold diagnostics reveal?

| Pattern | What it suggests | Possible response |
|---|---|---|
| A fold with 0 or very few positives | Metrics like recall/PR-AUC undefined or very noisy | Longer validation blocks, fewer folds |
| Prevalence drifts across folds | Distribution shift over time (January is low) | Report per-fold baseline; prefer metrics that account for prevalence |
| Few failure events per fold | High fold-to-fold variance | Report SD and per-fold scores, not just the mean |
| First fold has tiny training set | Early fold scores reflect data scarcity, not model quality | Start validation later; or comment on it |
| Unexpected machine overlap | Bug in grouping | Fix before modelling |
| Gap dates missing or 0 | Embargo not applied | Fix before modelling |
| A site missing from a fold | Results don't cover that site | Comment on coverage |

---

# 8. Fair comparison across models

- **Same folds:** pass the **same `folds` list** to every model, search and the voting classifier (Topic on voting depends on this).
- **Same rows:** if one model needs imputation and another does not, put the imputer **inside** each model's `Pipeline` rather than dropping rows for one model only.
- **Same metric and baseline** for all.
- **Store fold-level scores**, not just means:

```python
from sklearn.model_selection import cross_validate

res = cross_validate(pipe, X, y, cv=folds, scoring=scoring,
                     return_train_score=False)
# res["test_<metric>"] is one score per fold -> keep them for paired comparison
```

- **Paired comparison** (Week 8, slide 33): difference per fold, D_i = score(model A, fold i) − score(model B, fold i). Report mean D and each D_i.
- **Same validation observations wherever design permits:** in an expanding window, the earliest block is never validated. That is fine, but every model must skip it in the same way.
- **Tuning caveat:** `best_score_` after a search is optimistic, because the same folds chose the winner (Week 8). Nested CV fixes this, at extra cost; at minimum, state it.

---

# 9. Baseline

## 9.1 What does a baseline predict?

- A baseline **does not learn a relationship from predictors**. It uses only the **class distribution** of the training fold (or a fixed rule).
- Week 1: *"A baseline gives the score meaning… Classification baseline: predict the most common class."*
- Tool: `sklearn.dummy.DummyClassifier`, refitted inside each training fold like any model.

| `strategy` | Predicts | Probability output |
|---|---|---|
| `"most_frequent"` | Always class 0 (no failure) | 1.0 for class 0 |
| `"prior"` | Always class 0 | Training-fold prevalence for every row |
| `"stratified"` | Random 0/1 at the training-fold rate | Random |
| `"uniform"` | Random 0/1, 50/50 | 0.5 |
| `"constant"` (`constant=1`) | Always "failure" | n/a |

## 9.2 Can a behaviour be an informative reference given the class distribution?

**[TO INVESTIGATE]** Fill in this table with your own fold results, and think about *why* each value appears:

| Metric | Expected for "always 0" (most_frequent / prior) | Expected for "always 1" | Your fold mean (SD) |
|---|---|---|---|
| Accuracy | ≈ 1 − prevalence (high!) | ≈ prevalence | |
| Recall | ? | ? | |
| Precision | ? (hint: `zero_division`) | ? | |
| Balanced accuracy | ? | ? | |
| MCC | ? | ? | |
| ROC-AUC (from probabilities) | ? | n/a | |
| PR-AUC / average precision | ? (hint: relates to prevalence) | n/a | |

- **Why it is informative:** "always 0" scores around **87% accuracy** but catches **no failures**. That proves accuracy is the wrong selection metric. (Week 1 slide: *"95% accuracy can miss every failure."*)
- **For PR-AUC, the "no skill" reference is the validation-fold prevalence**, so it differs per fold. Report the baseline per fold, not just overall.
- **Optional extra reference:** a one-line **domain rule** (e.g. "alarm if `alarm_count_24h` > 0"). Week 1: *"Include the current rule or working process when one exists."* It is simple, transparent and harder to beat than a dummy. [TO INVESTIGATE] whether the brief allows it as *the* baseline or only as an extra.

```python
from sklearn.dummy import DummyClassifier
baseline = DummyClassifier(strategy="prior")   # choose and justify your strategy
# cross_validate(baseline, X, y, cv=folds, scoring=scoring)
```

---

# 10. Metrics

## 10.1 Confusion-matrix vocabulary (positive = failure within 7 days)

|  | Predicted failure | Predicted no failure |
|---|---|---|
| **Actual failure** | TP: caught | FN: **missed failure** |
| **Actual no failure** | FP: **false alarm** (wasted inspection) | TN |

## 10.2 What exists, what it rewards, what it may conceal

| Metric | sklearn | Rewards | May conceal in this problem |
|---|---|---|---|
| **Accuracy** | `accuracy_score` | Getting most rows right | Dominated by the ~87% negatives; "always 0" looks good |
| **Recall** (sensitivity) | `recall_score` | Catching failures | Number of false alarms; "always 1" gets recall = 1 |
| **Precision** | `precision_score` | Alarms being real | Missed failures; a model with 1 correct alarm scores 1.0 |
| **Specificity** | `recall_score(pos_label=0)` | Few false alarms on healthy days | Missed failures |
| **F1** | `f1_score` | Balance of precision and recall | Treats a miss and a false alarm as equally bad; ignores TN; threshold-dependent |
| **F-beta** (e.g. F2) | `fbeta_score(beta=2)` | Recall weighted more than precision | You must justify β |
| **Balanced accuracy** | `balanced_accuracy_score` | Mean of recall and specificity | Precision / alarm volume; at 13% prevalence it can look fine while most alarms are false |
| **MCC** | `matthews_corrcoef` | Uses all four cells; 0 for constant predictors | Harder to explain to managers; threshold-dependent |
| **ROC-AUC** | `roc_auc_score` | Ranking positives above negatives, all thresholds | Can look high under imbalance because there are many easy negatives |
| **PR-AUC / average precision** | `average_precision_score` | Ranking quality focused on the positive class | Not tied to a chosen threshold; baseline = prevalence, so differs across folds |
| **Brier score / log loss** | `brier_score_loss`, `log_loss` | Accurate probabilities (calibration) | Ranking quality; Brier can look good for "prior" baseline |
| **Precision at an alert budget** (e.g. top k per day) | custom | Usefulness given limited inspection staff | Needs an operational assumption you must state |

## 10.3 Row-level vs event-level

- All metrics above count **machine-days**. One failure = ~7 positive rows.
- A model that warns on **1 of the 7 days** before each failure has row recall ≈ 14%, but **event recall** (failures with at least one warning) = 100%.
- [TO INVESTIGATE] whether to add an **event-level recall** as a secondary diagnostic. It may better match "identify machines likely to fail". Not needed for the primary metric, but useful in discussion.

## 10.4 Threshold-dependent vs threshold-free

| Type | Examples | Implication |
|---|---|---|
| **Threshold-free** (use probabilities/scores) | ROC-AUC, PR-AUC, Brier | Compare models before choosing an alarm threshold |
| **Threshold-dependent** (use 0/1 predictions) | Accuracy, recall, precision, F1, balanced accuracy, MCC | Default threshold 0.5 may be poor under imbalance; choose threshold on development data only (Week 8, 5A) |

- Requirement for threshold-free metrics: every model must give probabilities or scores (`predict_proba` or `decision_function`). Check this for your planned classifiers (e.g. `SVC` needs `probability=True` or `decision_function`).

---

# 11. Which metric should govern model selection?

## 11.1 Principles

- Choose **one primary selection metric** before tuning. Others are **secondary** (reported, not optimised).
- It should reflect the **cost structure**: a missed failure (FN) is usually far more expensive than an inspection (FP), but too many false alarms make staff ignore the system.
- It should **not be fooled by imbalance** (a constant predictor must score poorly).
- It should be **stable enough** to compare across folds with few events.

## 11.2 Should vs should not

| Use as primary? | Metric | Reason (to expand in your own words) |
|---|---|---|
| **Should not** | Accuracy | Constant "no failure" wins |
| **Should not** | Training score / `best_score_` alone | Optimistic; same data selected the model |
| **Should not** | Recall alone or precision alone | Each is trivially maximised by a constant predictor |
| **Use with care** | ROC-AUC | Can look strong under imbalance |
| **Defensible candidates** | PR-AUC / average precision; balanced accuracy (taught in Week 8); MCC; F2 | Each has a different argument. Pick one, justify it against Section 10.2, report the others |

> **Your decision:** write a 3-to-5 sentence justification: what the metric rewards, why that matches the maintenance cost structure, what it hides, and which secondary metrics cover what it hides.

## 11.3 Configuring metrics in code

```python
from sklearn.metrics import make_scorer, matthews_corrcoef, fbeta_score, precision_score

scoring = {
    "ap": "average_precision",
    "bal_acc": "balanced_accuracy",
    "recall": "recall",
    "precision": make_scorer(precision_score, zero_division=0),
    "mcc": make_scorer(matthews_corrcoef),
    "f2": make_scorer(fbeta_score, beta=2),
    "roc_auc": "roc_auc",
    "brier": "neg_brier_score",
}
PRIMARY = "?"   # set before tuning, e.g. used as refit=PRIMARY in GridSearchCV
```

- `refit=PRIMARY` in `GridSearchCV` / `RandomizedSearchCV` tells sklearn which metric picks the winner when several are scored.
- `zero_division=0` avoids warnings when a fold has no predicted positives.

---

# 12. Expected evidence checklist

| Evidence | Done? |
|---|---|
| One-sentence generalisation target (known machines, later period?) | |
| Design choice with reasons and rejected alternatives | |
| Gap length derived from the label window, with arithmetic | |
| Reusable `folds` object, saved, with seed/dates recorded | |
| **Fold summary table** (dates, counts, positives, events, machine overlap) | |
| Assertions: disjoint, time-ordered, gap applied | |
| Optional timeline figure of folds | |
| Baseline configuration and per-fold baseline scores | |
| Primary metric named and justified **before** tuning; secondary metrics listed | |
| Stated limitations (Section 5.4) | |

---

# 13. Marking criteria: what this topic can hit

Source: [criteria.md](criteria.md).

## 13.1 Direct hits (focus here)

| Criterion (criteria.md wording) | What to show | Guide sections |
|---|---|---|
| **"Cross-validation correctly implemented and performed"** | Date-based folds with gap; no leakage columns; preprocessing in pipelines; assertions pass; same folds everywhere | 4, 5, 6, 8 |
| **"Baseline classifier implemented"** (Part 1, listed twice) | `DummyClassifier` inside the same CV, scored on the same metrics, per fold | 9 |
| **"Well-formatted tables and/or plots produced"** | Fold summary table; optional fold timeline; baseline results table | 7 |
| **"Clear understanding of the approaches used"** | Explain *why* random splits leak here, and what the gap fixes | 3, 5 |
| **"Justifications are clear and accurate"** | Design, gap length, baseline strategy and primary metric each justified | 4, 5.3, 9, 11 |
| **"All discussion subtasks completed"** | Answer every question in the brief (Section 14 maps them) | 14 |

## 13.2 Indirect hits (this topic sets them up)

| Criterion | Link |
|---|---|
| "Hyperparameter tuning attempted" | Tuning uses these folds and the primary metric (`refit=`) |
| "Voting classifier… well-considered configuration" | Voting selection must use the same folds; needs probability-capable models if soft voting |
| Code quality: "clear, well-structured", "runs on lab PCs" | Reusable split function, saved folds, fixed seeds, standard sklearn only |
| Part 2 "Present a range of key classification metrics" | The metric set chosen here is reused on the locked test |
| Part 2 "Do not use the locked dataset for classifier tuning" | All design/metric choices are made from development data only |
| Part 2 "Analyse baseline" | The baseline here is the reference for locked-test discussion |
| Part 2 "Clearly describe limitations" | Section 5.4 limitations carry forward |

## 13.3 Suggested emphasis (my reading; confirm against your brief)

1. **Correct, leakage-aware split** (date-based, gap justified from the 7-day label).
2. **Readable fold summary table** that a marker can check without code.
3. **Primary metric fixed before tuning**, with a clear "rewards / conceals" argument.
4. **Baseline in the same CV**, reported per fold.
5. **Limitations stated honestly** (correlated folds, few events, prevalence drift, boundary overlap).

---

# 14. Map of your brief's questions to sections

| Your question | Section |
|---|---|
| What is a deployment scenario? | 1 |
| What is a validation design? | 2 |
| How does a validation design approximate a deployment scenario? | 3 |
| Future observations of known machines / unseen machines? | 3.1 |
| What scenarios could a validation design approximate? | 3.2, 4 |
| Fold training/validation dates; sample and positive counts? | 7.1 to 7.3 |
| What is machine overlap? | 7.4 |
| What can fold diagnostics reveal? | 7.5 |
| What are seven-day target windows here? | 5.1 |
| Can windows overlap a boundary? | 5.2 |
| How can a split address the risk? | 5.3, 6.1 |
| What limitations remain? | 5.4 |
| What does a baseline predict? | 9.1 |
| Can a behaviour be an informative reference? | 9.2 |
| What metrics exist? | 10 |
| What metrics can / should / should not govern selection? | 11 |
| What do metrics reward and conceal here? | 10.2, 10.3 |

**Questions for you (Dan):**

1. **Generalisation target:** are you aiming only at "same machines, later period" (matches locked test), or also "new machines"? This decides whether a grouped design is needed as a second check.
2. **Cost assumption:** does the brief or lecturer say how costly a missed failure is versus a false alarm? That drives the primary metric (e.g. F2 or PR-AUC vs balanced accuracy).
3. **Domain-rule baseline:** do you want a one-feature rule alongside `DummyClassifier`, or keep the dummy only?
4. **Would a worked mini-example help** (e.g. building one date fold by hand and checking its gap), so you can copy the pattern?

---

# 15. Terminology

- **Deployment scenario:** the real setting the model will be used in: unit, timing, population, action.
- **Validation design:** the rule that assigns development rows to training or validation in each fold.
- **Generalisation target:** the kind of new data you claim the model works on (later days, new machines, new site).
- **Fold:** one train/validation partition of the development data.
- **Expanding window:** each fold trains on *all* earlier data; the training set grows fold by fold.
- **Sliding (rolling) window:** each fold trains on a fixed-length recent period.
- **Rolling-origin evaluation:** repeated chronological train-then-validate steps with a moving start point of validation.
- **Gap / embargo:** days removed between training and validation so label windows don't cross the boundary.
- **Purging:** removing training rows whose labels depend on validation-period outcomes.
- **Label (target) window / horizon:** the future period a label looks at (here 7 days).
- **Right-censoring:** near the end of the data, some outcomes are not yet observable, so labels may be incomplete.
- **Machine overlap:** number of machines present in both training and validation of a fold.
- **Failure event:** one actual failure; it creates ~7 positive machine-days.
- **Event-level recall:** share of failure events with at least one alarm beforehand.
- **Prevalence:** share of rows that are positive.
- **Distribution shift:** data characteristics (e.g. prevalence) change over time.
- **Baseline / DummyClassifier:** a reference model that ignores predictors; any useful model must beat it.
- **Threshold:** probability cut-off turning a score into an alarm (0/1).
- **TP / FP / FN / TN:** true positive, false positive (false alarm), false negative (missed failure), true negative.
- **Recall (sensitivity):** TP / (TP + FN), share of failures caught.
- **Precision:** TP / (TP + FP), share of alarms that are real.
- **Specificity:** TN / (TN + FP), share of healthy days correctly left alone.
- **F1 / F-beta:** harmonic mean of precision and recall; beta > 1 weights recall more.
- **Balanced accuracy:** mean of recall and specificity.
- **MCC (Matthews correlation coefficient):** −1 to +1 summary of all four confusion cells; 0 = no better than chance.
- **ROC-AUC:** probability a random positive is scored above a random negative.
- **PR-AUC / average precision (AP):** area under the precision-recall curve; no-skill level = prevalence.
- **Brier score:** mean squared error of predicted probabilities.
- **Calibration:** whether predicted probabilities match observed frequencies.
- **Paired comparison:** comparing two models fold by fold on the same rows.
- **Nested CV:** an outer CV loop to estimate performance of a whole tuning procedure, with tuning inside an inner loop.
- **`refit`:** the GridSearchCV setting naming which metric chooses the final configuration.

---

# 16. Sources

- Marking criteria: criteria.md (project file).
- CMP3751 Week 8 Lecture "Random Forests and Evaluation Strategy" (slides 21 to 35: intended use, three data roles, stratified/grouped/temporal folds, gap, metrics, Brier, paired comparison, nested CV; workshop 4B on `TimeSeriesSplit(gap=…)` and `GroupKFold`).
- CMP3751 Week 1 Lecture (leakage types, "split should match future use", baselines, "95% accuracy can miss every failure").
- Earlier guides: Topic 0, 1, 2 (this project).
- Development CSV light checks (9 Dec 2026): positive rate by month and site, end-of-period positive counts, `days_to_failure` values.

```
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html  (gap = samples, verified)
- https://scikit-learn.org/stable/modules/cross_validation.html
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
- https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html
- https://scikit-learn.org/stable/modules/model_evaluation.html
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html
```
