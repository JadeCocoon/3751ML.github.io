# Toolbox 1C — Choose predictors and build preprocessing

> Toolbox only: where to study, what the words mean, which tools exist. No answers.
> Sources: Study Plan §1, §3, §4 · Delivery Plan §3, §4 (1C), §5 · `topic3_predictor_preprocessing.pdf` (this folder)

## 1. What to study

| Priority | Material | Focus |
|---|---|---|
| **MUST** | **W1 lecture s12–29** | **4 leakage types** (future info, preprocessing on all data, same machine, repeated test peeking) |
| **MUST** | **W2 kNN lecture s11–12, s19** | Scaling for distance models; **pipeline fits imputation/scaling on training folds only** |
| **MUST** | **Self-study (Study Plan §3)** | `ColumnTransformer`, missing indicator, `handle_unknown='ignore'` — **not coded in workshops** |
| USEFUL | W2 kNN workshop Task 4 | Industrial leakage review; closest `ColumnTransformer` material |
| USEFUL | W3 Regression s31–35 | Multicollinearity/VIF; Ridge (L2) / LASSO (L1) = same idea as LR `penalty`/`C` |
| USEFUL | W7 Trees s42, s58 | Trees need no scaling but categories still need encoding; unseen categories |
| USEFUL | W1 s14; W2 s19 | Missing-value indicator |
| READ FIRST | `topic3_predictor_preprocessing.pdf` | Your prepared guide for this stage |

- **Notebook asks 5 questions:** exclusions, context features, missing-value method, scale/correlation effect on 2 models, leakage prevention.

## 2. Glossary

- **Data leakage**: the model sees information it would not have at prediction time, inflating scores.
- **Target leakage**: a feature that is effectively the answer in disguise (e.g. `days_to_failure`).
- **Preprocessing leakage**: fitting imputers/scalers on all rows so validation rows influence training.
- **Exclusion list**: columns deliberately kept out of X, each with a stated reason.
- **Context feature**: a descriptive category such as site, model family, firmware or shift.
- **Preprocessing**: transforming raw columns into a form a model accepts.
- **Pipeline**: a chain of preprocessing steps plus a model, fitted and applied together.
- **ColumnTransformer**: applies different preprocessing to different column groups, then joins the outputs.
- **Fit / transform / predict**: learn from data / apply what was learned / produce predictions.
- **Imputation (median / most frequent)**: replace blanks with the training median or the most common category.
- **Missing indicator**: a binary column flagging that a value was imputed.
- **Scaling / standardisation**: rescale numbers to mean 0, standard deviation 1.
- **One-hot encoding**: turn a category into one 0/1 column per level.
- **Unseen category**: a level appearing in later data but never in training (new firmware).
- **Sparse vs dense matrix**: storage that skips zeros vs storage of every value; some models need dense.
- **Feature engineering**: creating new predictors from existing ones.
- **Lag feature**: a value from a previous day for the same machine (past-only).
- **Rolling mean**: average over a window of previous rows.
- **Regularisation**: a penalty that shrinks model weights to reduce overfitting.
- **Multicollinearity**: predictors so correlated that their individual effects are unstable.

## 3. Python tools

| Library | Method | Use |
|---|---|---|
| `pandas` | `.drop(columns=[...])`, `.select_dtypes()` | Build X; split numeric vs categorical |
| `pandas` | `.sort_values(['machine_id', 'timestamp'])` | Order before past-only features |
| `pandas` | `.groupby('machine_id')[col].shift(1)` | Lag features (previous day only) |
| `pandas` | `.groupby(...)[col].transform(lambda s: s.shift(1).rolling(k).mean())` | Past-only rolling means |
| `sklearn.pipeline` | `Pipeline([...])`, `make_pipeline()` | Prep + model chain |
| `sklearn.compose` | `ColumnTransformer([...])`, `make_column_selector()` | Numeric/categorical branches |
| `sklearn.impute` | `SimpleImputer(strategy='median', add_indicator=True)` | Numeric blanks + indicator |
| `sklearn.impute` | `SimpleImputer(strategy='most_frequent')` | Categorical blanks |
| `sklearn.preprocessing` | `StandardScaler()` | Scaling |
| `sklearn.preprocessing` | `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` | Encoding; `sparse_output` needs sklearn ≥ 1.2 |
| `sklearn` | `set_config(display='diagram')` | Printable preprocessor diagram |
| `sklearn` | `.get_feature_names_out()` | Final feature list after encoding |

## 4. Traps for this section

- **Exclude:** `record_id`, `machine_id`, `timestamp`, `future_alarm_count_7d`, `days_to_failure`, target — one reason each.
- **All learned steps inside the pipeline**, so they refit per fold.
- **New firmware in the later period** → encoder must ignore unknowns.
- `GaussianNB` and `HistGradientBoostingClassifier` reject sparse input — check your encoder output type.
- Correlated-pair decisions can differ by model family.
