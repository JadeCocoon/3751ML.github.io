# Toolbox 1B — Data quality and exploration

> Toolbox only: where to study, what the words mean, which tools exist. No answers.
> Sources: Study Plan §1, §4, §6 · Delivery Plan §3, §4 (1B), §5 · `topic2_data_quality_eda.pdf` (this folder)

## 1. What to study

| Priority | Material | Focus |
|---|---|---|
| **MUST** | **W1 lecture s12–29** (missing values s14) | Missing values have causes; impute inside folds; accuracy trap with rare class |
| **MUST** | **W1 Data Quality workshop** | **Duplicate keys; flag-not-delete; missingness policies and what they hide; question-first plots** |
| USEFUL | W2 kNN lecture s19, s24 | Missing indicator; correlated/irrelevant features distort distance |
| USEFUL | W3 Regression lecture s30–31 | **Outlier vs leverage vs influence (check before removing); multicollinearity and VIF** |
| USEFUL | W4 lecture s16–17 | Correlated sensors double-counted by Naive Bayes (if NB chosen) |
| READ FIRST | `topic2_data_quality_eda.pdf` | Your prepared guide for this stage |

- **Skip:** W3 OLS derivations, residual plots, W3/W4/W5 workshops.
- **Rule:** fixed rules (exact duplicates, spelling fixes) can apply now. **Anything estimated from data (medians, scaling) goes in the pipeline (1C).**
- **Notebook asks 6 questions:** top 3 issues, errors vs extremes, missingness pattern, correlations, class balance, actions taken.

## 2. Glossary

- **Data quality check**: a test for mistakes in the data before trusting it.
- **Full-row duplicate**: two rows identical in every column.
- **Duplicate key**: two rows sharing the same identifying key (e.g. `machine_id` + date).
- **Conflicting duplicate**: duplicate key rows whose values or targets differ.
- **Missing value (NaN)**: a blank cell, e.g. a sensor that did not report.
- **Denominator**: the total a percentage is taken of; must be stated for missingness rates.
- **Structured / blockwise missingness**: blanks clustered by site, firmware, machine or period rather than random.
- **Missing indicator**: an extra yes/no column recording that a value was blank.
- **Imputation**: filling a blank with an estimate such as the median.
- **Range rule**: a stated valid interval (e.g. load 0–100) used to flag impossible values.
- **Impossible value**: a value that breaks a physical/schema rule (e.g. negative power).
- **Outlier**: a value far from the rest; may be an error or a genuine rare event.
- **IQR (interquartile range)**: the spread of the middle 50% of values (Q3 − Q1).
- **IQR rule**: flag values more than 1.5 × IQR beyond Q1 or Q3.
- **Category variant**: the same level spelt differently (case, spaces, typos).
- **Class imbalance**: one target class is far rarer than the other.
- **Correlation**: how strongly two numeric columns move together, from −1 to +1.
- **Multicollinearity**: several predictors so correlated a model cannot separate their effects.
- **VIF (variance inflation factor)**: a score of how much a predictor is explained by the others.
- **Leverage / influence**: how unusual a point's inputs are / how much it changes the fitted model.
- **Decision log**: a table of issue → rows affected → action → before/after counts.
- **Distribution shift (drift)**: later data behaving differently from earlier data.

## 3. Python tools

| Library | Method | Use |
|---|---|---|
| `pandas` | `.duplicated()`, `.duplicated(subset=[...], keep=False)` | Full-row and key duplicates |
| `pandas` | `.groupby(keys).nunique()` | Find keys with conflicting values |
| `pandas` | `.drop_duplicates()` | Apply a fixed duplicate rule |
| `pandas` | `.value_counts(normalize=True, dropna=False)` | Class counts / %, category levels |
| `pandas` | `.isin([0, 1])` | Target validity check |
| `pandas` | `.between(lo, hi)`, boolean masks + `.sum()` | Count rows breaking a range rule |
| `pandas` | `.str.strip()`, `.str.upper()`, `.replace()` | Detect/fix category variants |
| `pandas` | `.isna().mean()`, `.isna().sum()` | Missingness per column |
| `pandas` | `.groupby(col)[cols].apply(lambda d: d.isna().mean())` | Missingness by site/firmware/month/machine/class |
| `pandas` | `.dt.to_period('M')` | Month grouping |
| `pandas` | `pd.crosstab()` | Counts across two categories |
| `pandas` | `.describe()`, `.quantile([0.25, 0.75])` | Ranges and IQR bounds |
| `pandas` | `.corr(numeric_only=True)`, `.unstack()`, `.sort_values()` | Correlation matrix, strongest pairs |
| `seaborn` | `heatmap()`, `boxplot()`, `histplot()`, `countplot()` | Missingness/correlation/distribution plots |
| `matplotlib` | `plt.subplots()`, `ax.set_title()`, `ax.set_xlabel()` | Labelled figures |
| `statsmodels` (optional) | `variance_inflation_factor` | VIF — **check it is on lab PCs or state it** |

## 4. Traps for this section

- **Flag and count impossible values; don't auto-delete.**
- **Missingness by group, with denominators.**
- **No medians/means/scaling computed on the whole dataset here** — that is leakage.
- Documentation does not list every defect; finding them is the task.
