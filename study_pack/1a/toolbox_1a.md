# Toolbox 1A — Environment and first look

> Toolbox only: where to study, what the words mean, which tools exist. No answers.
> Sources: Study Plan §1, §4, §6 · Delivery Plan §3, §4 (1A), §5 · `topic1_environment_inspection.pdf` (this folder)

## 1. What to study

| Priority | Material | Focus |
|---|---|---|
| **MUST** | **W1 lecture s12–29** | Reproducibility (seeds, versions), drift, leakage types (same machine in train and test) |
| **MUST** | **W1 Data Quality workshop §1–6** | **Machine-day data contract**: what one row is, which columns identify it |
| USEFUL | W8 RF student workshop (start) | Locking the test set before anything else |
| USEFUL | Dataset documentation workbook | Expected rows, machines, sites, date range, column roles |
| READ FIRST | `topic0_dataset_guide`, `topic1_environment_inspection.pdf` | Your own prepared guides for this stage |

- **Skip:** W1 Iris example, reinforcement learning slides.
- **Notebook asks 4 questions:** row meaning, prediction moment, repeated machines, reproducibility.

## 2. Glossary

- **Observation / row**: one example in the table; here one machine on one day.
- **Machine-day**: the unit of prediction — a single machine's readings for a single date.
- **Target (y)**: the column the model must predict (`failure_next_7d`).
- **Features / predictors (X)**: the input columns the model is allowed to use.
- **Identifier**: a column that labels a row (e.g. `record_id`, `machine_id`) rather than describing machine condition.
- **Metadata**: columns kept aside for splitting/grouping but not fed to the model.
- **Column role**: the job a column plays (identifier, date, context, sensor, future-only, target).
- **Future-only column**: a column whose value is only known after the prediction moment.
- **Prediction time**: the moment the guess is made; only data known by then may be used.
- **Label horizon**: the window the target looks ahead over (7 days here), so labels mature late.
- **Repeated measures**: the same machine appearing on many rows, making rows not independent.
- **Development set**: data used for all exploring, building and choosing.
- **Locked test set**: data opened once at the very end (2D only).
- **Random seed**: a fixed starting number so random steps give identical results every run.
- **Reproducibility**: someone else can re-run your notebook and get the same numbers.
- **dtype**: the data type pandas assigned to a column (number, text, date).
- **Synthetic data**: program-generated data made to look realistic; limits real-world claims.

## 3. Python tools

| Library | Method / attribute | Use |
|---|---|---|
| `sys` / `platform` | `sys.version`, `platform.python_version()` | Python version |
| `numpy`, `pandas`, `sklearn`, `matplotlib`, `seaborn` | `<module>.__version__` | Package versions |
| — | `RANDOM_STATE = 42` (one constant) | Seed passed to every model/search later |
| `numpy` | `np.random.seed()` / `np.random.default_rng(seed)` | Seed any NumPy randomness |
| `pandas` | `pd.read_csv()` | Load development CSV only |
| `pandas` | `pd.read_excel(..., sheet_name=None)` | Read documentation workbook (needs `openpyxl`) |
| `pandas` | `.shape`, `.dtypes`, `.head()`, `.info()` | First look |
| `pandas` | `.nunique()`, `.unique()` | Count machines, sites |
| `pandas` | `pd.to_datetime()`, `.min()`, `.max()`, `.dt.date` | Date range check |
| `pandas` | `pd.DataFrame({...})` | Build the column-role table |
| `pandas` | `.groupby('machine_id').size()` | Rows per machine |

## 4. Traps for this section

- **Do not open the locked CSV.**
- Workbook says 12,193 rows, 72 machines, 3 sites, 1 Jan–17 Jun 2025 — record any mismatch, don't fix it here.
