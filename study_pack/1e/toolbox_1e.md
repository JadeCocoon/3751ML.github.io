# Toolbox 1E — Four classifiers and tuning

> Toolbox only: where to study, what the words mean, which tools exist. No answers.
> Sources: Study Plan §1, §2, §4, §5, §6 · Delivery Plan §4 (1E), §5 · `topic5_classifiers_tuning.pdf` (this folder)

## 1. What to study

### Logistic regression (required, **no dedicated lecture**)
- **W10 lecture s32** — only worked sigmoid calculation; s20, s35, s37 (meta-learner context)
- **W10 workshop cells 7, 10, 11, 15, 32 + presentation s9** — only LR code
- W4 lecture (Brief) s10, s15 — probability output; LR as NB benchmark
- W1 lecture s21 — model-family table (encoding, scaling, assumptions)
- W9 SVM tutorial ch. 4 + workshop extension — tuned LR vs RBF SVM
- W3 Regression s32–35 — Ridge/LASSO = LR `penalty` / `C`
- W2 kNN workshop Task 4C — compare kNN with LR

### Pick 3 other families (lecture + workshop only)

| Family | Lecture | Workshop |
|---|---|---|
| kNN | W2 s11–29 | W2 Task 4 |
| Gaussian NB | W4 s14–35 | (skip W4 workshop) |
| Decision tree | W7 s5–30, s53–60 | **W7 Tasks 3–4** (depth/leaf, `ccp_alpha` by CV) |
| Random forest | **W8 s1–17** | **W8 student workshop** (RandomizedSearch + `cv_results_`) |
| SVM (RBF) | W9 s5–30 | W9 Tasks 1–7 (grid on C/gamma; Task 5 nested CV; Task 7 selection vs independent) |
| Gradient boosting (HGB) | W10 s17–19 | W10 workshop |

### Tuning
- **W8 lecture s17, s21–35** — hyperparameters; grid vs random search; nested CV
- W3 s25–26 — bias–variance, over/underfitting
- **CRG:** families that differ from each other score higher.
- **Notebook asks 6 questions:** why each family, ranges, tuned vs untuned vs fold SD, edge values, cost, selection optimism.

## 2. Glossary

- **Model family**: a type of model sharing one learning approach (linear, tree, neighbours, margin…).
- **Logistic regression**: weighted sum of features squashed by a sigmoid into a probability.
- **Sigmoid**: the function 1/(1+e^−z) mapping any score to 0–1.
- **Log-loss**: the error LR minimises; penalises confident wrong probabilities.
- **Linear decision boundary**: a straight line/plane separating the classes.
- **kNN**: predicts from the majority class of the k most similar rows.
- **Gaussian Naive Bayes**: fits a bell curve per feature per class and assumes features independent.
- **Decision tree**: a flowchart of yes/no threshold questions.
- **Gini / entropy**: impurity measures a tree uses to choose splits.
- **Pruning (`ccp_alpha`)**: cutting back a tree to reduce overfitting.
- **Random forest**: many trees on bootstrap samples with random feature subsets, averaged.
- **Bootstrap sample**: a sample drawn with replacement from the training data.
- **SVM**: finds the widest-margin boundary between classes.
- **Kernel (RBF)**: lets an SVM draw curved boundaries; `gamma` sets how local each point is.
- **Gradient boosting**: trees added in sequence, each correcting the previous errors.
- **Parameter**: a value the model learns (e.g. LR weights).
- **Hyperparameter**: a setting chosen before training (e.g. tree depth).
- **Search space**: the hyperparameter values you will try, with stated ranges.
- **Log-scale range**: values spaced by multiples (0.001, 0.01, 0.1…).
- **Grid search**: tries every combination in the search space.
- **Random search**: tries a random sample of combinations.
- **Edge value**: best setting lying at the boundary of its range, suggesting the range should widen.
- **Regularisation (`C`)**: penalty strength; in LR/SVM small `C` = stronger penalty, simpler model.
- **Class weight (`balanced`)**: makes rare-class errors count more in training.
- **Overfitting / underfitting**: memorising training data / too simple to learn the pattern.
- **Bias–variance trade-off**: simpler models err consistently, complex models vary between samples.
- **Selection optimism**: the best of many tried settings looks better than it truly is.
- **Nested CV**: an inner CV picks settings, an outer CV scores the whole picking process.
- **Convergence warning**: the solver stopped before finding the best weights; raise `max_iter`.

## 3. Python tools

| Library | Method | Key hyperparameters |
|---|---|---|
| `sklearn.linear_model` | `LogisticRegression()` | `C`, `penalty`, `solver`, `class_weight`, `max_iter` |
| `sklearn.neighbors` | `KNeighborsClassifier()` | `n_neighbors`, `weights`, `p` / `metric` |
| `sklearn.naive_bayes` | `GaussianNB()` | `var_smoothing`, `priors` (needs dense input) |
| `sklearn.tree` | `DecisionTreeClassifier()` | `max_depth`, `min_samples_leaf`, `ccp_alpha`, `class_weight` |
| `sklearn.ensemble` | `RandomForestClassifier()` | `n_estimators`, `max_features`, `max_depth`, `min_samples_leaf`, `class_weight='balanced_subsample'` |
| `sklearn.svm` | `SVC()` | `C`, `gamma`, `kernel`, `probability=True` (for soft voting) |
| `sklearn.ensemble` | `HistGradientBoostingClassifier()` | `learning_rate`, `max_iter`, `max_depth` / `max_leaf_nodes`, `min_samples_leaf` (handles NaN; dense input) |

| Library | Method | Use |
|---|---|---|
| `sklearn.model_selection` | `cross_validate(pipe, X, y, cv=splits, scoring=...)` | Untuned default score |
| `sklearn.model_selection` | `GridSearchCV(pipe, param_grid, cv=splits, scoring=...)` | Exhaustive search |
| `sklearn.model_selection` | `RandomizedSearchCV(..., n_iter, random_state)` | Sampled search |
| `scipy.stats` | `loguniform`, `randint`, `uniform` | Distributions for random search |
| — | `'model__C'` naming | Address a pipeline step's hyperparameter |
| search object | `.best_params_`, `.best_score_`, `.best_estimator_`, `.cv_results_` | Results to save |
| `pandas` | `pd.DataFrame(search.cv_results_)[["mean_test_score","std_test_score","mean_fit_time"]]` | Search-summary table |
| `sklearn.model_selection` | `cross_val_score(search, ...)` | Nested CV (optional) |
| `time` | `time.perf_counter()` | Extra timing |
| `warnings` | `ConvergenceWarning` (`sklearn.exceptions`) | Spot LR/SVM convergence issues |

## 4. Traps for this section

- **Baseline + LR + 3 families = 5 methods** (First band needs ≥ 3 beyond baseline).
- **Same `cv=` folds and same primary metric for every search.**
- **`best_score_` is optimistic** — say so.
- Keep searches small; SVM training time grows fast at ~12k rows.
