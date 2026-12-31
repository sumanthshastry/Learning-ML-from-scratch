# ML Zero to Hero

A hands-on journey through machine learning, one Jupyter notebook at a time, using real datasets.

## Goals

- Build intuition for core ML concepts by implementing them in notebooks
- Practice on real-world datasets (mostly from [Kaggle](https://www.kaggle.com/datasets))
- Progress from data preprocessing to classical ML, deep learning, and MLOps

## Project Structure

```
.
├── datasets/     # Raw datasets, one subfolder per dataset (downloaded via kagglehub)
├── docs/         # Learning path (BASICS.md), theory per stage (basics/), study notes (reading/)
├── models/       # Pickled models and fitted transformers, one subfolder per lesson
├── notebooks/    # Jupyter notebooks, one subfolder per roadmap section
│   ├── 01-preprocessing/
│   └── 06-model-tuning/
├── src/ml/       # Shared helpers used by every notebook
└── pyproject.toml
```

## Setup

This project uses [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
# Install dependencies into .venv
uv sync

# Launch notebooks (or open them in your IDE using the .venv kernel)
uv run jupyter lab
```

> `jupyter lab` isn't a project dependency yet. Add it with `uv add --dev jupyterlab` or use your IDE's notebook support.

### Tech Stack

`numpy` · `pandas` · `scipy` · `matplotlib` · `seaborn` · `scikit-learn` · `kagglehub`

## Datasets

| Dataset | Source | Used In |
| --- | --- | --- |
| Social Network Ads | [Kaggle: d4rklucif3r/social-network-ads](https://www.kaggle.com/datasets/d4rklucif3r/social-network-ads) | `z-score-standardisation.ipynb` |
| Wines | [Kaggle: ssg8055/wines-dataset](https://www.kaggle.com/datasets/ssg8055/wines-dataset) | `min-max-normalisation.ipynb` |
| Customer Purchase | [Kaggle: ybifoundation/customer-purchase](https://www.kaggle.com/datasets/ybifoundation/customer-purchase) | `ordinal-encoding.ipynb` |
| Pre-owned Cars (India) | [Kaggle: mrmars1010/cars-india-pre-owned](https://www.kaggle.com/datasets/mrmars1010/cars-india-pre-owned) | `one-hot-encoding.ipynb` |
| COVID Toy | [Kaggle: surajthakur21/covid-toy](https://www.kaggle.com/datasets/surajthakur21/covid-toy) | `column-transformer.ipynb` |
| Titanic | [Kaggle: hesh97/titanicdataset-traincsv](https://www.kaggle.com/datasets/hesh97/titanicdataset-traincsv) | `without-pipeline-train.ipynb`, `with-pipeline-train.ipynb`, `function-transformer.ipynb`, `discretization-encoding.ipynb`, `binarization-encoding.ipynb`, `handle-mixed-dataset.ipynb`, `handle-missing-mean-median-imputation.ipynb`, `handle-missing-arbitrary-numerical-imputation.ipynb`, `handle-missing-random-sample-numerical-imputation.ipynb`, `handle-missing-indicator.ipynb`, `handle-missing-automatic-select-imputation.ipynb`, `handle-missing-knn-imputer.ipynb`, `feature-construction-splitting.ipynb` |
| Cement Manufacturing (Concrete) | [Kaggle: vinayakshanawad/cement-manufacturing-concrete-dataset](https://www.kaggle.com/datasets/vinayakshanawad/cement-manufacturing-concrete-dataset) | `power-transformer.ipynb` |
| Sales Orders | [Kaggle: vincentcornlius/sales-orders](https://www.kaggle.com/datasets/vincentcornlius/sales-orders) | `handle-datetime-dataset.ipynb` |
| Housing Price (Ames, advanced regression) | [Kaggle: georgesnasrallah177/housing-price-advanced-regression](https://www.kaggle.com/datasets/georgesnasrallah177/housing-price-advanced-regression) | `handle-missing-category-imputation.ipynb`, `handle-missing-category-frequent-value-imputation.ipynb`, `handle-missing-random-sample-categorical-imputation.ipynb` |
| 50 Startups | [Kaggle: sagarkhairnardd/50-startup](https://www.kaggle.com/datasets/sagarkhairnardd/50-startup) | `handle-missing-mice.ipynb`, `handle-missing-iterative-imputation.ipynb` |
| Placement (simple linear regression) | [Kaggle: mayurdalvi/simple-linear-regression-placement-data](https://www.kaggle.com/datasets/mayurdalvi/simple-linear-regression-placement-data) | `outlier-zscore-iqr.ipynb` |
| Height and Weight | [Kaggle: saranpannasuriyaporn/male-female-height-and-weight](https://www.kaggle.com/datasets/saranpannasuriyaporn/male-female-height-and-weight) | `outlier-percentile.ipynb` |
| Data Science Job (HR analytics) | Local file `datasets/data-science/data_science_job.csv` (Kaggle source not recorded) | `handle-missing-caa.ipynb` |

## Learning Roadmap

### 1. Data Preprocessing & Feature Engineering

- [x] Standardisation (Z-score) — [`notebooks/01-preprocessing/z-score-standardisation.ipynb`](notebooks/01-preprocessing/z-score-standardisation.ipynb)
- [x] Normalisation (Min-Max) — [`notebooks/01-preprocessing/min-max-normalisation.ipynb`](notebooks/01-preprocessing/min-max-normalisation.ipynb)
- [ ] Normalisation (Robust, MaxAbs scaling)
- [x] Handling missing values (mean / median / most-frequent / arbitrary value imputation) — [`column-transformer`](notebooks/01-preprocessing/column-transformer.ipynb), [`without-pipeline-train`](notebooks/06-model-tuning/without-pipeline-train.ipynb), [`handle-missing-mean-median-imputation`](notebooks/01-preprocessing/handle-missing-mean-median-imputation.ipynb), [`handle-missing-arbitrary-numerical-imputation`](notebooks/01-preprocessing/handle-missing-arbitrary-numerical-imputation.ipynb)
- [x] Handling missing values (missing-data analysis, complete case analysis with before/after distribution checks) — [`notebooks/01-preprocessing/handle-missing-caa.ipynb`](notebooks/01-preprocessing/handle-missing-caa.ipynb)
- [x] Handling missing values (categorical: missing category and most-frequent imputation) — [`handle-missing-category-imputation`](notebooks/01-preprocessing/handle-missing-category-imputation.ipynb), [`handle-missing-category-frequent-value-imputation`](notebooks/01-preprocessing/handle-missing-category-frequent-value-imputation.ipynb)
- [x] Handling missing values (random sample imputation, numerical and categorical) — [`handle-missing-random-sample-numerical-imputation`](notebooks/01-preprocessing/handle-missing-random-sample-numerical-imputation.ipynb), [`handle-missing-random-sample-categorical-imputation`](notebooks/01-preprocessing/handle-missing-random-sample-categorical-imputation.ipynb)
- [x] Handling missing values (missing indicator) — [`handle-missing-indicator`](notebooks/01-preprocessing/handle-missing-indicator.ipynb)
- [x] Handling missing values (choosing the imputation strategy with a `GridSearchCV` over a pipeline) — [`handle-missing-automatic-select-imputation`](notebooks/01-preprocessing/handle-missing-automatic-select-imputation.ipynb)
- [x] Handling missing values (KNN imputation) — [`handle-missing-knn-imputer`](notebooks/01-preprocessing/handle-missing-knn-imputer.ipynb)
- [x] Handling missing values (iterative imputation / MICE, done by hand) — [`handle-missing-mice`](notebooks/01-preprocessing/handle-missing-mice.ipynb), [`handle-missing-iterative-imputation`](notebooks/01-preprocessing/handle-missing-iterative-imputation.ipynb)
- [x] Encoding categorical data (Ordinal) — [`notebooks/01-preprocessing/ordinal-encoding.ipynb`](notebooks/01-preprocessing/ordinal-encoding.ipynb)
- [x] Encoding categorical data (One-Hot) — [`notebooks/01-preprocessing/one-hot-encoding.ipynb`](notebooks/01-preprocessing/one-hot-encoding.ipynb)
- [ ] Encoding categorical data (Target)
- [x] Column Transformer (imputation + encoding in one step) — [`notebooks/01-preprocessing/column-transformer.ipynb`](notebooks/01-preprocessing/column-transformer.ipynb)
- [x] Function Transformer (log, sqrt, cube root, square, reciprocal, Yeo-Johnson; Q-Q plots and model comparison) — [`notebooks/01-preprocessing/function-transformer.ipynb`](notebooks/01-preprocessing/function-transformer.ipynb)
- [x] Power Transformer (Box-Cox and Yeo-Johnson, lambdas, R² of linear regression before/after) — [`notebooks/01-preprocessing/power-transformer.ipynb`](notebooks/01-preprocessing/power-transformer.ipynb)
- [x] Discretization (uniform, quantile and k-means binning with `KBinsDiscretizer`, bin edges and labels, before/after plots) — [`notebooks/01-preprocessing/discretization-encoding.ipynb`](notebooks/01-preprocessing/discretization-encoding.ipynb)
- [x] Binarization (`Binarizer` on a family-size feature) — [`notebooks/01-preprocessing/binarization-encoding.ipynb`](notebooks/01-preprocessing/binarization-encoding.ipynb)
- [ ] Discretization (custom bins with `pd.cut`, one-hot encoded bins)
- [ ] Quantile Transformer
- [x] Mixed variables (split numeric and text parts of Cabin, Ticket and a mixed count column) — [`notebooks/01-preprocessing/handle-mixed-dataset.ipynb`](notebooks/01-preprocessing/handle-mixed-dataset.ipynb)
- [x] Date and time features (year, month, week, weekday, hour and time differences with `.dt`) — [`notebooks/01-preprocessing/handle-datetime-dataset.ipynb`](notebooks/01-preprocessing/handle-datetime-dataset.ipynb)
- [x] Feature splitting (`Cabin` and `Ticket` parts, date parts, `Name` into title and surname) — [`handle-mixed-dataset`](notebooks/01-preprocessing/handle-mixed-dataset.ipynb), [`handle-datetime-dataset`](notebooks/01-preprocessing/handle-datetime-dataset.ipynb), [`feature-construction-splitting`](notebooks/01-preprocessing/feature-construction-splitting.ipynb)
- [x] Feature construction (sums, ratios, group aggregates, `PolynomialFeatures`; cross-validated before/after) — [`feature-construction-splitting`](notebooks/01-preprocessing/feature-construction-splitting.ipynb)
- [x] Outlier detection and treatment (z-score and IQR: trimming and capping) — [`outlier-zscore-iqr`](notebooks/01-preprocessing/outlier-zscore-iqr.ipynb)
- [x] Outlier detection and treatment (percentile: trimming and capping) — [`outlier-percentile`](notebooks/01-preprocessing/outlier-percentile.ipynb)
- [ ] Outlier detection and treatment (isolation-based methods)
- [x] Feature selection (SelectKBest with chi-squared) — [`with-pipeline-train`](notebooks/06-model-tuning/with-pipeline-train.ipynb)
- [ ] Feature selection (RFE, model-based, variance threshold)
- [x] Train/test split & k-fold cross-validation (`cross_val_score`) — [`with-pipeline-train`](notebooks/06-model-tuning/with-pipeline-train.ipynb)
- [ ] Cross-validation strategies (stratified, group, time-series)

### 2. Supervised Learning: Regression

- [ ] Simple & multiple linear regression (used as a model in [`power-transformer`](notebooks/01-preprocessing/power-transformer.ipynb); coefficients and assumptions not studied yet)
- [ ] Polynomial regression
- [ ] Regularisation (Ridge, Lasso, ElasticNet)
- [x] Regression metrics (R² score) — [`power-transformer`](notebooks/01-preprocessing/power-transformer.ipynb)
- [ ] Regression metrics (MAE, MSE, RMSE, adjusted R²)

### 3. Supervised Learning: Classification

- [ ] Logistic regression (used as a model in [`function-transformer`](notebooks/01-preprocessing/function-transformer.ipynb); algorithm not studied yet)
- [ ] K-Nearest Neighbours
- [ ] Naive Bayes
- [ ] Support Vector Machines
- [ ] Decision trees (used as a model in [`function-transformer`](notebooks/01-preprocessing/function-transformer.ipynb) and the Titanic pipeline notebooks; splits, depth and pruning not studied yet)
- [x] Classification metrics (accuracy score) — [`function-transformer`](notebooks/01-preprocessing/function-transformer.ipynb), [`with-pipeline-train`](notebooks/06-model-tuning/with-pipeline-train.ipynb)
- [ ] Classification metrics (confusion matrix, precision, recall, F1, ROC-AUC)

### 4. Ensemble Methods

- [ ] Bagging & Random Forest
- [ ] Boosting (AdaBoost, Gradient Boosting, XGBoost, LightGBM)
- [ ] Stacking

### 5. Unsupervised Learning

- [ ] K-Means clustering
- [ ] Hierarchical clustering
- [ ] DBSCAN
- [ ] PCA & dimensionality reduction
- [ ] Anomaly detection

### 6. Model Tuning

- [x] Hyperparameter tuning (Grid search with `GridSearchCV`) — [`with-pipeline-train`](notebooks/06-model-tuning/with-pipeline-train.ipynb)
- [ ] Hyperparameter tuning (Random, Bayesian search)
- [ ] Bias-variance trade-off
- [x] End-to-end workflow without a pipeline (impute, encode, train a decision tree, export with pickle) — [`without-pipeline-train`](notebooks/06-model-tuning/without-pipeline-train.ipynb), [`without-pipeline-predict`](notebooks/06-model-tuning/without-pipeline-predict.ipynb)
- [x] Pipelines with scikit-learn (impute, encode, scale, select features and train in one object, export once) — [`with-pipeline-train`](notebooks/06-model-tuning/with-pipeline-train.ipynb), [`with-pipeline-predict`](notebooks/06-model-tuning/with-pipeline-predict.ipynb)

### 7. Deep Learning

- [ ] Neural network fundamentals
- [ ] PyTorch basics
- [ ] CNNs for images
- [ ] RNNs / LSTMs for sequences
- [ ] Transformers

### 8. NLP & LLMs

- [ ] Text preprocessing & embeddings
- [ ] Fine-tuning pretrained models
- [ ] Retrieval-augmented generation (RAG)

### 9. MLOps

- [ ] Experiment tracking (MLflow)
- [x] Model export and loading with pickle (`save_model` / `load_model`) — [`without-pipeline-predict`](notebooks/06-model-tuning/without-pipeline-predict.ipynb), [`with-pipeline-predict`](notebooks/06-model-tuning/with-pipeline-predict.ipynb)
- [ ] Model serving
- [ ] ML pipelines

### 10. Projects

- [ ] End-to-end capstone projects

## Notebook Conventions

- One concept per notebook, named in `kebab-case` (e.g. `z-score-standardisation.ipynb`)
- Notebooks live in the folder for their roadmap section (e.g. `notebooks/01-preprocessing/`)
- Lessons with several notebooks share a name prefix (e.g. `without-pipeline-train.ipynb`, `without-pipeline-predict.ipynb`) and save models to `models/<lesson>/`
- Each notebook follows: **Concept → Data loading → Implementation → Visualisation → Takeaways**
- Download datasets with `kagglehub` so results are reproducible

### Shared helpers (`src/ml`)

The repeated steps live in the `ml` package, which `uv sync` installs into `.venv`, so notebooks can `from ml import ...`.

| Module | Helpers |
| --- | --- |
| `ml.data` | `download_dataset(handle, name)` downloads into `datasets/<name>` (skips if present); `load_csv(name, file)`; `save_model(obj, lesson, name)` / `load_model(lesson, name)` pickle to and from `models/<lesson>/<name>.pkl` |
| `ml.preprocessing` | `split_features_target(df, target, features=None)` takes columns by name or position (e.g. `target=-1, features=slice(0, 2)`); `scale(scaler, x_train, x_test)` fits on train only and returns DataFrames; `compare_stats(before, after)`; `make_missing(df, column, frac)` removes a share of a column at random; `impute_variants(series, fills)` fills the gaps several ways and `imputation_summary(original, variants)` tabulates the effect; `discretize(x_train, x_test, n_bins, strategy)` bins columns with `uniform`, `quantile` or `kmeans`, fitting on train only; `bin_labels(values, kbins)` gives each value's interval label, consistent with the bin numbers; `compare_transforms(x_train, x_test, y_train, y_test, models, transforms=None)` scores each model under each transform (log, sqrt, square, reciprocal, Yeo-Johnson by default, or your own functions / transformers) |
| `ml.plots` | `plot_scatter_comparison(...)` and `plot_kde_comparison(...)` for before/after charts; `plot_transform_scores(results)` bar-charts the table from `compare_transforms`; `plot_qq_comparison(x)` draws before/after Q-Q plots for every transform; `plot_distribution_qq(x)` draws each column's histogram next to its Q-Q plot; `plot_hist_comparison(before, after)` draws before/after histograms per column; `plot_imputation_comparison(original, variants, kind)` plots a column against its imputed versions as density curves or box plots; `plot_overlay_comparison(full, reduced, columns)` overlays histograms and density curves of the given columns for two versions of a dataset (e.g. before and after dropping rows); `plot_before_after(before, after, column)` draws a histogram and box plot of one column before and after an outlier treatment (trimming or capping); `plot_discretization(x, strategy, n_bins)` draws each column's histogram with bin edges next to the rows per bin, then shows a random sample of values, bin numbers and labels |

Notebooks load the extension `%autoreload 2`, so edits to function bodies in `src/ml` are picked up without restarting the kernel. New helpers, renames and new imports need a kernel restart.

## Resources

- [100 Days of Machine Learning (CampusX, YouTube)](https://www.youtube.com/@campusx-official)
- [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [Hands-On Machine Learning (Aurélien Géron)](https://github.com/ageron/handson-ml3)
- [Kaggle Learn](https://www.kaggle.com/learn)
- [StatQuest (YouTube)](https://www.youtube.com/@statquest)
