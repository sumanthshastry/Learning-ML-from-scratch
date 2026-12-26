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
├── docs/         # Theory notes (BASICS.md)
├── models/       # Trained models and fitted transformers exported with pickle
├── notebooks/    # Topic-wise Jupyter notebooks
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

`numpy` · `pandas` · `matplotlib` · `seaborn` · `scikit-learn` · `kagglehub`

## Datasets

| Dataset | Source | Used In |
| --- | --- | --- |
| Social Network Ads | [Kaggle: d4rklucif3r/social-network-ads](https://www.kaggle.com/datasets/d4rklucif3r/social-network-ads) | `z-score-standardisation.ipynb` |
| Wines | [Kaggle: ssg8055/wines-dataset](https://www.kaggle.com/datasets/ssg8055/wines-dataset) | `min-max-normalisation.ipynb` |
| Customer Purchase | [Kaggle: ybifoundation/customer-purchase](https://www.kaggle.com/datasets/ybifoundation/customer-purchase) | `ordinal-encoding.ipynb` |
| Pre-owned Cars (India) | [Kaggle: mrmars1010/cars-india-pre-owned](https://www.kaggle.com/datasets/mrmars1010/cars-india-pre-owned) | `one-hot-encoding.ipynb` |
| COVID Toy | [Kaggle: surajthakur21/covid-toy](https://www.kaggle.com/datasets/surajthakur21/covid-toy) | `column-transformer.ipynb` |
| Titanic | [Kaggle: hesh97/titanicdataset-traincsv](https://www.kaggle.com/datasets/hesh97/titanicdataset-traincsv) | `without-pipeline.ipynb` |

## Learning Roadmap

### 1. Data Preprocessing & Feature Engineering

- [x] Standardisation (Z-score) — [`notebooks/z-score-standardisation.ipynb`](notebooks/z-score-standardisation.ipynb)
- [x] Normalisation (Min-Max) — [`notebooks/min-max-normalisation.ipynb`](notebooks/min-max-normalisation.ipynb)
- [ ] Normalisation (Robust, MaxAbs scaling)
- [x] Handling missing values (mean / most-frequent imputation) — [`column-transformer`](notebooks/column-transformer.ipynb), [`without-pipeline`](notebooks/without-pipeline.ipynb)
- [ ] Handling missing values (missing-data analysis, missing indicators, median / KNN / iterative imputation)
- [x] Encoding categorical data (Ordinal) — [`notebooks/ordinal-encoding.ipynb`](notebooks/ordinal-encoding.ipynb)
- [x] Encoding categorical data (One-Hot) — [`notebooks/one-hot-encoding.ipynb`](notebooks/one-hot-encoding.ipynb)
- [ ] Encoding categorical data (Target)
- [x] Column Transformer (imputation + encoding in one step) — [`notebooks/column-transformer.ipynb`](notebooks/column-transformer.ipynb)
- [ ] Outlier detection and treatment
- [ ] Feature selection
- [ ] Train/test split & cross-validation

### 2. Supervised Learning: Regression

- [ ] Simple & multiple linear regression
- [ ] Polynomial regression
- [ ] Regularisation (Ridge, Lasso, ElasticNet)
- [ ] Regression metrics (MAE, MSE, RMSE, R²)

### 3. Supervised Learning: Classification

- [ ] Logistic regression
- [ ] K-Nearest Neighbours
- [ ] Naive Bayes
- [ ] Support Vector Machines
- [ ] Decision trees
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

- [ ] Hyperparameter tuning (Grid, Random, Bayesian search)
- [ ] Bias-variance trade-off
- [x] End-to-end workflow without a pipeline (impute, encode, train a decision tree, export with pickle) — [`notebooks/without-pipeline.ipynb`](notebooks/without-pipeline.ipynb)
- [ ] Pipelines with scikit-learn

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
- [ ] Model serving
- [ ] ML pipelines

### 10. Projects

- [ ] End-to-end capstone projects

## Notebook Conventions

- One concept per notebook, named in `kebab-case` (e.g. `z-score-standardisation.ipynb`)
- Each notebook follows: **Concept → Data loading → Implementation → Visualisation → Takeaways**
- Download datasets with `kagglehub` so results are reproducible

### Shared helpers (`src/ml`)

The repeated steps live in the `ml` package, which `uv sync` installs into `.venv`, so notebooks can `from ml import ...`.

| Module | Helpers |
| --- | --- |
| `ml.data` | `download_dataset(handle, name)` downloads into `datasets/<name>` (skips if present); `load_csv(name, file)` |
| `ml.preprocessing` | `split_features_target(df, target, features=None)` takes columns by name or position (e.g. `target=-1, features=slice(0, 2)`); `scale(scaler, x_train, x_test)` fits on train only and returns DataFrames; `compare_stats(before, after)` |
| `ml.plots` | `plot_scatter_comparison(...)` and `plot_kde_comparison(...)` for before/after charts |

Notebooks load the extension `%autoreload 2`, so edits to `src/ml` are picked up without restarting the kernel.

## Resources

- [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [Hands-On Machine Learning (Aurélien Géron)](https://github.com/ageron/handson-ml3)
- [Kaggle Learn](https://www.kaggle.com/learn)
- [StatQuest (YouTube)](https://www.youtube.com/@statquest)
