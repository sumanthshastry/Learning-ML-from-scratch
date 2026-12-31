# Machine Learning Basics

ML is the field of study that gives machines the ability to learn without being explicitly programmed.

This is the learning path. Each stage has a theory page in [`basics/`](./basics/) and only builds on the stages before it. The hands-on scikit-learn notes live in [`reading/`](./reading/README.md), and the notebook checklist is the [Learning Roadmap](../README.md#learning-roadmap) in the root README.

## Stages

| Stage | Theory | Practice (reading notes) | Notebooks | README roadmap |
| --- | --- | --- | --- | --- |
| 0 | [What ML is](./basics/00-what-is-ml.md): types of learning, batch vs online, instance vs model based, terminology | | | |
| 1 | [Prerequisites](./basics/01-prerequisites.md): tensors, statistics | | | |
| 2 | [The ML workflow](./basics/02-ml-workflow.md): life cycle, pipelines, challenges | | | |
| 3 | [Exploratory data analysis](./basics/03-eda.md): univariate, bivariate, multivariate | | | |
| 4 | [Feature engineering](./basics/04-feature-engineering.md): missing values, encoding, outliers, scaling, transformations, construction and selection | [01](./reading/01-feature-scaling.md) to [09](./reading/09-pipelines.md), [11](./reading/11-outlier-detection.md), [A2](./reading/A2-common-pitfalls.md) | [`01-preprocessing/`](../notebooks/01-preprocessing/) | 1 |
| 5 | [First models](./basics/05-first-models.md): cost functions, linear and logistic regression, gradient descent | | | 2, 3 |
| 6 | [Evaluating models](./basics/06-evaluation.md): metrics, overfitting, bias-variance, cross-validation | [10](./reading/10-validation-and-tuning.md) | | 2, 3, 6 |
| 7 | [Tuning](./basics/07-tuning.md): grid and random search, tuning pipelines | [09](./reading/09-pipelines.md), [10](./reading/10-validation-and-tuning.md) | [`06-model-tuning/`](../notebooks/06-model-tuning/) | 6 |
| 8 | [More algorithms](./basics/08-more-algorithms.md): KNN, trees, ensembles, SVM, clustering, PCA | | | 3, 4, 5 |
| 9 | [Production](./basics/09-production.md): deployment, drift, technical debt | | | 9 |
| 10 | [Towards deep learning](./basics/10-deep-learning.md): neural networks | | | 7, 8 |

Each stage page ends with a "To learn" list of topics still to be written up.

## General TODOs

- Use correct examples for each notebook in [Learning-ML-from-scratch](https://github.com/sumanthshastry/Learning-ML-from-scratch).
