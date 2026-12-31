# Stage 3 · Exploratory data analysis

← [Stage 2 · The ML workflow](./02-ml-workflow.md) · [Roadmap](../BASICS.md) · Next: [Stage 4 · Feature engineering](./04-feature-engineering.md) →

EDA (Exploratory Data Analysis) is the step where you examine a dataset before modelling, to understand its structure, quality and patterns.

---

## 1. Kinds of analysis

| Kind | Goal | Techniques |
| --- | --- | --- |
| Univariate, numerical | Distribution, centre, spread, outliers | Mean, median, std, skewness, kurtosis; histogram, KDE, box plot |
| Univariate, categorical | Frequencies | Counts, percentages; bar chart, pie chart |
| Bivariate, numerical vs numerical | Relationship between a pair, especially feature and target | Scatter plot, correlation (Pearson, Spearman) |
| Bivariate, numerical vs categorical | | Box or violin plot by group, group-wise mean, t-test / ANOVA |
| Bivariate, categorical vs categorical | | Cross-tab, stacked bar chart, chi-square test |
| Multivariate | Interactions and combined effects | Pair plots, correlation heatmaps, scatter plots coloured by target (for example `iq` vs `cgpa` coloured by `placement`), PCA or t-SNE, multicollinearity checks (VIF) |

---

## To learn

- MCAR vs MAR vs MNAR: why values are missing decides how to treat them in [Stage 4](./04-feature-engineering.md#1-missing-value-imputation).
