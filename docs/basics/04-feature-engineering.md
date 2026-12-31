# Stage 4 · Feature engineering

← [Stage 3 · Exploratory data analysis](./03-eda.md) · [Roadmap](../BASICS.md) · Next: [Stage 5 · First models](./05-first-models.md) →

Feature engineering uses domain knowledge to turn raw data into features that help ML algorithms perform better.

> **Golden rule:** split the data into train and test sets *before* any of these steps, and fit every transformer on the training set only. Otherwise information from the test set leaks into training (see [A2 · Common pitfalls](../reading/A2-common-pitfalls.md)).

| Area | Purpose | Practice |
| --- | --- | --- |
| [1. Missing value imputation](#1-missing-value-imputation) | Fill or drop empty values | [02](../reading/02-missing-values.md), [03](../reading/03-missing-values-categorical-and-random.md), [04](../reading/04-missing-values-indicator-and-knn.md) |
| [2. Encoding categorical data](#2-encoding-categorical-data) | Convert categories to numbers | [05](../reading/05-categorical-encoding.md), [06](../reading/06-numerical-transformations.md) |
| [3. Outlier detection and treatment](#3-outlier-detection-and-treatment) | Handle extreme values | [11](../reading/11-outlier-detection.md) |
| [4. Feature scaling](#4-feature-scaling) | Put features on a comparable range | [01](../reading/01-feature-scaling.md) |
| [5. Mathematical transformations](#5-mathematical-transformations) | Make distributions closer to normal | [06](../reading/06-numerical-transformations.md) |
| [6. Feature construction, selection, extraction](#6-feature-construction-selection-and-extraction) | Create or pick features | [07](../reading/07-special-column-types.md), [08](../reading/08-feature-selection.md) |

To chain these steps into one object, see [09 · Column transformers and pipelines](../reading/09-pipelines.md).

---

## 1. Missing value imputation

Most algorithms cannot train on empty values, so you either drop the rows or fill the gaps.

**Quick guide**

- Very little missing (under about 5%) and missing completely at random (MCAR): [drop the rows](#11-drop-rows-complete-case-analysis).
- More missing, one column at a time: [univariate filling](#12-fill-from-the-same-column-univariate), numerical or categorical.
- Other columns can predict the missing one: [multivariate filling](#13-fill-from-other-columns-multivariate).

### 1.1 Drop rows (complete case analysis)

Also called CCA or list-wise deletion: discard every row where any column is missing, so only rows with every value present are analysed.

| | |
| --- | --- |
| **Assumes** | Data is missing completely at random (MCAR). How to validate this assumption? |
| **Use when** | MCAR, and less than 5% missing in a column (not a hard rule) |
| **Pros** | Easy to implement, no data manipulation. Preserves the distribution if data is MCAR: the reduced data set matches the original |
| **Cons** | Can drop a large share of the data if many values are missing. Dropped rows may be informative if data is not missing at random. In production the model will not know how to handle missing values |

### 1.2 Fill from the same column (univariate)

Use when missing data is significant enough to affect training.

**Numerical columns**

| Method | How | Pros | Cons |
| --- | --- | --- | --- |
| Mean / median | Replace with the mean (normal distribution) or the median (skewed, left or right) | Simple; reliable if under 5% is missing; MCAR | Changes the distribution; brings in outliers; affects covariance/correlation with other columns |
| Arbitrary value | Fill every gap with one value that is easy to spot, for example `-1` for Age. Mainly used for categorical data | Simple; works when not MCAR | Changes the distribution; brings in outliers; affects covariance/correlation |
| End of distribution | Like arbitrary, but the value sits at the end of the distribution (formulas below) | Simple; works when not MCAR | Changes the distribution; brings in outliers; affects covariance/correlation |
| Random sample | Fill with random values picked from the same column | Simple; distribution almost unchanged; suits linear models; works for numerical and categorical; outliers almost unchanged | Poor fit for tree-based algorithms; affects covariance/correlation; needs more memory (keeps the train data) |
| Missing indicator | Add a new column marking rows where data was missing | — | — |

End-of-distribution values:

- **Normal distribution:**

$$
\boxed{v = \text{mean} + 3\sigma}
$$

- **Skewed distribution** (low end or high end):

$$
\boxed{v = Q_1 - 1.5 \cdot IQR}
\qquad
\boxed{v = Q_3 + 1.5 \cdot IQR}
$$

**Categorical columns**

| Method | How | Use when | Pros | Cons |
| --- | --- | --- | --- | --- |
| Most frequent (mode) | Replace with the most frequent value. Example: a City column with 5 values, use the most frequent | MCAR; the chosen value occurs many times more than the others | Simple | Changes the distribution |
| `Missing` category | Add a new category `Missing` (the categorical version of an arbitrary value) | More than 10% is missing | Simple | Adds randomness to the data |
| Automatic selection | — | — | — | — |

### 1.3 Fill from other columns (multivariate)

Uses the other columns, not only the column with gaps, to estimate each missing value.

- **KNN imputer**
- **Iterative imputer / MICE** (Multivariate Imputation by Chained Equations)
  - **Assumes:** missing at random (MAR).
  - **Process:** step 1, fill the NaN values with the mean of their columns (remaining steps to be written).
  - **Pros:** good accuracy.
  - **Cons:** slow; the training set must be kept in server memory.

---

## 2. Encoding categorical data

Models need numbers, so categories must be converted. The right encoder depends on whether the categories have an order.

### 2.1 Nominal vs ordinal

| | Nominal | Ordinal |
| --- | --- | --- |
| **Definition** | Categories without any natural order | Categories with a meaningful order |
| **Can be ranked** | No | Yes |
| **What the numbers mean** | Category labels only | Category ranks |
| **Distance between values** | Not meaningful | Not necessarily equal or measurable |
| **Examples** | Colours: Red, Blue, Green · City: Delhi, Mumbai, Bengaluru · Blood group: A, B, AB, O · Department: HR, IT, Finance | Size: Small, Medium, Large · Education: High School, Bachelor's, Master's, PhD · Rating: Poor, Average, Good, Excellent · Priority: Low, Medium, High |
| **Encoding** | One-hot encoding | Ordinal encoding |
| **Scikit-learn** | `OneHotEncoder` | `OrdinalEncoder` |
| **Common ML usage** | Classification and categorical features | Classification, ranking, ordered categorical features |

### 2.2 Encoders

- **One-hot encoder:** for nominal input columns.
- **Ordinal encoder:** for ordinal input columns; you provide the order.
- **Label encoder:** like the ordinal encoder, but for the output (target) column.

### 2.3 Numerical to categorical

Some use cases need numbers turned into categories. Example: number of downloads grouped as 100, 1k, 10k, 1M, 10M.

**Discretisation (binning)** splits a continuous column into intervals that span its range. Use it to handle outliers and to improve the spread of values.

| Type | Variant | Effect |
| --- | --- | --- |
| Unsupervised | Equal width (uniform) | Keeps the shape of the distribution |
| Unsupervised | Equal frequency (quantile) | Spreads values evenly across bins |
| Unsupervised | K-means | Bins follow clusters; use when data falls into clusters |
| Supervised | Decision-tree binning | Bins chosen using the target |
| Custom | Your own edges | Domain-driven bins |

**Binarisation:** (to be written)

---

## 3. Outlier detection and treatment

Outliers pull weight-based algorithms off course; tree-based algorithms are not affected much.

### 3.1 Which algorithms care

Treat outliers for:

- Linear regression
- Logistic regression
- Deep learning algorithms
- AdaBoost

### 3.2 Detect

| Distribution | Method | Outlier if |
| --- | --- | --- |
| Normal | z-score (see [standardisation](#41-standardisation-z-score)) | More than 3 standard deviations from the mean |
| Skewed | Inter-quartile range (IQR) | Outside the IQR limits (diagram below) |
| Other | Percentile | Usually below the 1st or above the 99th percentile (for example, treat 2.5%) |

![IQR diagram](../diagrams/IQR.drawio.svg)

### 3.3 Treat

- **Trimming:** drop the outlier rows. Simple, easy to implement.
- **Capping:** cap outliers at a limit. Example: any student above 90 marks is capped at 90. Capping at percentiles is called winsorisation.
- **Treat as missing:** set to NaN and [impute](#1-missing-value-imputation).
- **Discretisation:** put values into [bins](#23-numerical-to-categorical) so outliers land in the end bins.

---

## 4. Feature scaling

Scaling puts features on comparable ranges, so no feature dominates just because of its units, and gradient descent converges smoothly.

Example: in house price prediction, square feet ranges from 600 to 2000 while bedrooms range from 1 to 5. Dividing by each maximum gives 0.3 to 1 for square feet and 0.2 to 1 for bedrooms, which are now comparable. As a rule of thumb, aim for roughly -1 to +1 after scaling.

There are two families: **standardisation** and **normalisation**.

### 4.1 Standardisation (z-score)

$$
\boxed{Z = \frac{X-\mu}{\sigma}}
$$

> **Where:**
>
> - $Z$ is the z-score (standard score): how many standard deviations a data point is from the mean.
> - $X$ is the observed value: the raw data point being evaluated.
> - $\mu$ is the population mean: the average of all values in the data set.
> - $\sigma$ is the population standard deviation: how spread out the data is from the mean.

Needed by:

- K-Means
- K Nearest Neighbour
- Principal Component Analysis (PCA)
- Artificial neural networks
- Gradient descent

### 4.2 Normalisation

Rescales numeric columns to a common scale without distorting the differences in ranges or losing information.

| Variant | Range | Use when |
| --- | --- | --- |
| Min-Max | 0 to 1 | The default normalisation |
| Mean normalisation | -1 to +1 | Rarely used; not in scikit-learn |
| Max absolute | -1 to +1 | Sparse data with many zeros |
| Robust | No fixed range | Many outliers |

**Min-Max**

$$
\boxed{x' = \frac{x - x_{min}}{x_{max} - x_{min}}}
$$

**Mean normalisation**

$$
\boxed{x' = \frac{x - x_{mean}}{x_{max} - x_{min}}}
$$

**Max absolute**

$$
\boxed{x' = \frac{x}{\vert x_{max} \vert}}
$$

**Robust**

$$
\boxed{x' = \frac{x - x_{median}}{IQR}}
$$

$$
\boxed{IQR = Q_3 - Q_1}
$$

> $Q_1$ is the 25th percentile and $Q_3$ the 75th percentile.

### 4.3 Standardisation vs Min-Max normalisation

| | Standardisation | Normalisation (Min-Max) |
| --- | --- | --- |
| **What it does** | Transforms data to mean 0 and standard deviation 1 | Scales data to a fixed range, typically 0 to 1 |
| **Formula** | [4.1](#41-standardisation-z-score) | [4.2 Min-Max](#42-normalisation) |
| **Based on** | Mean and standard deviation | Minimum and maximum |
| **Output range** | No fixed range | Usually [0, 1] |
| **Mean / standard deviation after** | 0 / 1 | Not fixed |
| **Negative values** | Possible | Not possible within [0, 1] for training data |
| **Distribution shape** | Preserved | Preserved |
| **Outlier sensitivity** | Sensitive | Highly sensitive |
| **Example** | [10, 20, 30] → [-1.225, 0, 1.225] | [10, 20, 30] → [0, 0.5, 1] |
| **Best suited for** | Algorithms sensitive to feature variance and scale | Algorithms benefiting from bounded feature values |
| **Common algorithms** | Logistic regression, SVM, PCA, K-Means | KNN, neural networks |
| **Decision tree / random forest** | Generally not required | Generally not required |
| **Main advantage** | Centres features and makes variances comparable | Brings features into a common bounded range |
| **Main disadvantage** | Does not guarantee a fixed range | Extreme values can squeeze most observations into a narrow range |
| **Scikit-learn** | `StandardScaler` | `MinMaxScaler` |

---

## 5. Mathematical transformations

Some models (especially linear and logistic regression) work better when a column is close to a normal distribution. A transform reshapes the column's probability density function (PDF) towards normal.

### 5.1 Check whether a column is normal

- Histogram with a density curve: `sns.histplot(x, kde=True)` (`sns.distplot()` is deprecated)
- Skewness: `series.skew()` in pandas (near 0 means symmetric)
- QQ plot: points on the diagonal mean the column is normal

### 5.2 Function transformers

| Transform | Use for |
| --- | --- |
| Log | Positive, right-skewed data; suits linear and logistic regression. Use `log1p` when there are zeros |
| Reciprocal | Strongly right-skewed, non-zero data |
| Square root | Moderately right-skewed, non-negative data |
| Square | Left-skewed data |
| Custom | Any function of your own |

### 5.3 Power and quantile transformers

- **Box-Cox:** finds the best power for the column; positive values only.
- **Yeo-Johnson:** like Box-Cox, but works with zero and negative values.
- **Quantile transformer:** maps values through their ranks onto a uniform or normal distribution.

---

## 6. Feature construction, selection and extraction

| Technique | What it does | Examples |
| --- | --- | --- |
| Feature construction | Builds new features from existing ones for better results and optimisation | Feature splitting, feature grouping |
| Feature selection | Keeps the important features instead of all, to make training faster and better | — |
| Feature extraction | Derives new, usually fewer, features from existing ones programmatically | PCA |

---

## To learn

- `SimpleImputer`.
- KNN imputer; MICE.
- Transformers: function transform, Box-Cox, Yeo-Johnson.
- QQ plot.
- `fit` vs `fit_transform`: can this be applied on a big data set?
