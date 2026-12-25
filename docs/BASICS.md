# Machine Learning

# Basics

ML is field of study which enables machines the ability to learn without being explicitly programmed.

## Supervised:

If u have both input and output, based on which want to do prediction, its called supervised

- Regression: If the returned output is numerical its called Regression. Ex: IQ, CGPA are inputs, return/prediction of package which is numerical
- Classification:
    - If its not numerical then its classification. For the same above example predicting if student will be placed.
    - Classification predicts categories which are small in no, meaning small set of output possibilities

## UnSupervised:

If u have only input then its un-supervised. Find some patterns or interesting in un-labelled data

- Clustering:
    - Groups similar data point together to discover distinct segments or clusters
    - Consider the same example, there is no output column like package/placement, the 2 inputs can be put in a chart. It can be grouped/clustered together and add labels to it. This will make it suitable for supervised learning. This can work on n-dimensions.
    - Realtime Use cases:
        - Google news: is an realtime example of grouping or clustering news
        - DNA microarray
- Dimensionality reduction/Feature extraction.:
    - Simplifies data by reducing no if input features and irrelevant features
    - If the no of inputs/dimension are bigger, this helps to reduce it. There might be multiple reasons like adding new dimensions might not improve predictability and all. Ex: No of rooms, No of washrooms are the columns can be reduced to SquareFeet.  One of the algo is PCA. This also helps in visualisation to draw 3D graphs.
- Anamoly detection: Find unusual data points
- Association Rule learning: https://tdwi.org/articles/2016/11/15/beer-and-diapers-impossible-correlation.aspx
- Semi-Supervised

## **Reinforcement learning**

In reinforcement learning, an agent (the learner) learns to take actions in an environment to maximize a reward signal. It’s a unique type of learning, characterized by continuous interaction. For example, a self-driving car is learning to navigate city streets. It decides when to accelerate, brake, or turn, while the environment, including traffic, pedestrians, and road conditions, responds. The car receives rewards for staying safe, following traffic rules, and reaching its destination efficiently. Over time, it learns which actions lead to the best outcomes.

## Learning Types

- Batch/Offline: One time train with full data set, majorly ran in local machines
- Online: Incremental training, useful for
    - Where there is  concept drift?
    - Cost effective
    - Fast solution
    - Popular libraries
        - River: https://github.com/online-ml/river
        - Vowpal wabbit: https://vowpalwabbit.org/

## How ML learn

- Memorizing/Instance based learning: There is no actual learning in here. Instead it has the data provided, will wait for new data point. Once provided will predict based on k-nearest(KNN) algos as an example.
    - Prepare data required
    - Do not train at start instead waits till query, still no training
    - No model as there is no training
    - No generalisation before scoring, until query is received
    - Predict unseen scoring only through using training data only
    - Cannot remove training data as based on this only new queries are answered.
    - May not have explicit model form
    - Storage is more as training data needs to stored
    - Called as lazy learners.
- Generalising/Model based learning: Tries to find mathematical relationship between input an output based on that it will classify new data points.
    - Prepare data required
    - Train model data to estimate parameters or discover patterns like math equation
    - Stores the model in suitable form.
    - Generalise the rules before data
    - Predict unseen scoring instance using model and not using training data.
    - Can discard training data once model is training. This makes sense as math equation are derived so no training data required.
    - Required known model form
    - Requires less storage because training data can be removed
- Challenges in ML
    - Data Collection
    - Insufficient data or labelled data: 2 models, one with bigger data set most of the time wins
    - Non Representative data: Ex: If data is not diversive/sampling might give wrong prediction using linear regression.
    - Poor quality data
    - Irrelevant features
    - Overfitting
    - Underfitting
    - Software integration
    - Offline learning/Deployment
    - Cost

## Cost Functions:

- Also called as loss function, which is math function used in ML to quantify the error produced by the ML Model.
- Types:
    - MAE(Mean Absolute Error):
    - MSE(Mean Squared Error):
    - RMSE(Root mean squared error):
    - R2 score
    - Adjusted R2 score

## MLDLC

- Frame the problem
- Gathering Data
- Data pre-processing
- Exploring Data analysis
- Feature Engineering,
- Model Training, evaluation
- Deployment
- Testing
- Optimise

### Machine Learning Pipeline

To understand why we need a pipeline, imagine we are building a recommendation system like Netflix. We cannot simply tell the AI to recommend movies. We need a systematic flow:

1. **Data:** We first need to gather millions of logs of what users watched.
2. **Processing:** We must clean that data (removing testing accounts or corrupted logs).
3. **Training:** Only then does the model learn patterns (e.g., People who watch *Inception* also watch *Interstellar*).
4. **Deployment:** Finally, we have to deliver those predictions to the user’s TV screen in real-time.

If any step in this chain fails, e.g, if the data is dirty or the deployment is slow, the entire system fails, regardless of how sophisticated the model is. Let’s break down this standard pipeline, step-by-step.

[](data:image/svg+xml,%3csvg%20xmlns=%27http://www.w3.org/2000/svg%27%20version=%271.1%27%20width=%27905%27%20height=%27331%27/%3e)

### Feature Engineering

Feature engineering is the process of using domain knowledge to extract features from raw data. These features can be used to improve the performance of machine learning algos.

- Feature transformation:
    - Missing Value Imputation:
        - Remove missing values if missing data is very less
        - Fill the missing data if missing data is significant which can affect the training
    - Handling Categorical Features:
        - As Classified/Categorical data is not numerical, data needs to be converted to numerical for sci-kit library to work.
        - One-Hot encoding is one of the techniques.
    - Outlier Detection:
        - Remove outlier dat for few algos which be more impacted if there are outliers.
    - Feature scaling:
        - To scale each features for easy comparision or traceability while using gradient descent. Ex: House cost prediction, sq. feet and no of bedrooms are 2 features. sq. feet ranges from 600 to 2000 meanwhile no of bedrooms from 1 to 5, as the ranging is very different, scaling makes it more easily navigable
        - Divide by max value of the range. 600/2000 = 0.3, so range is reduced to 0.3 to 1, meanwhile 1/5=0.2, range is now 02 to 1
        - mean normalisation
        - z-score normalisation
        - Try to make sure after scaling range between -1 to +1
- Feature Construction: Construct new features from existing for better results and optimisation
    - Feature splitting
    - Feature Grouping
- Feature Selection: Pick important features instead of all to optimise ML training
- Feature Extraction: programmatically extract new features from existing
    - PCA

#### Feature Scaling

Types of feature scaling

- Standardisation/Z-score normalisation:
    
    $$\boxed{Z = \frac{X - \mu}{\sigma}}$$

    $$x'_{i} = \frac{x_{i} - \bar{x}}{\sigma}$$

    💡 **Where:**
    
    - $Z$ — **Z-score (Standard score):** How many standard deviations a data point is from the mean.
    - $X$ — **Observed value:** The specific raw data point you are evaluating.
    - $\mu$ — **Population mean:** The average of all values in the dataset.
    - $\sigma$ — **Population standard deviation:** A measure of how spread out the data is from the mean.
    
    - Algos which need standardisation
        - K-Means
        - K Nearest Neighbour
        - Principal Component Analysis(PCA)
        - Artificial Neural Network
        - gradient Descent
- Normalisation:
    - MinMax Scalar
    - Robust Scalar

## Exploratory Data Analysis

EDA stands for **Exploratory Data Analysis**. It is the step where you examine a dataset before modeling, to understand its structure, quality, and patterns.

- Univariate: Understand a single column's distribution, center, spread, and outliers.
    - Numerical: Mean, median, std, skewness, kurtosis; histogram, KDE, box plot
    - Categorical: Frequency counts, percentages; bar chart, pie chart
- BiVariate: find relationships between a pair of variables, especially a feature and the target.
    - Numerical Vs Numerical: Scatter plot, correlation (Pearson, Spearman)
    - Numerical Vs Categorical: Box or violin plot by group, group-wise mean, t-test/ANOVA
    - Categorical Vs Categorical: Cross-tab, stacked bar chart, chi-square test
- Mulit-Variate: understand interactions and combined effects
    - Pair plots, correlation heatmaps
    - Scatter plots colored by the target, such as `iq` vs `cgpa` with color by `placement`
    - PCA or t-SNE for visualization
    - Multicollinearity checks (VIF)
- 

# Tensor

- Container data structure used to store numbers.
    - 0D Tensor/Scalar:  A single number with magnitude only and no direction or axes. Ex: 64 or 3.14
    - 1D Tensor/Vector: An ordered array of numbers arranged along a single axis. Ex: [1,2,3]
    - 2D Tensor/Matrix: A rectangular grid of numbers arranged in rows and columns (two axes). Ex: [[1,2,3], [4,5,6]]
    - No of dimensions = Rank = Axis
    - Shape = no of items in row or column. Ex: 3*3 matrix is 3*3
    - Size = No of items. Ex: 3*3 = 9

# Terminolgy

- Training Set: Data used to train the model

# TODOS:

- List instance vs model based algos.
- Explore/Research on Real time ML for B2B and B2C
- Tensors
- Statistics
    - Confidence interval
    - Probability denstiy function(PDF)
- Algos:
    - Linear Regression:
    - Logistic Regression: Sigmoid function
- Cost functions
- Gradient Descent
- Learning rate
- Vectorisation
- Decision Boundary

# Links

- https://research.google/pubs/machine-learning-the-high-interest-credit-card-of-technical-debt/