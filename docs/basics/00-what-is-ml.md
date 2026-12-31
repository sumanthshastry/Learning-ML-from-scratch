# Stage 0 · What ML is

[Roadmap](../BASICS.md) · Next: [Stage 1 · Prerequisites](./01-prerequisites.md) →

ML is the field of study that gives machines the ability to learn without being explicitly programmed.

1. [Types of learning](#1-types-of-learning)
2. [Learning styles and how models learn](#2-learning-styles-and-how-models-learn)
3. [Terminology](#3-terminology)

---

## 1. Types of learning

### 1.1 Supervised

You have both inputs and outputs, and want to predict the output for new inputs.

**Regression**

- The output is numerical. Example: IQ and CGPA are inputs, the predicted package (salary) is a number.

**Classification**

- The output is a category from a small set of possibilities. Same example: predict whether the student will be placed.

### 1.2 Unsupervised

You have only inputs (no labels). The goal is to find patterns in unlabelled data.

- **Clustering**
  - Groups similar data points together to discover distinct segments.
  - Same example without the package/placement column: plot the 2 inputs, group them into clusters and add labels. This makes the data usable for supervised learning. Works in n dimensions.
  - Real-world use cases:
    - Google News groups news stories in real time.
    - DNA microarray analysis.
- **Dimensionality reduction / feature extraction**
  - Simplifies data by reducing the number of input and irrelevant features.
  - Adding more dimensions may not improve predictability. Example: number of rooms and number of washrooms can be reduced to square feet. One algorithm is PCA. It also helps visualisation (for example 3D graphs).
- **Anomaly detection:** find unusual data points.
- **Association rule learning:** [beer and diapers example](https://tdwi.org/articles/2016/11/15/beer-and-diapers-impossible-correlation.aspx).
- **Semi-supervised:** a mix of a few labelled and many unlabelled points.

### 1.3 Reinforcement learning

An agent (the learner) takes actions in an environment to maximise a reward signal. It is characterised by continuous interaction.

Example: a self-driving car decides when to accelerate, brake or turn, while the environment (traffic, pedestrians, road conditions) responds. The car is rewarded for staying safe, following traffic rules and reaching its destination efficiently. Over time it learns which actions lead to the best outcomes.

---

## 2. Learning styles and how models learn

### 2.1 Batch vs online learning

| | Batch / offline | Online |
| --- | --- | --- |
| Training | One time, on the full data set | Incremental |
| Where | Mostly local machines | Useful where there is concept drift |
| Notes | | Cost effective, fast solution |

Online learning libraries: [River](https://github.com/online-ml/river), [Vowpal Wabbit](https://vowpalwabbit.org/).

### 2.2 Instance-based vs model-based learning

| | Instance-based (memorising) | Model-based (generalising) |
| --- | --- | --- |
| Idea | No actual learning: keeps the data and waits for a new point, then predicts from the nearest ones (for example KNN) | Finds a mathematical relationship between input and output and uses it to classify new points |
| Training | None at start; waits for a query | Trains to estimate parameters or discover patterns, like an equation |
| Model | No model, may have no explicit model form | Stores the model in a suitable form; needs a known model form |
| Generalisation | None before a query arrives | Rules are generalised before new data arrives |
| Prediction uses | Training data only | The model, not the training data |
| Training data | Cannot be removed | Can be discarded once the model is trained |
| Storage | More (all training data) | Less |
| Also called | Lazy learners | Eager learners |

---

## 3. Terminology

- **Training set:** data used to train the model.

---

## To learn

- List instance-based vs model-based algorithms.
- Terminology: feature, label (target), sample, validation set, test set.
