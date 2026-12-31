# Stage 2 · The ML workflow

← [Stage 1 · Prerequisites](./01-prerequisites.md) · [Roadmap](../BASICS.md) · Next: [Stage 3 · Exploratory data analysis](./03-eda.md) →

How an ML project runs from problem to production, and what usually goes wrong.

1. [ML development life cycle](#1-ml-development-life-cycle)
2. [Challenges in ML](#2-challenges-in-ml)

---

## 1. ML development life cycle

MLDLC steps:

1. Frame the problem
2. Gather data
3. Data pre-processing
4. Exploratory data analysis
5. Feature engineering
6. Model training and evaluation
7. Deployment
8. Testing
9. Optimise

### 1.1 Machine learning pipeline

To see why a pipeline is needed, imagine building a recommendation system like Netflix. We cannot simply tell the AI to recommend movies. We need a systematic flow:

1. **Data:** gather millions of logs of what users watched.
2. **Processing:** clean the data (remove test accounts and corrupted logs).
3. **Training:** the model learns patterns (for example, people who watch *Inception* also watch *Interstellar*).
4. **Deployment:** deliver the predictions to the user's TV screen in real time.

If any step fails (dirty data, slow deployment), the whole system fails, however sophisticated the model is.

---

## 2. Challenges in ML

- Data collection
- Insufficient or unlabelled data: of two models, the one with the bigger data set usually wins
- Non-representative data: a non-diverse sample can give wrong predictions, for example with linear regression
- Poor quality data
- Irrelevant features
- Overfitting (see [Stage 6](./06-evaluation.md))
- Underfitting (see [Stage 6](./06-evaluation.md))
- Software integration
- Offline learning and deployment
- Cost
