# Iris Flower Classification using K-Nearest Neighbors (KNN) and Logistic Regression

## 1. Project Overview

This project implements Machine Learning classification models to identify Iris flowers into three species: Setosa, Versicolor and Virginica.

The project initially uses the K-Nearest Neighbors (KNN) algorithm, which predicts the species of a flower by examining the most similar examples in the training dataset.

It was later extended to explore different values of K, feature scaling, model evaluation metrics and Logistic Regression.

The objective is to understand the complete Machine Learning workflow, from loading and exploring data to training, evaluating and comparing classification models.

## 2. Dataset

The Iris dataset contains 150 flower samples belonging to three species.

**Features (Input variables):**
- Sepal length
- Sepal width
- Petal length
- Petal width

**Target (Output variable):**
- Species (Setosa, Versicolor or Virginica)

## 3. Technologies and Libraries Used

- **Python:** Programming language used for implementation.
- **NumPy:** Used for numerical operations and array manipulation.
- **Pandas:** Used for loading, exploring and handling the dataset.
- **Matplotlib:** Used for data visualisation through scatter plots and bar charts.
- **Seaborn:** Used for visualising the confusion matrix.
- **Scikit-learn:** Used for data splitting, preprocessing, model creation, training, prediction and evaluation.

## 4. Implementation and Commands Explained

### A. Importing Libraries

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
```

These imports provide the tools required for data manipulation, visualisation and Machine Learning.

### B. Loading the Dataset

```python
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
df = pd.read_csv(url)
```

- `pd.read_csv()` loads the dataset from a CSV file.
- `df` stores the dataset as a Pandas DataFrame.

### C. Exploring the Dataset

```python
df.head()
df.shape
df.info()
df.describe()
df.isnull().sum()
```

- `head()` displays the first five rows.
- `shape` returns the number of rows and columns.
- `info()` displays column names, data types and non-null values.
- `describe()` provides statistical summaries.
- `isnull().sum()` checks for missing values in each column.

We also used filtering and grouping operations to explore the dataset and understand the distribution of flower species.

### D. Visualising the Data

```python
plt.scatter(df["sepal_length"], df["petal_length"])
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.title("Sepal Length vs Petal Length")
plt.show()
```

A scatter plot was used to visualise the relationship between sepal length and petal length.

We also used a bar chart to compare average petal lengths across the three species.

### E. Separating Features and Target

```python
X = df.drop("species", axis=1)
y = df["species"]
```

- `X` contains the four input features (flower measurements).
- `y` contains the target variable (actual flower species).
- `drop("species", axis=1)` removes the species column from the input features. Here, `axis=1` indicates a column operation.

### F. Splitting the Dataset

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

The dataset was divided into training and testing sets.

- `X_train`: Input features used for training.
- `X_test`: Input features used for testing.
- `y_train`: Actual species labels used during training.
- `y_test`: Actual species labels reserved for evaluation.
- `test_size=0.2`: Allocates 20% of the dataset for testing and 80% for training.
- `random_state=42`: Ensures reproducibility of the random split.

This resulted in 120 training samples and 30 testing samples.

### G. Creating the KNN Model

```python
model = KNeighborsClassifier(n_neighbors=3)
```

- `KNeighborsClassifier()` creates a K-Nearest Neighbors classification model.
- `n_neighbors=3` specifies that the model considers the three nearest training examples when predicting the class of a new sample.

KNN uses majority voting among these neighbours to determine the predicted class.

### H. Training the Model

```python
model.fit(X_train, y_train)
```

The `fit()` method trains the model using the training data.

It receives the flower measurements (`X_train`) and their corresponding species labels (`y_train`).

In KNN, the training examples are stored so that the algorithm can find the nearest neighbours during prediction.

### I. Making Predictions

```python
y_pred = model.predict(X_test)
```

The `predict()` method uses the trained model to predict the species of the 30 test flowers.

- `X_test` contains the measurements of the test flowers.
- `y_pred` stores the predicted species for these flowers.

### J. Evaluating Model Performance

```python
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
```

The `accuracy_score()` function compares the predicted labels (`y_pred`) with the actual labels (`y_test`).

Accuracy is calculated as:

\[
Accuracy = \frac{\text{Correct Predictions}}{\text{Total Predictions}}
\]

## 5. Model Performance – Initial KNN Model

| Parameter | Result |
|---|---|
| Algorithm | K-Nearest Neighbors |
| Number of Neighbours (K) | 3 |
| Total Samples | 150 |
| Training Samples | 120 |
| Testing Samples | 30 |
| Test Accuracy | 100% |

The model correctly classified all 30 test samples in this experiment.

## 6. Experimenting with Different Values of K

After implementing the initial KNN model, we experimented with different values of K to understand how the number of neighbours affects classification performance.

The values tested were:

- K = 1
- K = 3
- K = 5
- K = 7

```python
results = []

for k in [1, 3, 5, 7]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    results.append((k, accuracy))

print(results)
```

**Observations:**

- K = 1 considers only the nearest neighbour.
- Increasing K makes predictions depend on more neighbouring samples.
- A very small K can make a model sensitive to individual training examples.
- A larger K can produce smoother decision boundaries, but excessively large values may lead to underfitting.

This experiment helped demonstrate the importance of selecting an appropriate value of K instead of assuming that one value will always perform best.

## 7. Model Evaluation Using Multiple Metrics

Accuracy alone does not always provide a complete understanding of a classification model's performance.

We therefore explored additional evaluation metrics: Precision, Recall and F1-score.

### A. Confusion Matrix

```python
from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=model.classes_,
            yticklabels=model.classes_)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
```

A confusion matrix compares actual classifications with predicted classifications.

- Rows represent actual classes.
- Columns represent predicted classes.
- Diagonal values represent correct predictions.
- Off-diagonal values represent incorrect predictions.

It helps identify which classes the model is confusing with one another.

### B. Accuracy

Accuracy measures the proportion of total predictions that are correct.

\[
Accuracy = \frac{TP+TN}{TP+TN+FP+FN}
\]

### C. Precision

Precision measures how many of the samples predicted as a particular class actually belong to that class.

\[
Precision = \frac{TP}{TP+FP}
\]

A high precision indicates fewer false positive predictions.

### D. Recall

Recall measures how many of the actual samples belonging to a particular class were correctly identified.

\[
Recall = \frac{TP}{TP+FN}
\]

A high recall indicates fewer actual instances being missed.

### E. F1-score

F1-score is the harmonic mean of Precision and Recall.

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision+Recall}
\]

It provides a combined measure of precision and recall.

### Implementing the Metrics

```python
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average="weighted"))
print("Recall:", recall_score(y_test, y_pred, average="weighted"))
print("F1 Score:", f1_score(y_test, y_pred, average="weighted"))
```

Since the Iris dataset contains three classes, we used `average="weighted"`.

This calculates the metrics for individual classes and combines them while accounting for the number of actual samples in each class.

## 8. Feature Scaling Using StandardScaler

We explored feature scaling to understand how differences in feature ranges can affect Machine Learning algorithms.

For example, sepal length and petal width have different numerical ranges. Since KNN relies on distance calculations, features with larger numerical ranges can have a greater influence on the calculated distance.

### A. Implementing StandardScaler

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

`StandardScaler` standardizes features by subtracting the mean and dividing by the standard deviation.

The formula is:

\[
z = \frac{x-\mu}{\sigma}
\]

Where:

- `x` = Original feature value.
- `μ` = Mean of the feature.
- `σ` = Standard deviation of the feature.
- `z` = Standardized value.

After standardization, each feature in the training data has approximately:
- Mean = 0
- Standard deviation = 1

### B. Understanding fit_transform() and transform()

- `fit_transform()` calculates the mean and standard deviation from the training data and applies scaling.
- `transform()` applies the same scaling parameters to the test data.

We do not fit the scaler separately on the test data because this would introduce data leakage.

Data leakage occurs when information from the test set influences the training or preprocessing process, potentially making evaluation results misleading.

### C. Comparing Scaled and Unscaled KNN

We compared KNN performance using both original and standardized features.

```python
print("UNSCALED DATA")

for k in [1, 3, 5, 7]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("K =", k, "Accuracy =", accuracy_score(y_test, y_pred))


print("\nSCALED DATA")

for k in [1, 3, 5, 7]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)

    y_pred_scaled = model.predict(X_test_scaled)

    print("K =", k, "Accuracy =", accuracy_score(y_test, y_pred_scaled))
```

**Experimental Results:**

| K | Unscaled Data | Scaled Data |
|---|---:|---:|
| 1 | 100% | 100% |
| 3 | 100% | 100% |
| 5 | 100% | 100% |
| 7 | 96.67% | 100% |

**Observation:**

Feature scaling improved the test accuracy for K = 7 in this experiment.

The experiment demonstrated why scaling is particularly important for distance-based algorithms such as KNN.

## 9. Understanding Overfitting and Underfitting

We explored how model complexity affects the ability of a Machine Learning model to generalize to unseen data.

### A. Overfitting

Overfitting occurs when a model learns the training data too closely, including noise or unnecessary patterns.

Typical indication:
- Very high training accuracy.
- Significantly lower testing accuracy.

Such a model may perform well on familiar data but struggle with new observations.

### B. Underfitting

Underfitting occurs when a model is too simple to learn the underlying patterns in the dataset.

Typical indication:
- Low training accuracy.
- Low testing accuracy.

### C. Good Fit

A well-performing model generally achieves high training and testing accuracy, with a relatively small difference between the two.

### D. Regularization

Regularization is a technique used to control model complexity and reduce overfitting.

It discourages unnecessarily large model weights, helping the model generalize better to unseen data.

## 10. Logistic Regression

After exploring KNN, we implemented another supervised classification algorithm: Logistic Regression.

Despite its name, Logistic Regression is commonly used for classification problems.

Unlike KNN, which makes predictions based on nearby training examples, Logistic Regression learns weights associated with input features.

### A. How Logistic Regression Works

Logistic Regression first calculates a linear score:

\[
z = w_1x_1+w_2x_2+\cdots+w_nx_n+b
\]

Where:
- `x` represents input features.
- `w` represents learned weights.
- `b` represents the bias.
- `z` is the calculated score.

The score is then passed through the sigmoid function in binary classification:

\[
\sigma(z)=\frac{1}{1+e^{-z}}
\]

The sigmoid function converts the score into a value between 0 and 1, which can be interpreted as an estimated probability for the positive class.

For multiclass classification, Logistic Regression can estimate probabilities for each possible class.

### B. Implementing Logistic Regression

```python
from sklearn.linear_model import LogisticRegression

model_lr = LogisticRegression(max_iter=200)

model_lr.fit(X_train_scaled, y_train)

y_pred_lr = model_lr.predict(X_test_scaled)
```

- `LogisticRegression()` creates the classification model.
- `max_iter=200` specifies the maximum number of iterations allowed for optimization.
- `fit()` trains the model using scaled training data.
- `predict()` generates predictions for the test data.

### C. Evaluating Logistic Regression

```python
print("Accuracy:", accuracy_score(y_test, y_pred_lr))

print("Precision:", precision_score(
    y_test, y_pred_lr, average="weighted"))

print("Recall:", recall_score(
    y_test, y_pred_lr, average="weighted"))

print("F1 Score:", f1_score(
    y_test, y_pred_lr, average="weighted"))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_lr))
```

**Observed Results in the experiment:**

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 100% |
| Precision (weighted) | 100% |
| Recall (weighted) | 100% |
| F1-score (weighted) | 100% |

The confusion matrix was:

```text
[[10  0  0]
 [ 0  9  0]
 [ 0  0 11]]
```

All 30 test samples were correctly classified in this experiment.

These results apply to the particular train-test split used and do not guarantee perfect performance on other datasets.

## 11. Probability Predictions Using predict_proba()

In addition to predicting the final flower species, we explored how Logistic Regression estimates the probability of each possible class.

```python
probabilities = model_lr.predict_proba(X_test_scaled)

print(probabilities[:5])
```

The `predict_proba()` method returns a two-dimensional probability matrix.

For the Iris dataset:

- Each row represents one test flower.
- Each column represents the estimated probability of one species.

The column order can be checked using:

```python
print(model_lr.classes_)
```

The columns correspond to:
1. Setosa
2. Versicolor
3. Virginica

For example, a probability row such as:

```text
[0.0115, 0.8760, 0.1126]
```

represents approximately:

| Species | Estimated Probability |
|---|---:|
| Setosa | 1.15% |
| Versicolor | 87.60% |
| Virginica | 11.26% |

Since Versicolor has the highest estimated probability, the model predicts that the flower belongs to the Versicolor class.

We also learned that:

- `predict()` returns the final predicted class.
- `predict_proba()` returns the estimated probability for every possible class.
- For multiclass classification, the class with the highest estimated probability is selected.

These probabilities represent model estimates and are not guarantees of correctness.

## 12. Comparing KNN and Logistic Regression

Both algorithms are supervised Machine Learning classification algorithms, but they approach prediction differently.

| Aspect | KNN | Logistic Regression |
|---|---|---|
| Working principle | Uses nearest neighbours | Learns weights and bias |
| Learning approach | Instance-based | Model-based |
| Prediction | Majority voting | Highest estimated class probability |
| Distance calculation | Required | Not required |
| Feature scaling | Important | Often beneficial |
| Main concept | Similarity between observations | Relationship between features and class probabilities |

This comparison helped us understand that different classification algorithms can solve the same problem using different approaches.

## 13. Key Learnings

Through this project, I gained practical experience in:

- Loading and exploring datasets using Pandas.
- Understanding features and target variables.
- Splitting data into training and testing sets.
- Understanding the working principle of KNN.
- Experimenting with different values of K.
- Understanding the effect of feature scaling on distance-based algorithms.
- Implementing StandardScaler and understanding data leakage.
- Evaluating classification models using accuracy, precision, recall and F1-score.
- Visualising model performance using confusion matrices.
- Understanding overfitting, underfitting and regularization.
- Implementing Logistic Regression.
- Understanding the sigmoid function, weights, bias and gradient descent at a conceptual level.
- Generating class probabilities using `predict_proba()`.
- Understanding the difference between instance-based and model-based classification algorithms.

## 14. Future Improvements

- Explore additional classification algorithms such as Decision Trees and Random Forests.
- Experiment with hyperparameter tuning.
- Study cross-validation for more reliable evaluation.
- Investigate model generalization on different datasets.
- Compare the performance and limitations of different classification models.
- Explore more advanced Machine Learning concepts and applications.

---

**Project:** Iris Flower Classification  
**Domain:** Machine Learning  
**Language:** Python  
**Algorithms Implemented:** K-Nearest Neighbors and Logistic Regression  
**Project Status:** Ongoing – Exploring and Comparing Classification Algorithms
