# Iris Flower Classification using K-Nearest Neighbors (KNN)

## 1. Project Overview

This project implements a Machine Learning classification model to identify Iris flowers into three species: Setosa, Versicolor and Virginica.

The model uses the K-Nearest Neighbors (KNN) algorithm, which predicts the species of a flower by examining the most similar examples in the training dataset.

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
- **Scikit-learn:** Used for data splitting, model creation, training, prediction and evaluation.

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

**Accuracy = Correct Predictions / Total Predictions**

## 5. Model Performance

| Parameter | Result |
|---|---|
| Algorithm | K-Nearest Neighbors |
| Number of Neighbours (K) | 3 |
| Total Samples | 150 |
| Training Samples | 120 |
| Testing Samples | 30 |
| Test Accuracy | 100% |

The model correctly classified all 30 test samples in this experiment.

## 6. Key Learnings

Through this project, I gained practical experience in:

- Loading and exploring datasets using Pandas.
- Understanding features and target variables.
- Splitting data into training and testing sets.
- Understanding the working principle of KNN.
- Training a Machine Learning classification model.
- Making predictions on unseen data.
- Evaluating model performance using accuracy.

## 7. Future Improvements

- Experiment with different values of K.
- Evaluate the model using a confusion matrix.
- Apply feature scaling and study its effect on KNN.
- Compare KNN with other classification algorithms.
- Test model performance on additional unseen data.

---

**Project Status:** Completed - Initial KNN Classification Model
