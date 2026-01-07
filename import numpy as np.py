import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("FinalDataset.csv")

# Features (all except label)
X = df.drop("label", axis=1).values   # Replace "label" with actual column name
y = df["label"].values

# Convert labels from {0,1} → {-1,1}
y = np.where(y == 0, -1, 1)

# Normalize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Hyperparameters
alpha = 0.001   # learning rate
epochs = 1000   # reduce a bit for large dataset
lambda_param = 0.01

# Initialize weights and bias
w = np.zeros(X_train.shape[1])
b = 0

# Training loop
for epoch in range(epochs):
    for i, x_i in enumerate(X_train):
        condition = y_train[i] * (np.dot(x_i, w) + b) >= 1
        if condition:
            w -= alpha * (2 * lambda_param * w)
        else:
            w -= alpha * (2 * lambda_param * w - np.dot(x_i, y_train[i]))
            b -= alpha * y_train[i]

# Prediction function
def predict(X):
    return np.sign(np.dot(X, w) + b)

# Evaluate accuracy
y_pred = predict(X_test)
accuracy = np.mean(y_pred == y_test)
print("Accuracy:", accuracy)

# Plot only if dataset is 2D
if X_train.shape[1] == 2:
    def hyperplane(x, w, b, offset):
        return (-w[0] * x - b + offset) / w[1]

    plt.figure(figsize=(8,6))
    for idx, point in enumerate(X_train):
        plt.scatter(point[0], point[1], c='r' if y_train[idx] == -1 else 'b')

    x0 = np.linspace(-3, 3, 100)
    plt.plot(x0, hyperplane(x0, w, b, 0), 'k--')  # Decision boundary
    plt.plot(x0, hyperplane(x0, w, b, 1), 'g--')  # Margin +
    plt.plot(x0, hyperplane(x0, w, b, -1), 'g--')  # Margin -
    plt.title("SVM from Scratch (Linear)")
    plt.show()
