import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ===============================
# 1. Load dataset
# ===============================
dataset = pd.read_csv(r"C:\Users\ARUN KUMAR SAHU\Desktop\logit classification.csv")

# Independent & Dependent variables
x = dataset.iloc[:, [2, 3]].values
y = dataset.iloc[:, -1].values

# ===============================
# 2. Train-test split
# ===============================
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.20, random_state=0
)

# ===============================
# 3. Feature scaling
# ===============================
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

# ===============================
# 4. Logistic Regression Model
# ===============================
from sklearn.linear_model import LogisticRegression
classifier = LogisticRegression()
classifier.fit(x_train, y_train)

# ===============================
# 5. Predictions
# ===============================
y_pred = classifier.predict(x_test)

# ===============================
# 6. Evaluation
# ===============================
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

ac = accuracy_score(y_test, y_pred)
print("Accuracy:", ac)

cr = classification_report(y_test, y_pred)
print("Classification Report:\n", cr)

bias = classifier.score(x_train, y_train)
variance = classifier.score(x_test, y_test)
print("Bias (Train Accuracy):", bias)
print("Variance (Test Accuracy):", variance)

# ===============================
# 7. Visualization – Training set
# ===============================
from matplotlib.colors import ListedColormap

x_set, y_set = x_train, y_train
x1, x2 = np.meshgrid(
    np.arange(x_set[:, 0].min() - 1, x_set[:, 0].max() + 1, 0.01),
    np.arange(x_set[:, 1].min() - 1, x_set[:, 1].max() + 1, 0.01)
)

plt.contourf(
    x1, x2,
    classifier.predict(np.array([x1.ravel(), x2.ravel()]).T).reshape(x1.shape),
    alpha=0.75, cmap=ListedColormap(('red', 'green'))
)

plt.scatter(
    x_set[y_set == 0, 0], x_set[y_set == 0, 1],
    c='red', label=0
)
plt.scatter(
    x_set[y_set == 1, 0], x_set[y_set == 1, 1],
    c='green', label=1
)

plt.title('Logistic Regression (Training set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()

# ===============================
# 8. Visualization – Test set
# ===============================
x_set, y_set = x_test, y_test
x1, x2 = np.meshgrid(
    np.arange(x_set[:, 0].min() - 1, x_set[:, 0].max() + 1, 0.01),
    np.arange(x_set[:, 1].min() - 1, x_set[:, 1].max() + 1, 0.01)
)

plt.contourf(
    x1, x2,
    classifier.predict(np.array([x1.ravel(), x2.ravel()]).T).reshape(x1.shape),
    alpha=0.75, cmap=ListedColormap(('red', 'green'))
)

plt.scatter(
    x_set[y_set == 0, 0], x_set[y_set == 0, 1],
    c='red', label=0
)
plt.scatter(
    x_set[y_set == 1, 0], x_set[y_set == 1, 1],
    c='green', label=1
)

plt.title('Logistic Regression (Test set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()

# ===============================
# 9. FUTURE PREDICTION (FIXED)
# ===============================
dataset1 = pd.read_csv(r"C:\Users\ARUN KUMAR SAHU\Desktop\Future prediction1.csv")

d2 = dataset1.copy()

dataset1 = dataset1.iloc[:, [2, 3]].values
dataset1 = sc.transform(dataset1)

d2['y_pred1'] = classifier.predict(dataset1)

d2.to_csv('final1.csv', index=False)
print("Future prediction saved as final1.csv")

# ===============================
# 10. ROC & AUC Curve
# ===============================
from sklearn.metrics import roc_auc_score, roc_curve

y_pred_prob = classifier.predict_proba(x_test)[:, 1]

auc_score = roc_auc_score(y_test, y_pred_prob)
print("AUC Score:", auc_score)

fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'AUC = {auc_score:.2f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid()
plt.show()
