import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix
import os

# Setup
DATA_DIR = r"data"
DATA_PATH = os.path.join(DATA_DIR, "heart_disease.csv")
if not os.path.exists(DATA_DIR): os.makedirs(DATA_DIR)

# Generate Synthetic Data
np.random.seed(42)
data = {
    'age': np.random.randint(30, 80, 1000),
    'chol': np.random.randint(150, 400, 1000),
    'thalach': np.random.randint(70, 200, 1000),
    'sex': np.random.randint(0, 2, 1000),
    'target': np.random.randint(0, 2, 1000)
}
df = pd.DataFrame(data).drop_duplicates()
df.to_csv(DATA_PATH, index=False)

# Preprocessing
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Models
models = {
    "Logistic Regression": Pipeline([('scaler', StandardScaler()), ('model', LogisticRegression(random_state=42))]),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
    "KNN": Pipeline([('scaler', StandardScaler()), ('model', KNeighborsClassifier())]),
    "SVM": Pipeline([('scaler', StandardScaler()), ('model', SVC())])
}

# Training and Evaluation
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0)
    }

    # Plot Confusion Matrix
    plt.figure(figsize=(5,4))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {name}')
    plt.savefig(f'{name.replace(" ", "_")}_cm.png')
    plt.close()

# Display
results_df = pd.DataFrame(results).T
print("FINAL MODEL COMPARISON")
print(results_df.round(4).to_string())
print("\nConfusion matrices saved as PNG files. Download these for your report screenshots.")
