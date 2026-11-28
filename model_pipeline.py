import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os

# Setup paths
DATA_DIR = r"data"
DATA_PATH = os.path.join(DATA_DIR, "heart_disease.csv")

def create_synthetic_data():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    # Create 1000 records
    np.random.seed(42)
    data = {
        'age': np.random.randint(30, 80, 1000),
        'chol': np.random.randint(150, 400, 1000),
        'thalach': np.random.randint(70, 200, 1000),
        'sex': np.random.randint(0, 2, 1000),
        'target': np.random.randint(0, 2, 1000)
    }
    df = pd.DataFrame(data)
    df.to_csv(DATA_PATH, index=False)
    print(f"Created synthetic dataset at {DATA_PATH}")

def run_pipeline():
    if not os.path.exists(DATA_PATH):
        print("Dataset not found, creating synthetic data for demonstration...")
        create_synthetic_data()

    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    
    # 1. Preprocessing
    df = df.drop_duplicates()
    X = df.drop('target', axis=1)
    y = df['target']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # 2. Model Development
    models = {
        "Logistic Regression": LogisticRegression(),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC()
    }
    
    # 3. Model Evaluation
    print("Training and evaluating models...")
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            "Accuracy": f"{accuracy_score(y_test, y_pred):.4f}",
            "F1": f"{f1_score(y_test, y_pred):.4f}"
        }
        
    print("\nResults:")
    for name, metrics in results.items():
        print(f"{name}: {metrics}")

if __name__ == "__main__":
    run_pipeline()
