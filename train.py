import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib  # Used for saving models

# Load the dataset
df = pd.read_csv('churn_prediction_dataset.csv')

# Split dataset into features (X) and target (y)
X = df.drop(columns=['label'])
y = df['label']

# Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the features (for algorithms like Logistic Regression, SVM, and Neural Networks)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Dictionary to store models and their file names
models = {
    "logistic_regression": LogisticRegression(),
    "decision_tree": DecisionTreeClassifier(),
    "random_forest": RandomForestClassifier(n_estimators=100),
    "xgboost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    "neural_network": MLPClassifier(hidden_layer_sizes=(10, 10), max_iter=300),
    "svm": SVC(kernel='linear', probability=True)  # Adding SVM with linear kernel
}

# Train and evaluate each model, then save the model
for model_name, model in models.items():
    print(f"\nTraining {model_name}...")
    
    # Train the model (use scaled data for algorithms that need it)
    if model_name in ['logistic_regression', 'neural_network', 'svm']:
        model.fit(X_train_scaled, y_train)
    else:
        model.fit(X_train, y_train)
    
    # Predict on the test set
    if model_name in ['logistic_regression', 'neural_network', 'svm']:
        y_pred = model.predict(X_test_scaled)
    else:
        y_pred = model.predict(X_test)
    
    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy for {model_name}: {accuracy:.4f}")
    print(classification_report(y_test, y_pred))
    
    # Save the model to a file
    model_filename = f"{model_name}_churn_model.pkl"
    joblib.dump(model, model_filename)
    print(f"{model_name} saved as {model_filename}")

# Save the scaler (important for algorithms that require scaled data)
scaler_filename = "scaler.pkl"
joblib.dump(scaler, scaler_filename)
print(f"Scaler saved as {scaler_filename}")
