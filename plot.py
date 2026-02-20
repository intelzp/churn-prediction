import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, log_loss, matthews_corrcoef, balanced_accuracy_score, jaccard_score,
    cohen_kappa_score, roc_curve, precision_recall_curve
)

# Dictionary to store metrics for each model
metrics_dict = {
    "Model": [],
    "Accuracy": [],
    "Balanced Accuracy": [],
    "Precision": [],
    "Recall": [],
    "F1 Score": [],
    "Specificity": [],
    "MCC": [],
    "Jaccard Index": [],
    "Cohen's Kappa": [],
    "ROC AUC": [],
    "Log Loss": []
}

# Function to evaluate a model
def evaluate_model(model, X_test, y_test, model_name):
    # Predict with model
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

    # Compute metrics
    accuracy = accuracy_score(y_test, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    jaccard = jaccard_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)
    mcc = matthews_corrcoef(y_test, y_pred)
    
    if y_prob is not None:
        roc_auc = roc_auc_score(y_test, y_prob)
        logloss = log_loss(y_test, y_prob)
        # Plot ROC curve
        plot_roc_curve(y_test, y_prob, model_name)
        # Plot Precision-Recall curve
        plot_precision_recall_curve(y_test, y_prob, model_name)
    else:
        roc_auc = None
        logloss = None

    # Store metrics in the dictionary
    metrics_dict["Model"].append(model_name)
    metrics_dict["Accuracy"].append(accuracy)
    metrics_dict["Balanced Accuracy"].append(balanced_accuracy)
    metrics_dict["Precision"].append(precision)
    metrics_dict["Recall"].append(recall)
    metrics_dict["F1 Score"].append(f1)
    metrics_dict["Specificity"].append(specificity)
    metrics_dict["MCC"].append(mcc)
    metrics_dict["Jaccard Index"].append(jaccard)
    metrics_dict["Cohen's Kappa"].append(kappa)
    metrics_dict["ROC AUC"].append(roc_auc)
    metrics_dict["Log Loss"].append(logloss)

    # Print metrics
    print(f"\nMetrics for {model_name}:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"Jaccard Index: {jaccard:.4f}")
    print(f"Cohen's Kappa: {kappa:.4f}")
    print(f"MCC: {mcc:.4f}")
    if roc_auc is not None:
        print(f"ROC AUC: {roc_auc:.4f}")
        print(f"Log Loss: {logloss:.4f}")
    
    # Plot Confusion Matrix
    plot_confusion_matrix(cm, model_name)

# Function to plot confusion matrix
def plot_confusion_matrix(cm, model_name):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title(f'Confusion Matrix for {model_name}')
    plt.show()

# Function to plot ROC curve
def plot_roc_curve(y_test, y_prob, model_name):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc_score(y_test, y_prob):.4f})")
    plt.plot([0, 1], [0, 1], 'k--')  # Diagonal
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve for {model_name}')
    plt.legend(loc="lower right")
    plt.show()

# Function to plot Precision-Recall curve
def plot_precision_recall_curve(y_test, y_prob, model_name):
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label="Precision-Recall Curve")
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve for {model_name}')
    plt.legend(loc="lower left")
    plt.show()

# Plot metrics for all models
def plot_metrics():
    df_metrics = pd.DataFrame(metrics_dict)

    # Plot each metric
    plt.figure(figsize=(18, 12))
    
    for i, metric in enumerate(df_metrics.columns[1:], 1):  # Skip the 'Model' column
        plt.subplot(4, 3, i)
        sns.barplot(x="Model", y=metric, data=df_metrics)
        plt.title(metric)
        plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()

# Load the dataset
df = pd.read_csv('churn_prediction_dataset.csv')
X = df.drop(columns=['label'])
y = df['label']

# Load the scaler and scale the features
scaler = joblib.load('scaler.pkl')
X_scaled = scaler.transform(X)

# List of models to evaluate
model_names = ["logistic_regression", "decision_tree", "random_forest", "xgboost", "neural_network", "svm"]

# Split data for testing (using same split logic as during training)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train_scaled, X_test_scaled = scaler.transform(X_train), scaler.transform(X_test)

# Evaluate each model
for model_name in model_names:
    # Load the model
    model = joblib.load(f"{model_name}_churn_model.pkl")
    
    # Use scaled data for specific models
    if model_name in ['logistic_regression', 'neural_network', 'svm']:
        evaluate_model(model, X_test_scaled, y_test, model_name)
    else:
        evaluate_model(model, X_test, y_test, model_name)

# Plot metrics for all models after evaluation
plot_metrics()
