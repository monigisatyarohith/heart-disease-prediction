import os
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from data_preprocessing import load_and_preprocess_data
from feature_engineering import scale_features

def train_and_compare_models():
    """
    Loads, preprocesses, and scales features, then trains 5 different models.
    Evaluates each model using 5-fold cross-validation and prints a comparison.
    
    Returns:
    --------
    results : dict
        Model names mapped to their cross-validation scores.
    best_model_name : str
        The name of the best performing model.
    X_train_scaled, X_test_scaled, y_train, y_test : DataFrames and Series
        The dataset splits ready for evaluation.
    """
    # 1. Load data
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    # 2. Scale features and save the scaler
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test, save_scaler=True)
    
    # 3. Define models
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
        "Support Vector Machine": SVC(random_state=42, probability=True),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42, n_estimators=100)
    }
    
    print("\n--- Model Evaluation (5-Fold Cross-Validation Accuracy) ---")
    results = {}
    
    for name, model in models.items():
        # Perform 5-fold cross-validation
        scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="accuracy")
        mean_score = scores.mean()
        std_score = scores.std()
        results[name] = (mean_score, std_score, model)
        print(f"{name:25}: Accuracy = {mean_score:.2%} (± {std_score:.2%})")
        
    # Find the best model based on mean CV accuracy
    best_model_name = max(results, key=lambda k: results[k][0])
    best_mean_accuracy = results[best_model_name][0]
    
    print("\n--- Evaluation Summary ---")
    print(f"Best model based on CV: {best_model_name} with {best_mean_accuracy:.2%} accuracy.")
    
    return results, best_model_name, X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == "__main__":
    train_and_compare_models()
