import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# Import from other modules
from model_training import train_and_compare_models

def evaluate_and_save_model():
    """
    Retrains the best model on the full training set, evaluates it on the test set,
    saves the model, and plots feature importances and confusion matrix.
    """
    # 1. Run comparison and get best model and dataset splits
    results, best_model_name, X_train_scaled, X_test_scaled, y_train, y_test = train_and_compare_models()
    
    # Extract the base estimator (untrained or cross-validated)
    best_estimator = results[best_model_name][2]
    
    print(f"\n--- Training best model ({best_model_name}) on full training set ---")
    best_estimator.fit(X_train_scaled, y_train)
    
    # 2. Evaluate on the test set
    y_pred = best_estimator.predict(X_test_scaled)
    y_pred_proba = best_estimator.predict_proba(X_test_scaled)[:, 1] if hasattr(best_estimator, "predict_proba") else None
    
    test_acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {test_acc:.2%}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Healthy", "Heart Disease"]))
    
    # 3. Save confusion matrix plot
    print("\nGenerating confusion matrix...")
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Healthy", "Heart Disease"],
                yticklabels=["Healthy", "Heart Disease"])
    plt.title(f"Confusion Matrix - {best_model_name}", fontsize=14, pad=15)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.tight_layout()
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plots_dir = os.path.join(base_dir, "notebooks/plots")
    os.makedirs(plots_dir, exist_ok=True)
    cm_path = os.path.join(plots_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Confusion matrix saved to {cm_path}")
    
    # 4. Feature Importance / Coefficients
    print("\nAnalyzing feature importances...")
    feature_names = X_train_scaled.columns
    
    if hasattr(best_estimator, "coef_"):
        # For linear models like Logistic Regression
        importances = best_estimator.coef_[0]
    elif hasattr(best_estimator, "feature_importances_"):
        # For tree-based models like Random Forest
        importances = best_estimator.feature_importances_
    else:
        importances = None
        
    if importances is not None:
        feat_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance/Coefficient": importances
        }).sort_values(by="Importance/Coefficient", key=abs, ascending=False)
        
        print("\nFeature Importances/Coefficients:")
        print(feat_df.to_string(index=False))
        
        # Plot coefficients
        plt.figure(figsize=(10, 6))
        # Sort values chronologically for visual layout (ascending/descending)
        feat_df_sorted = feat_df.sort_values(by="Importance/Coefficient", ascending=True)
        
        # Color positive coefficients red, negative blue (or similar)
        colors = ['red' if x >= 0 else 'blue' for x in feat_df_sorted["Importance/Coefficient"]]
        
        plt.barh(feat_df_sorted["Feature"], feat_df_sorted["Importance/Coefficient"], color=colors, alpha=0.7)
        plt.title(f"Feature Coefficients/Importances - {best_model_name}", fontsize=14, pad=15)
        plt.xlabel("Coefficient Value (Logistic Regression)", fontsize=12)
        plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
        plt.tight_layout()
        
        imp_path = os.path.join(plots_dir, "feature_importance.png")
        plt.savefig(imp_path, dpi=300)
        plt.close()
        print(f"Feature importance plot saved to {imp_path}")
    
    # 5. Save the trained model to disk
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "best_model.joblib")
    
    # We save a dictionary containing the model type name and the actual model
    model_payload = {
        "model_name": best_model_name,
        "model": best_estimator,
        "features": list(feature_names)
    }
    
    joblib.dump(model_payload, model_path)
    print(f"\nSaved trained model payload to {model_path}")

if __name__ == "__main__":
    evaluate_and_save_model()
