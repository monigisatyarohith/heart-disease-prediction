import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

def scale_features(X_train, X_test, save_scaler=True, scaler_path=None):
    """
    Applies StandardScaler to continuous numerical features in X_train and X_test.
    Keep categorical/binary features as-is.
    
    Parameters:
    -----------
    X_train, X_test : DataFrames
        The train and test feature sets.
    save_scaler : bool
        Whether to save the fitted scaler object to disk.
    scaler_path : str
        Path to save the scaler file. If None, saves to models/scaler.joblib.
        
    Returns:
    --------
    X_train_scaled, X_test_scaled : DataFrames
        Feature sets with scaled numerical variables.
    """
    if scaler_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        scaler_path = os.path.join(base_dir, "models", "scaler.joblib")
        
    # Create parent directories for scaler if they don't exist
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    
    # Define continuous numerical features vs categorical/binary
    num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    
    # We want to scale only numerical features while leaving others untouched.
    # To do this cleanly and keep column order and pandas DataFrame structure:
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    scaler = StandardScaler()
    
    # Fit on train numerical columns and transform both train and test
    X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])
    
    if save_scaler:
        joblib.dump(scaler, scaler_path)
        print(f"Scaler successfully fitted and saved to {scaler_path}")
        
    return X_train_scaled, X_test_scaled

if __name__ == "__main__":
    # Test feature scaling
    from data_preprocessing import load_and_preprocess_data
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test, save_scaler=False)
    print("\nFeature Engineering verification:")
    print(f"Original age mean: {X_train['age'].mean():.2f}, std: {X_train['age'].std():.2f}")
    print(f"Scaled age mean:   {X_train_scaled['age'].mean():.2f}, std: {X_train_scaled['age'].std():.2f}")
