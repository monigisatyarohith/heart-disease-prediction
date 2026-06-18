import os
import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(data_path=None, test_size=0.2, random_state=42):
    """
    Loads the Heart Disease dataset, handles missing values, binarizes the target,
    and performs a stratified train-test split.
    
    Parameters:
    -----------
    data_path : str
        Path to the dataset. If None, uses the default path.
    test_size : float
        Proportion of the dataset to include in the test split.
    random_state : int
        Pass an int for reproducible output across multiple function calls.
        
    Returns:
    --------
    X_train, X_test, y_train, y_test : DataFrames and Series
        Preprocessed train and test features and targets.
    """
    if data_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_path = os.path.join(base_dir, "data", "heart.csv")
        
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please download it first.")
        
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # 1. Binarize Target Variable
    # In raw dataset: 0 = normal, 1, 2, 3, 4 = stages of heart disease
    # We convert to 0 = healthy, 1 = heart disease risk
    df['target'] = (df['target'] > 0).astype(int)
    
    # 2. Handle Missing Values
    # In EDA, we saw 'ca' has 4 missing values and 'thal' has 2 missing values.
    # Since these are categorical/discrete numerical columns, we impute them using their modes.
    for col in ['ca', 'thal']:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"Imputed missing values in column '{col}' with mode: {mode_val}")
            
    # 3. Split into features and target
    X = df.drop(columns=['target'])
    y = df['target']
    
    # 4. Stratified Train-Test Split
    # Stratify by y ensures equal proportion of class labels in both splits.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print("Data loading and splitting complete:")
    print(f" - Train set shape: {X_train.shape}, positive class proportion: {y_train.mean():.2%}")
    print(f" - Test set shape:  {X_test.shape}, positive class proportion: {y_test.mean():.2%}")
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Test execution
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
