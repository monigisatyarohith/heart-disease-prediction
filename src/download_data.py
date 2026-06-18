import os
import pandas as pd
import urllib.request

def download_dataset():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    dest_path = os.path.join(data_dir, "heart.csv")
    
    print(f"Downloading dataset from {url}...")
    try:
        # Define the columns according to UCI documentation
        columns = [
            "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", 
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
        ]
        
        # Download and read the dataset (missing values are represented as '?')
        # We read as string or handle NA values during parsing
        df = pd.read_csv(url, names=columns, na_values="?")
        
        # Save to csv (including the NA values as empty/NaN)
        df.to_csv(dest_path, index=False)
        print(f"Dataset downloaded successfully and saved to {dest_path}")
        print(f"Dataset shape: {df.shape}")
        print(f"Missing values per column:\n{df.isnull().sum()}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")

if __name__ == "__main__":
    download_dataset()
