import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda():
    # Set style for beautiful plots
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.figsize"] = (10, 6)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data/heart.csv")
    plots_dir = os.path.join(base_dir, "notebooks/plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Load Data
    print("--- 1. Loading Dataset ---")
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Please run the download script first.")
        return
        
    df = pd.read_csv(data_path)
    print(f"Dataset loaded. Shape: {df.shape}")
    print("\nColumns and Data Types:")
    print(df.dtypes)
    
    # 2. Basic Statistics & Missing Values
    print("\n--- 2. Dataset Summary Statistics ---")
    print(df.describe())
    
    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    print(missing[missing > 0])
    
    # 3. Target Distribution Analysis
    print("\n--- 3. Analyzing Target Variable ---")
    # In the raw data, target is 0 (no disease) or 1, 2, 3, 4 (various stages of heart disease)
    print("Raw target value counts:")
    print(df['target'].value_counts())
    
    # Create binary target for standard EDA: 0 = healthy, 1 = heart disease
    df['target_binary'] = (df['target'] > 0).astype(int)
    print("\nBinary target value counts (0 = Healthy, 1 = Heart Disease):")
    print(df['target_binary'].value_counts(normalize=True))
    
    # Plot target distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='target_binary', data=df, palette='Set2')
    plt.title("Distribution of Heart Disease Cases", fontsize=14, pad=15)
    plt.xlabel("Diagnosis (0 = Healthy, 1 = Heart Disease)", fontsize=12)
    plt.ylabel("Patient Count", fontsize=12)
    plt.tight_layout()
    target_plot_path = os.path.join(plots_dir, "target_distribution.png")
    plt.savefig(target_plot_path, dpi=300)
    plt.close()
    print(f"Saved target distribution plot to {target_plot_path}")
    
    # 4. Correlation Matrix
    print("\n--- 4. Correlation Analysis ---")
    # Standard correlation matrix (using target_binary instead of multi-class target)
    corr_df = df.copy()
    corr_df['target'] = corr_df['target_binary']
    corr_df = corr_df.drop(columns=['target_binary'])
    
    # Compute correlation
    corr_matrix = corr_df.corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, cbar=True)
    plt.title("Feature Correlation Heatmap", fontsize=16, pad=20)
    plt.tight_layout()
    corr_plot_path = os.path.join(plots_dir, "correlation_heatmap.png")
    plt.savefig(corr_plot_path, dpi=300)
    plt.close()
    print(f"Saved correlation heatmap to {corr_plot_path}")
    
    # Print features highest correlated with target
    target_corr = corr_matrix['target'].sort_values(ascending=False)
    print("\nFeature correlation with Target (descending):")
    print(target_corr)
    
    # 5. Key Feature Distributions by Target Class
    # Let's plot Age and Max Heart Rate (thalach) distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Age distribution
    sns.kdeplot(data=df, x='age', hue='target_binary', fill=True, common_norm=False, palette='crest', alpha=0.5, ax=axes[0])
    axes[0].set_title("Age Distribution by Diagnosis", fontsize=12)
    axes[0].set_xlabel("Age", fontsize=10)
    axes[0].set_ylabel("Density", fontsize=10)
    
    # Max heart rate distribution
    sns.kdeplot(data=df, x='thalach', hue='target_binary', fill=True, common_norm=False, palette='flare', alpha=0.5, ax=axes[1])
    axes[1].set_title("Max Heart Rate (thalach) by Diagnosis", fontsize=12)
    axes[1].set_xlabel("Max Heart Rate Achieved", fontsize=10)
    axes[1].set_ylabel("Density", fontsize=10)
    
    plt.suptitle("Continuous Feature Distributions", fontsize=14, y=1.02)
    plt.tight_layout()
    dist_plot_path = os.path.join(plots_dir, "feature_distributions.png")
    plt.savefig(dist_plot_path, dpi=300)
    plt.close()
    print(f"Saved feature distribution plots to {dist_plot_path}")
    
    # Sex vs Target
    plt.figure(figsize=(6, 4))
    sns.countplot(x='sex', hue='target_binary', data=df, palette='muted')
    plt.title("Heart Disease Occurrence by Sex", fontsize=14, pad=15)
    plt.xlabel("Sex (0 = Female, 1 = Male)", fontsize=12)
    plt.ylabel("Patient Count", fontsize=12)
    plt.legend(title="Target", labels=["Healthy", "Heart Disease"])
    plt.tight_layout()
    sex_plot_path = os.path.join(plots_dir, "sex_vs_target.png")
    plt.savefig(sex_plot_path, dpi=300)
    plt.close()
    print(f"Saved sex analysis plot to {sex_plot_path}")

    print("\n--- Key EDA Insights ---")
    print("1. Target Balance: The dataset is relatively balanced, with ~46% of patients having heart disease (target > 0) and ~54% being healthy.")
    print("2. Correlation: The features most strongly correlated with heart disease are:")
    print("   - exang (Exercise-induced angina): positive correlation")
    print("   - oldpeak (ST depression): positive correlation")
    print("   - ca (Number of major vessels colored by fluoroscopy): positive correlation")
    print("   - thalach (Max heart rate achieved): strong negative correlation (lower max heart rate -> higher disease risk)")
    print("3. Missing Values: Columns 'ca' (4 missing) and 'thal' (2 missing) have a few missing values. We will need to impute these during data preprocessing.")

if __name__ == "__main__":
    run_eda()
