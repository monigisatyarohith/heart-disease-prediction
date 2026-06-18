# ❤️ Heart Disease Prediction System

A complete end-to-end Machine Learning pipeline and interactive Streamlit web application that predicts a patient's risk of coronary heart disease based on 13 clinical features. Trained on the UCI Cleveland Heart Disease dataset.

---

## 🚀 Live Demo App

Below is a preview of the web dashboard built using Streamlit:
- **Sidebar controls** allow you to adjust clinical features (age, resting BP, cholesterol, ECG, etc.).
- **Main panel** presents the risk percentage and diagnostic assessment card (low risk vs high risk).
- **Diagnostics** section displays training performance, accuracies, and feature importance.

---

## 🛠️ Tech Stack & Directory Structure

- **Language:** Python 3.14+
- **Data & Visuals:** Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning:** Scikit-Learn
- **Serialization:** Joblib
- **Web Interface:** Streamlit (Premium dark theme layout)

### Directory Structure

```
/home/moningisatyarohith/heart-disease-prediction/
├── data/
│   └── heart.csv                 # Processed UCI Cleveland dataset
├── notebooks/
│   ├── exploration.py            # Standalone EDA script
│   └── plots/                    # Saved EDA & evaluation plots
│       ├── target_distribution.png
│       ├── correlation_heatmap.png
│       ├── feature_distributions.png
│       ├── sex_vs_target.png
│       ├── confusion_matrix.png
│       └── feature_importance.png
├── models/
│   ├── scaler.joblib             # Standard scaler for numerical features
│   └── best_model.joblib         # Serialized Logistic Regression payload
├── src/
│   ├── download_data.py          # Downloads dataset from UCI
│   ├── data_preprocessing.py     # Loads, cleans & splits data
│   ├── feature_engineering.py    # Scales numerical continuous features
│   ├── model_training.py         # Evaluates 5 classifiers via 5-fold CV
│   └── model_evaluation.py       # Selects and fits the best model
├── app.py                        # Streamlit web application
├── requirements.txt              # Project dependencies
└── README.md                     # Project documentation
```

---

## 🧬 Clinical Parameters (Dataset Features)

| Feature | Name | Description & Scale |
| :--- | :--- | :--- |
| **age** | Age | Patient age in years |
| **sex** | Sex | 0 = Female, 1 = Male |
| **cp** | Chest Pain Type | 1 = Typical Angina, 2 = Atypical Angina, 3 = Non-anginal Pain, 4 = Asymptomatic |
| **trestbps** | Resting BP | Resting blood pressure in mm Hg (on admission) |
| **chol** | Serum Cholesterol | Serum cholesterol in mg/dl |
| **fbs** | Fasting Blood Sugar | Fasting blood sugar > 120 mg/dl (0 = No, 1 = Yes) |
| **restecg** | Resting ECG | 0 = Normal, 1 = ST-T wave abnormality, 2 = Left ventricular hypertrophy |
| **thalach** | Max Heart Rate | Maximum heart rate achieved during exercise |
| **exang** | Exercise Angina | Exercise induced angina (0 = No, 1 = Yes) |
| **oldpeak** | ST Depression | ST depression induced by exercise relative to rest |
| **slope** | Peak ST Slope | Slope of peak exercise ST segment (1 = Upsloping, 2 = Flat, 3 = Downsloping) |
| **ca** | Major Vessels | Number of major vessels (0-3) colored by fluoroscopy |
| **thal** | Thalassemia | 3 = Normal, 6 = Fixed Defect, 7 = Reversible Defect |
| **target** | Diagnosis | Presence of heart disease (0 = Healthy, 1 = Heart Disease) |

---

## 📊 Model Performance Comparison

We compared five machine learning algorithms using **5-fold stratified cross-validation** on the training set:

| Model | Cross-Validation Accuracy (± Std Dev) |
| :--- | :--- |
| **Logistic Regression** | **83.04% (± 4.95%)** |
| **K-Nearest Neighbors** | 80.98% (± 5.34%) |
| **Random Forest** | 80.55% (± 4.15%) |
| **Support Vector Machine** | 80.14% (± 6.11%) |
| **Gradient Boosting** | 79.31% (± 5.18%) |

### Final Evaluation (Selected Model: Logistic Regression)

The final model was fit on the full training set and evaluated on the held-out test set (20% of dataset):
- **Test Accuracy:** **86.89%**
- **Recall (Heart Disease):** **93.00%** (minimizes false negatives)
- **Precision (Heart Disease):** **81.00%**

---

## 🏃 Setup & Installation

### 1. Clone the repository and navigate to the project folder
```bash
cd /home/moningisatyarohith/heart-disease-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the end-to-end ML pipeline
You can run the full pipeline in one command. It will download the data, clean it, train all models, evaluate the best one, and serialize the scaler and model.
```bash
python3 src/download_data.py && python3 src/model_evaluation.py
```

### 4. Start the Streamlit Web Application
```bash
streamlit run app.py
```
Open the URL printed in the terminal (typically `http://localhost:8501`) in your browser.

---

## 🔴 Medical Disclaimer
This tool is for demonstration purposes only. It is built using the Cleveland Clinic heart disease dataset and does not substitute professional medical advice, diagnosis, or treatment. Always consult a qualified medical professional for health concerns.
