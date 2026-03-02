# **ICU In-Hospital Mortality Prediction System**
# Project Overview
This project addresses a critical challenge in healthcare: predicting in-hospital mortality for ICU patients using structured Electronic Health Record (EHR) data. By leveraging machine learning and deep learning, the system identifies high-risk patients, allowing for better resource allocation and clinical decision-making.

The project is built around three core pillars:

Predictive Accuracy: Comparing traditional ML (XGBoost) vs. Deep Learning (LSTM).

Engineering Excellence: Implementing a modular, reproducible preprocessing pipeline.

Explainability: Using SHAP to move beyond "black-box" predictions and provide clinically interpretable insights.

# Key Features
End-to-End Pipeline: Automated data cleaning, imputation, and feature scaling using Scikit-learn Pipelines.

Hybrid Modeling: Comparison of XGBoost (for tabular data efficiency) and LSTM (for temporal/time-series patterns).

Model Interpretability: Integration of a SHAP TreeExplainer to visualize the impact of features like age, lab results, and vitals on individual patient risks.

Performance Metrics: Evaluation focused on ROC-AUC and Precision-Recall to account for the class imbalance inherent in mortality datasets.

# Technical Stack
Language: Python

Environment: Google Colab / Jupyter Notebook

Libraries: * ML: XGBoost, Scikit-learn

Deep Learning: TensorFlow/Keras (LSTM)

Explainability: SHAP

Data Handling: Pandas, NumPy, Matplotlib, Seaborn

# Project Structure & Execution
Data Preprocessing: Handled 180+ features, including vitals and lab results. Used SimpleImputer and StandardScaler within a ColumnTransformer.

Exploratory SHAP Analysis: Conducted an initial XGBoost run to generate SHAP summary plots, identifying the top clinical drivers of mortality.

Model Training: * Baseline: Logistic Regression.

Advanced Tabular: XGBoost with categorical support.

Temporal: LSTM for sequential pattern recognition.

Evaluation: Comparison of AUC scores and feature importance merging (Gain vs. SHAP).

#Design Decisions & Trade-offs
XGBoost vs. LSTM: While LSTMs are theoretically superior for time-series data, I found that XGBoost coupled with SHAP provided a more robust and interpretable solution for this specific dataset.

Class Imbalance: Mortality is a "rare event" in this data. I prioritized the PR-Curve over standard accuracy to ensure the model effectively identifies the minority class (high-risk patients) without excessive false positives.

# Attribution
Primary Contributor: Aditi Agrawal

I was responsible for the entire ML lifecycle in this project, including:

Designing the preprocessing and feature engineering pipeline.

Implementing the SHAP interpretability layer.

Architecting and tuning the XGBoost and LSTM models.

# How to Run
Clone this repository.

Open the .ipynb file in Google Colab or a local Jupyter environment.

Ensure all dependencies are installed: pip install xgboost shap scikit-learn tensorflow.

Run the cells sequentially to reproduce the preprocessing, training, and SHAP visualizations.
