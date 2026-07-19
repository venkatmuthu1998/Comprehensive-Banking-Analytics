# 🏦 Banking Analytics Dashboard

An end-to-end Machine Learning–powered Streamlit application that performs customer segmentation, credit score prediction, and EMI prediction for banking analytics.

This project demonstrates how multiple ML models can be integrated into a single production-style dashboard for real-time decision support.

# 🚀 Features

   👥 Customer Segmentation
       --Uses a clustering pipeline to group customers into segments

   📊 Credit Risk Assessment
       --Predicts customer credit score using Random Forest Classification

   💰 EMI Prediction
       --Estimates monthly EMI using Random Forest Regression

   ⚡ Real-time predictions via Streamlit UI

    🎛 Interactive sidebar-driven input system


# 🧠 Machine Learning Models

      Task	                     Model

*Customer Segmentation	     *Clustering Pipeline
*Credit Score Prediction     *Random Forest Classifier
*EMI Prediction	             *Random Forest Regressor



# 🛠 Tech Stack

Python
Streamlit
Scikit-learn
Pandas
NumPy
Joblib


# 📁 Project Structure

├── app.py                         # Streamlit application
├── cluster_pipeline.pkl           # Customer segmentation model
├── Banking_RandomForestClassifier.joblib
├── Banking_RandomForestRegressor.joblib
├── Banking.ipynb                  # Training & EDA notebook
└── README.md

# 🔄 Application Workflow

     *User enters customer financial details
     *Data passed through preprocessing pipeline
     *Customer segment predicted
     *Credit score classified
     *EMI predicted
     *Results displayed instantly


# 🏗 Architecture Diagram (Logical)


┌──────────────────────────┐
│   Customer Input (UI)    │
│  Age, Income, Loans, etc │
└───────────┬──────────────┘
            │
            ▼
┌──────────────────────────┐
│ Data Preprocessing Layer │
│ Encoding & Scaling       │
└───────────┬──────────────┘
            │
            ▼
┌──────────────────────────┐
│ ML Model Layer           │
│ - Clustering Pipeline    │
│ - RF Classifier          │
│ - RF Regressor           │
└───────────┬──────────────┘
            │
            ▼
┌──────────────────────────┐
│ Streamlit Application    │
│ Real-time Inference      │
└───────────┬──────────────┘
            │
            ▼
┌──────────────────────────┐
│ Predictions Output       │
│ Segment | Credit | EMI   │
└──────────────────────────┘


# 🔁 Execution Flow Diagram


Start App
   │
   ▼
Load Streamlit UI
   │
   ▼
Load ML Models (Cached)
   │
   ▼
User Inputs Customer Data
   │
   ▼
Clustering Prediction
   │
   ▼
Credit Score Classification
   │
   ▼
EMI Regression Prediction
   │
   ▼
Display Results

# 📌 Use Cases

   --Credit risk evaluation
   --Loan approval automation
   --Customer profiling
   --Banking analytics dashboards
   --ML deployment portfolio project


# 👤 Author

Venkatesan M

