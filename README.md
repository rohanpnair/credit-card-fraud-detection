📌 Project Overview

Credit card fraud is a major issue in the financial industry, leading to significant losses every year. This project applies machine learning techniques to detect fraudulent transactions and minimize risks for banks and customers.

The goal is to build a robust fraud detection system that can identify suspicious transactions with high accuracy while reducing false positives.

📂 Dataset

Source: Kaggle - Credit Card Fraud Detection

Transactions: 284,807

Fraud cases: 492 (0.172%) → highly imbalanced dataset

Features:

28 anonymized numerical features (V1, V2, ... V28)

Time, Amount

Class → Target (0 = Normal, 1 = Fraud)

🛠️ Tech Stack

Language: Python 3.x

Libraries:

numpy, pandas → Data processing

matplotlib, seaborn → Visualization

scikit-learn → Machine Learning models

imbalanced-learn (SMOTE) → Handle class imbalance

xgboost / tensorflow (optional) → Advanced models
