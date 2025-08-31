import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier 
from sklearn.metrics import classification_report, confusion_matrix,roc_curve, auc
from imblearn.over_sampling import SMOTE
sns.set_theme(style="whitegrid")

print("Step 1: Loading the dataset")
try:
    transactions_df=pd.read_csv('creditcard.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Dataset not found. Please ensure 'creditcard.csv' is in the working directory.")
    exit()
print("First few rows of the dataset:")
print(transactions_df['Class'].value_counts())
print("\n")

print("Step 2: Performing exploratory data analysis (EDA)")
plt.figure(figsize=(6,5))
sns.countplot(x='Class', data=transactions_df)
plt.title('Distribution of Fraud and Non-Fraud Transactions',fontsize=14)
plt.xlabel('Transaction Type (0:Normal,1:Fraud)',fontsize=12)
plt.ylabel('Count',fontsize=12)
plt.xticks(ticks=[0,1],labels=['Normal','Fraud'])
plt.show()

print("Step 3: Handling class imbalance using SMOTE")
X=transactions_df.drop('Class',axis=1)
y=transactions_df['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
smote=SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print(f"Original training data shape: {X_train.shape}")
print(f"Resampled training data shape: {X_train_res.shape}")
print(f"Resampled class distribution : {y_train_res.value_counts()}")
print("\n")

print("Step 4: Training Random Forest Classifier")
model=RandomForestClassifier(n_estimators=100, random_state=42,n_jobs=-1,class_weight='balanced')
model.fit(X_train_res, y_train_res)
print("Model training completed.")
print("\n")

print("Step 5: Evaluating the model")
y_pred=model.predict(X_test)
y_proba=model.predict_proba(X_test)[:,1]
print("Classification Report:")
print(classification_report(y_test, y_pred))
cm=confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Fraud'], yticklabels=['Normal', 'Fraud'])
plt.title('Confusion Matrix',fontsize=14)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()
fpr,tpr,_=roc_curve(y_test, y_proba)
roc_auc=auc(fpr,tpr)
plt.figure(figsize=(8,8))
plt.plot(fpr,tpr,color='darkorange',lw=2,label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0,1],[0,1],color='navy',lw=2,linestyle='--')
plt.xlim([0.0,1.0])
plt.ylim([0.0,1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Reciever Operating Characteristic Curve',fontsize=14)
plt.legend(loc="lower right")
plt.show()

print("Step 6: Providing actionable insights")
X_test_with_proba=X_test.copy()
X_test_with_proba['Fraud_Probability']=y_proba
X_test_with_proba['True_Label']=y_test
X_test_with_proba['Transaction_ID']=X_test.index
suspicious_transactions=X_test_with_proba.sort_values(by='Fraud_Probability', ascending=False).head(10)
print("Top 10 Most Suspicious Transactions:")
print(suspicious_transactions[['Transaction_ID','Fraud_Probability','True_Label','Amount','Time']])
print("\n")