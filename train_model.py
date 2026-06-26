import pandas as pd
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score

def train():
    print("Loading Breast Cancer dataset...")
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target # 0 = malignant, 1 = benign
    
    # We'll flip the target so 1 = malignant (disease present), 0 = benign
    y = 1 - y 
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define base models
    clf1 = LogisticRegression(random_state=42, max_iter=1000)
    clf2 = RandomForestClassifier(n_estimators=100, random_state=42)
    clf3 = SVC(probability=True, random_state=42)
    clf4 = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    
    # Create Voting Classifier (Soft voting to get probabilities)
    print("Training Voting Classifier ensemble (LR, RF, SVM, XGB)...")
    voting_clf = VotingClassifier(
        estimators=[('lr', clf1), ('rf', clf2), ('svm', clf3), ('xgb', clf4)],
        voting='soft'
    )
    
    voting_clf.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = voting_clf.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nEnsemble Accuracy: {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant']))
    
    # Save the model, scaler, and feature names
    print("Saving model and scaler...")
    joblib.dump({
        'model': voting_clf,
        'scaler': scaler,
        'feature_names': data.feature_names.tolist()
    }, 'disease_model.pkl')
    print("Saved as 'disease_model.pkl'")

if __name__ == "__main__":
    train()
