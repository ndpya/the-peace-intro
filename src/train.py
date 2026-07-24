import pandas as pd
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

CLEAN_PATH = "data/clean/gestures_clean.csv"
MODEL_PATH = "models/gesture_classifier.joblib"

import os
os.makedirs("models", exist_ok=True)

def train():
    df = pd.read_csv(CLEAN_PATH)
    
    X = df.drop(columns=["label"])
    y = df["label"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        max_depth=10,
    )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred))

    print("--- Confusion Matrix ---")
    print("Labels order:", model.classes_)
    print(confusion_matrix(y_test, y_pred, labels=model.classes_))
    
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    
if __name__ == "__main__":
    train()