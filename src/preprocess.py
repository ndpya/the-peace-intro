import pandas as pd
import numpy as np
from utils import normalize_landmarks_array

RAW_PATH = "data/labeled/gestures.csv"
CLEAN_PATH = "data/clean/gestures_clean.csv"

def normalize_row(row):
    coords = row[1:].values.astype(float).reshape(21, 3)
    normalized = normalize_landmarks_array(coords)
    return pd.Series(normalized)

def sanitize():
    df = pd.read_csv(RAW_PATH)
    
    before = len(df)
    df = df.dropna()
    df = df.drop_duplicates()
    
    print(f"Rows before: {before}, after: {len(df)}")
    
    labels = df['label']
    feature_cols = df.columns[1:]
    normalized = df.apply(normalize_row, axis=1)
    normalized.columns = feature_cols
    clean_df = pd.concat([labels, normalized], axis=1)
    print(clean_df['label'].value_counts())
    
    clean_df.to_csv(CLEAN_PATH, index=False)
    print(f"Save cleaned data to {CLEAN_PATH}")

if __name__ == "__main__":
    sanitize()
    