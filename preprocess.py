import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(df):
    df = df.copy()

    # Drop customer ID if present
    if 'CustomerID' in df.columns:
        df.drop(columns=['CustomerID'], inplace=True)

    # Convert total watching time (if exists)
    if 'TotalWatchTime' in df.columns:
        df['TotalWatchTime'] = df['TotalWatchTime'].fillna(df['TotalWatchTime'].median())

    # Fill missing numerical values
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Fill missing categorical values
    cat_cols = df.select_dtypes(include=['object']).columns
    df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])

    # Encode categorical variables
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    return df, label_encoders