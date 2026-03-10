import pandas as pd
import joblib
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from preprocess import preprocess_data

def train_model(data_path="C:\\Users\\Sahil\\PycharmProjects\\CustomerChurnJob\\netflix_customer_churn.csv"):
    df = pd.read_csv(data_path)

    # Preprocessing
    df, encoders = preprocess_data(df)

    X = df.drop('churned', axis=1)
    y = df['churned']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Handle imbalance
    sm = SMOTE(random_state=42)
    X_train, y_train = sm.fit_resample(X_train, y_train)

    # Random Forest Model
    rf = RandomForestClassifier(
        n_estimators=700,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)

    # Evaluation
    y_pred = rf.predict(X_test)
    print("\n Classification Report:\n")
    print(classification_report(y_test, y_pred))

    auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    print("AUC Score:", auc)

    # Save model
    joblib.dump(rf, "churn_model.pkl")
    joblib.dump(encoders, "label_encoders.pkl")

    print("\n Model exported successfully!")

if __name__ == "__main__":
    train_model()
