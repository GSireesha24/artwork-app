import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

def load_data():
    meta = pd.read_csv("data/artwork_metadata.csv")
    eng = pd.read_csv("data/artwork_engagement.csv")

    df = pd.merge(meta, eng, on="artwork_id")
    df = df.dropna()

    # Encode categorical columns
    le_style = LabelEncoder()
    le_medium = LabelEncoder()

    df["art_style"] = le_style.fit_transform(df["art_style"])
    df["medium"] = le_medium.fit_transform(df["medium"])

    return df, le_style, le_medium


def train_model(df):

    # Drop unwanted columns
    drop_cols = ["artwork_id", "artist_name"]
    for col in drop_cols:
        if col in df.columns:
            df = df.drop(columns=[col])

    # 🎯 Target
    y = df["sold_flag"]

    # Features
    X = df.drop(columns=["sold_flag"])

    X = X.select_dtypes(include=["int64", "float64"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    return model, X.columns, acc