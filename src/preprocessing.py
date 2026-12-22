import pandas as pd
from sklearn.model_selection import train_test_split
from feature_engineering import engineer_features


def load_data():
    df = pd.read_csv("data/ai4i2020.csv")
    return df


def prepare_data(df):

    df = engineer_features(df)

    columns_to_drop = [
        "UDI",
        "Product ID",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
        "Machine failure"
    ]

    X = df.drop(columns=columns_to_drop)

    y = df["Machine failure"]

    return X, y


def split_data(X, y):

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


if __name__ == "__main__":

    df = load_data()

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    print("Input features:")
    print(X.columns.tolist())

    print("\nTraining data shape:")
    print(X_train.shape)

    print("\nTesting data shape:")
    print(X_test.shape)

    print("\nTraining failure distribution:")
    print(y_train.value_counts())

    print("\nTesting failure distribution:")
    print(y_test.value_counts())