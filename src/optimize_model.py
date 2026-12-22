import pandas as pd
import joblib
from pathlib import Path

from preprocessing import (
    load_data,
    prepare_data,
    split_data
)

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    StratifiedKFold,
    RandomizedSearchCV
)

df = load_data()

X, y = prepare_data(df)

X_train, X_test, y_train, y_test = split_data(X, y)

categorical_features = ["Type"]

numerical_features = [
    column for column in X.columns
    if column not in categorical_features
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            StandardScaler(),
            numerical_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

pipeline = Pipeline([
    ("preprocessing", preprocessor),

    ("model", RandomForestClassifier(
        random_state=42,
        n_jobs=1
    ))
])

param_grid = {
    "model__n_estimators": [100, 200, 300],

    "model__max_depth": [5, 10, 15, None],

    "model__min_samples_split": [2, 5, 10],

    "model__min_samples_leaf": [1, 2, 4],

    "model__max_features": ["sqrt", "log2"],

    "model__class_weight": [
        "balanced",
        "balanced_subsample",
        None
    ]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=20,
    scoring="average_precision",
    cv=cv,
    n_jobs=-1,
    verbose=2,
    random_state=42,
    refit=True
)

print("\nStarting hyperparameter optimization...")

search.fit(X_train, y_train)

print("\nBest hyperparameters:")
print(search.best_params_)

print("\nBest cross-validation Average Precision:")
print(search.best_score_)

cv_results = pd.DataFrame(search.cv_results_)

cv_results = cv_results.sort_values(
    "rank_test_score"
)

cv_results.to_csv(
    "results/hyperparameter_search.csv",
    index=False
)

print("\nTop five configurations:")

print(
    cv_results[
        [
            "rank_test_score",
            "mean_test_score",
            "std_test_score",
            "params"
        ]
    ].head().to_string(index=False)
)

Path("models").mkdir(exist_ok=True)

joblib.dump(
    search.best_estimator_,
    "models/random_forest.pkl"
)

print("\nOptimized model saved successfully.")