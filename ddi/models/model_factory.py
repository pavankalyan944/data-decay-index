"""
model_factory.py

Creates the three machine learning models used for each task type.

Every model is wrapped in a scikit-learn "Pipeline". A pipeline is a chain of
steps that always run in the same order, both when training and when predicting:

    1. SimpleImputer   fills missing values with the median of the training data
                       (needed because scenario S5 contains missing values)
    2. StandardScaler  rescales every feature to mean 0 and std 1
                       (needed by the linear models; harmless for the tree models)
    3. the model itself

Why these three models (they have different strengths, which is the point):

    logistic / linear regression  simple straight-line model; easy to explain;
                                  sensitive to shifts because it extrapolates lines
    random forest                 many decision trees voting together; robust to
                                  noise; cannot predict outside the range it saw
    gradient boosting             trees built one after another, each fixing the
                                  previous one's errors; usually the most accurate
                                  on tabular data
"""

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Readable names shown in tables, charts and the app
MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}


def create_model_step(model_name, task_type, random_seed):
    """Create the bare model (the last step of the pipeline)."""
    if task_type == "classification":
        if model_name == "logistic_regression":
            return LogisticRegression(max_iter=2000)
        if model_name == "random_forest":
            return RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=5,
                random_state=random_seed,
                n_jobs=-1,
            )
        if model_name == "gradient_boosting":
            return HistGradientBoostingClassifier(random_state=random_seed)

    if task_type == "regression":
        if model_name == "linear_regression":
            return LinearRegression()
        if model_name == "random_forest":
            return RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=5,
                random_state=random_seed,
                n_jobs=-1,
            )
        if model_name == "gradient_boosting":
            return HistGradientBoostingRegressor(random_state=random_seed)

    raise ValueError(f"Unknown model '{model_name}' for task type '{task_type}'")


def create_model_pipeline(model_name, task_type, random_seed):
    """Create the full pipeline: fill missing values -> rescale -> model."""
    model_step = create_model_step(model_name, task_type, random_seed)

    pipeline = Pipeline(steps=[
        ("fill_missing_values", SimpleImputer(strategy="median")),
        ("rescale_features", StandardScaler()),
        ("model", model_step),
    ])
    return pipeline


def get_model_names_for_task(task_type, configuration):
    """Return the three model names for 'classification' or 'regression' from the config."""
    model_names = []
    for model_name in configuration["models"][task_type]:
        model_names.append(model_name)
    return model_names


def get_model_display_name(model_name):
    """Return a nicely written model name, e.g. 'Random Forest'."""
    if model_name in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[model_name]
    return model_name
