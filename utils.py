import json


def load_lottie(filepath: str):
    with open(filepath, "r") as f:
        return json.load(f)


MODEL1 = {
    "accuracy": {
        "decision_tree": 0.89,
        "random_forest": 0.92,
        "naive_bayes": 0.81,  # Corrected spelling from "naive_bays" to "naive_bayes"
        "SVM": 0.71,
        "MLP": 0.73,
        "logistic_regression": 0.85,
        "bagging_classifier": 0.96502,
    },
    "precision": {
        "decision_tree": 0.92,
        "random_forest": 0.94,
        "naive_bayes": 0.83,  # Corrected spelling from "naive_bays" to "naive_bayes"
        "SVM": 0.71,
        "MLP": 0.67,
        "logistic_regression": 0.87,
        "bagging_classifier": 0.95,
    },
    "recall": {
        "decision_tree": 0.92,
        "random_forest": 0.95,
        "naive_bayes": 0.91,  # Corrected spelling from "naive_bays" to "naive_bayes"
        "SVM": 1.0,
        "MLP": 0.64,
        "logistic_regression": 0.92,
        "bagging_classifier": 0.7870,  # Modified to remove leading zeros
    },
}

MODEL2 = {
    "accuracy": {
        "SVM": 0.71,
        "random_forest": 0.92,
        "logistic_regression": 0.85,
        "decision_tree": 0.89,
        "naive_bayes": 0.81,
        "bagging_classifier": 0.96,
    },
    "precision": {
        "SVM": 0.71,
        "random_forest": 0.94,
        "logistic_regression": 0.87,
        "decision_tree": 0.92,
        "naive_bayes": 0.83,
        "bagging_classifier": 0.97,
    },
    "recall": {
        "SVM": 1.0,
        "random_forest": 0.95,
        "logistic_regression": 0.92,
        "decision_tree": 0.92,
        "naive_bayes": 0.91,
        "bagging_classifier": 0.97,
    },
}
