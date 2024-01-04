import json


def load_lottie(filepath: str):
    with open(filepath, "r") as f:
        return json.load(f)


accuracy = {
    "decision_tree": 0.89,
    "random_forest": 0.92,
    "naive_bays": 0.81,
    "SVM": 0.71,
    "MLP": 0.73,
    "logistic_regression": 0.85,
    # "bagging_classifier": 0.96502,
}

precision = {
    "decision_tree": 0.92,
    "random_forest": 0.94,
    "naive_bays": 0.83,
    "SVM": 0.71,
    "MLP": 0.67,
    "logistic_regression": 0.87,
    # "bagging_classifier": 0.95,
}

recall = {
    "decision_tree": 0.92,
    "random_forest": 0.95,
    "naive_bays": 0.91,
    "SVM": 1.0,
    "MLP": 0.64,
    "logistic_regression": 0.92,
    # "bagging_classifier": 0.7870,
}
