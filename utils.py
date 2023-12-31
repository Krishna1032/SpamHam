import json


def load_lottie(filepath: str):
    with open(filepath, "r") as f:
        return json.load(f)
