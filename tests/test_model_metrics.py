import os
import json


def test_model_exists():
    assert os.path.exists("models/model.pkl")


def test_metrics_exists():
    assert os.path.exists("models/metrics.json")


def test_accuracy():
    with open("models/metrics.json", "r") as f:
        metrics = json.load(f)

    assert metrics["accuracy"] >= 0.90