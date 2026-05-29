import argparse
import pathlib
import joblib
import numpy as np

# Load model
model_path = pathlib.Path(__file__).parent / "model" / "model.pkl"
clf = joblib.load(model_path)

# Feature names (order must match Iris dataset)
feature_names = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]

def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict Iris species from four numeric features"
    )
    for name in feature_names:
        # Create a clean CLI flag (e.g., --sepal-length) and a Python-friendly dest (sepal_length)
        flag = "--" + name.split(" (")[0].replace(" ", "-")
        dest = name.split(" (")[0].replace(" ", "_")
        parser.add_argument(flag, dest=dest, type=float, required=True, help=f"{name}")
    return parser.parse_args()

def main():
    args = parse_args()
    # Build feature array in correct order
    # Build feature array in the exact order required by the model
    values = [
        getattr(args, "sepal_length"),
        getattr(args, "sepal_width"),
        getattr(args, "petal_length"),
        getattr(args, "petal_width")
    ]
    X = np.array(values).reshape(1, -1)
    pred_idx = clf.predict(X)[0]
    target_names = ["setosa", "versicolor", "virginica"]
    print(f"Predicted class: {target_names[pred_idx]}")

if __name__ == "__main__":
    main()
