import os
import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

os.makedirs("models", exist_ok=True)

iris = load_iris()

X = iris.data
y = iris.target

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

pred = model.predict(X)

accuracy = accuracy_score(y, pred)

joblib.dump(model, "models/model.pkl")

with open("models/metrics.json", "w") as f:
    f.write(f'{{"accuracy": {accuracy}}}')

print("Model trained successfully.")
print("Accuracy:", accuracy)