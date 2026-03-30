import random
from typing import List, Tuple

from logistic_regression import LogisticRegression


def train_test_split(
    x: List[List[float]], y: List[int], test_ratio: float = 0.2
) -> Tuple[List[List[float]], List[List[float]], List[int], List[int]]:
    combined = list(zip(x, y))
    random.shuffle(combined)

    test_size = int(len(combined) * test_ratio)
    test_data = combined[:test_size]
    train_data = combined[test_size:]

    x_train = [row for row, _ in train_data]
    y_train = [label for _, label in train_data]
    x_test = [row for row, _ in test_data]
    y_test = [label for _, label in test_data]
    return x_train, x_test, y_train, y_test


def accuracy_score(y_true: List[int], y_pred: List[int]) -> float:
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / len(y_true) if y_true else 0.0


def generate_synthetic_data(n_samples: int = 300) -> Tuple[List[List[float]], List[int]]:
    random.seed(42)
    x: List[List[float]] = []
    y: List[int] = []

    # Boundary: 2*x1 - x2 + 0.5 = 0 with a little noise.
    for _ in range(n_samples):
        x1 = random.uniform(-3, 3)
        x2 = random.uniform(-3, 3)
        noise = random.uniform(-0.5, 0.5)
        linear_value = 2 * x1 - x2 + 0.5 + noise
        label = 1 if linear_value > 0 else 0
        x.append([x1, x2])
        y.append(label)

    return x, y


def main() -> None:
    x, y = generate_synthetic_data()
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_ratio=0.2)

    model = LogisticRegression(learning_rate=0.1, epochs=2000)
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    probs = model.predict_proba(x_test[:5])
    acc = accuracy_score(y_test, predictions)

    print("Learned weights:", [round(w, 4) for w in model.weights])
    print("Learned bias:", round(model.bias, 4))
    print("First 5 predicted probabilities:", [round(p, 4) for p in probs])
    print(f"Test accuracy: {acc:.2%}")


if __name__ == "__main__":
    main()
