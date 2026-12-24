import numpy as np
from sklearn.datasets import load_iris


def create_non_iid_data(seed=42):
    dataset = load_iris()
    X = dataset.data
    y = dataset.target

    rng = np.random.default_rng(seed)

    distribution = {
        "client_1": {0: 30, 1: 15, 2: 5},
        "client_2": {0: 10, 1: 30, 2: 10},
        "client_3": {0: 10, 1: 5, 2: 35}
    }

    client_data = {
        name: {"X": [], "y": []}
        for name in distribution
    }

    for label in range(3):
        indices = np.where(y == label)[0]
        rng.shuffle(indices)

        start = 0

        for client_id, classes in distribution.items():
            count = classes[label]
            selected = indices[start:start + count]

            client_data[client_id]["X"].extend(
                X[selected].tolist()
            )
            client_data[client_id]["y"].extend(
                y[selected].tolist()
            )

            start += count

    for data in client_data.values():
        data["X"] = np.array(data["X"])
        data["y"] = np.array(data["y"])

    return client_data