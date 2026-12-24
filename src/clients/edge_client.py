import numpy as np
from sklearn.linear_model import LogisticRegression


class EdgeClient:
    def __init__(self, client_id, X_train, y_train):
        self.client_id = client_id
        self.X_train = X_train
        self.y_train = y_train
        self.model = LogisticRegression(max_iter=1000)

    def train_local(self):
        """Train the model using local client data."""
        self.model.fit(self.X_train, self.y_train)

        return {
            "client_id": self.client_id,
            "weights": self.model.coef_.copy(),
            "bias": self.model.intercept_.copy(),
            "samples": len(self.X_train)
        }

    def predict(self, X):
        return self.model.predict(X)