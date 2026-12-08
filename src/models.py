import os
from pathlib import Path
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Ensure writable local config directories for keras and matplotlib
_LOCAL_ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
(_LOCAL_ARTIFACTS / "keras").mkdir(parents=True, exist_ok=True)
(_LOCAL_ARTIFACTS / "matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("KERAS_HOME", str(_LOCAL_ARTIFACTS / "keras"))
os.environ.setdefault("MPLCONFIGDIR", str(_LOCAL_ARTIFACTS / "matplotlib"))
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

class AutoencoderDetector:
    """Small Keras autoencoder wrapper; anomaly score is per-row reconstruction MSE."""
    def __init__(self, epochs=15, batch_size=128, random_state=42):
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = None

    def fit(self, X):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(self.random_state)
        Xs = self.scaler.fit_transform(np.asarray(X, dtype=float))
        n_features = Xs.shape[1]
        inputs = tf.keras.Input(shape=(n_features,))
        width = max(4, min(32, n_features * 2))
        encoded = tf.keras.layers.Dense(width, activation="relu")(inputs)
        encoded = tf.keras.layers.Dense(max(2, n_features // 2), activation="relu")(encoded)
        decoded = tf.keras.layers.Dense(width, activation="relu")(encoded)
        outputs = tf.keras.layers.Dense(n_features, activation="linear")(decoded)
        self.model = tf.keras.Model(inputs, outputs)
        self.model.compile(optimizer="adam", loss="mse")
        self.model.fit(
            Xs, Xs, epochs=self.epochs, batch_size=self.batch_size,
            shuffle=True, verbose=0, validation_split=0.0
        )
        return self

    def score(self, X):
        if self.model is None:
            raise RuntimeError("AutoencoderDetector must be fitted first.")
        Xs = self.scaler.transform(np.asarray(X, dtype=float))
        reconstructed = self.model.predict(Xs, verbose=0)
        return np.mean(np.square(Xs - reconstructed), axis=1)

    def feature_reconstruction_contributions(self, X):
        """Non-SHAP fallback: standardized per-feature squared reconstruction errors."""
        Xs = self.scaler.transform(np.asarray(X, dtype=float))
        reconstructed = self.model.predict(Xs, verbose=0)
        return np.square(Xs - reconstructed)


class IsolationForestDetector:
    def __init__(self, contamination="auto", random_state=42, n_estimators=200):
        self.model = IsolationForest(
            contamination=contamination, random_state=random_state,
            n_estimators=n_estimators, n_jobs=-1
        )

    def fit(self, X):
        self.model.fit(np.asarray(X, dtype=float))
        return self

    def score(self, X):
        # sklearn's decision_function is higher for normal points; invert it.
        return -self.model.decision_function(np.asarray(X, dtype=float))
