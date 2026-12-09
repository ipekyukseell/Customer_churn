from pathlib import Path

import numpy as np
import tensorflow as tf

from evaluation import compute_metrics


class ChurnPredictor:
    """TensorFlow ile ikili sınıflandırma yapan yapay sinir ağı."""

    def __init__(self, name="model", hidden_units=(32, 16), learning_rate=1e-3, random_state=42):
        self.name = name
        self.hidden_units = tuple(hidden_units)
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.model = None
        self.history = None
        self.best_epoch = None

    def build(self, input_dim):
        layers = [tf.keras.layers.Input(shape=(input_dim,))]
        for units in self.hidden_units:
            layers.append(tf.keras.layers.Dense(units, activation="relu"))
        layers.append(tf.keras.layers.Dense(1, activation="sigmoid"))

        self.model = tf.keras.Sequential(layers, name=self.name.replace(" ", "_"))
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        return self.model

    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32, patience=10, verbose=0):
        """Modeli eğitir. EarlyStopping doğrulama kaybı iyileşmeyi bırakınca
        eğitimi durdurur ve en iyi epoch'taki ağırlıkları geri yükler."""
        tf.keras.utils.set_random_seed(self.random_state)
        self.build(X_train.shape[1])

        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        )

        history = self.model.fit(
            X_train,
            np.asarray(y_train),
            validation_data=(X_val, np.asarray(y_val)),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=verbose,
        )
        self.history = history.history
        self.best_epoch = int(np.argmin(self.history["val_loss"])) + 1
        print(f"{self.name}: {len(self.history['loss'])} epoch çalıştı, en iyi epoch = {self.best_epoch}")
        return self.history

    def predict_proba(self, X):
        return self.model.predict(X, verbose=0).ravel()

    def evaluate(self, X, y, threshold=0.5):
        return compute_metrics(y, self.predict_proba(X), threshold)

    def overfitting_report(self, tolerance=0.05):
        """En iyi epoch'taki eğitim ve doğrulama kaybını karşılaştırır."""
        index = self.best_epoch - 1
        train_loss = self.history["loss"][index]
        val_loss = self.history["val_loss"][index]
        gap = val_loss - train_loss
        return {
            "epochs_run": len(self.history["loss"]),
            "best_epoch": self.best_epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "loss_gap": gap,
            "overfitting_suspected": gap > tolerance,
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)

    @classmethod
    def load(cls, path, name="model"):
        predictor = cls(name=name)
        predictor.model = tf.keras.models.load_model(path)
        return predictor
