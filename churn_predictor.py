

import tensorflow as tf


class ChurnPredictor:

    def __init__(self):
        self.model = None

    def train_model(self, X_train, y_train):

        # Yapay sinir ağı modelini oluştur
        self.model = tf.keras.Sequential([

            # Giriş katmanı ve 32 nöron
            tf.keras.layers.Input(shape=(X_train.shape[1],)),

            tf.keras.layers.Dense(32, activation="relu"),

            # 16 nöronlu gizli katman
            tf.keras.layers.Dense(16, activation="relu"),

            # Çıkış katmanı
            tf.keras.layers.Dense(1, activation="sigmoid")
        ])

        # Modeli derle
        self.model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )

        # Modeli eğit
        history = self.model.fit(
            X_train,
            y_train,
            epochs=30,
            batch_size=32,
            validation_split=0.2,
            verbose=1
        )

        print("\nYapay sinir ağı başarıyla eğitildi!")

        return self.model, history

    

import tensorflow as tf


class ChurnPredictor:

    def __init__(self):
        self.model = None

    def train_model(self, X_train, y_train):

        # Yapay sinir ağı modelini oluştur
        self.model = tf.keras.Sequential([

            # Giriş katmanı
            tf.keras.layers.Input(shape=(X_train.shape[1],)),

            # Birinci gizli katman
            tf.keras.layers.Dense(32, activation="relu"),

            # İkinci gizli katman
            tf.keras.layers.Dense(16, activation="relu"),

            # Çıkış katmanı
            tf.keras.layers.Dense(1, activation="sigmoid")
        ])

        # Modeli derle
        self.model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )

        # Modeli eğit
        history = self.model.fit(
            X_train,
            y_train,
            epochs=30,
            batch_size=32,
            validation_split=0.2,
            verbose=1
        )

        print("\nYapay sinir ağı başarıyla eğitildi!")

        return self.model, history
