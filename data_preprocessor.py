from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from schema import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, TARGET_COLUMN


class DataPreprocessor:
    """Eğitim / doğrulama / test ayrımı ve ön işleme.

    - Veri ÖNCE ayrılır, sonra eksik değer doldurma (median / mode),
      one-hot encoding ve ölçekleme yalnızca eğitim verisiyle öğrenilir.
    - Öğrenilen dönüştürücü kaydedilir ve yeni müşteri tahmininde aynen
      kullanılır. Böylece tek satırlık müşteri verisi de eğitimdeki ile
      aynı sütunlara dönüştürülür.
    """

    def __init__(self, test_size=0.20, val_size=0.20, random_state=42):
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.transformer = None

    # ---------- Ayırma ----------
    def split(self, df):
        """Veriyi stratified olarak eğitim / doğrulama / test kümelerine ayırır.

        Varsayılan oranlar: %60 eğitim, %20 doğrulama, %20 test.
        """
        X = df[FEATURE_COLUMNS]
        y = df[TARGET_COLUMN]

        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        val_ratio = self.val_size / (1 - self.test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_ratio,
            random_state=self.random_state,
            stratify=y_temp,
        )

        print(f"Eğitim: {len(X_train)}  Doğrulama: {len(X_val)}  Test: {len(X_test)}")
        return X_train, X_val, X_test, y_train, y_val, y_test

    # ---------- Öğrenme ve dönüştürme ----------
    def fit(self, X_train):
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

        self.transformer = ColumnTransformer([
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ])
        self.transformer.fit(X_train[FEATURE_COLUMNS])
        return self

    def transform(self, X):
        if self.transformer is None:
            raise RuntimeError("Önce fit() çağrılmalı.")
        return self.transformer.transform(X[FEATURE_COLUMNS]).astype(np.float32)

    def transform_new_customer(self, customer):
        """Tek bir müşteri sözlüğünü modelin beklediği biçime dönüştürür."""
        missing = [c for c in FEATURE_COLUMNS if c not in customer]
        if missing:
            raise ValueError(f"Eksik alanlar: {missing}")

        row = pd.DataFrame([customer], columns=FEATURE_COLUMNS)
        for column in NUMERIC_FEATURES:
            row[column] = pd.to_numeric(row[column], errors="coerce")
        return self.transform(row)

    @property
    def feature_names(self):
        return list(self.transformer.get_feature_names_out())

    # ---------- Kaydetme / yükleme ----------
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "transformer": self.transformer,
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
                "feature_names": self.feature_names,
            },
            path,
        )

    @classmethod
    def load(cls, path):
        artifact = joblib.load(path)
        if (artifact["numeric_features"] != NUMERIC_FEATURES
                or artifact["categorical_features"] != CATEGORICAL_FEATURES):
            raise ValueError("Kayıtlı ön işleyici, şemadaki sütunlarla uyuşmuyor.")
        preprocessor = cls()
        preprocessor.transformer = artifact["transformer"]
        return preprocessor
