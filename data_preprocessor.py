

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class DataPreprocessor:

    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.scale_columns = []

    def prepare_data(self, df):

        print("\n===== VERİ ÖN İŞLEME BAŞLADI =====")

        df = df.copy()

        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"], errors="coerce"
        )

        numeric_columns = df.select_dtypes(
            include=["number"]
        ).columns

        for column in numeric_columns:
            df[column] = df[column].fillna(
                df[column].median()
            )

        categorical_columns = df.select_dtypes(
            include=["object"]
        ).columns

        for column in categorical_columns:
            if column != "Churn":
                df[column] = df[column].fillna(
                    df[column].mode()[0]
                )

        df["Churn"] = df["Churn"].map({
            "No": 0,
            "Yes": 1
        })

        df = df.dropna(subset=["Churn"])
        df = df.drop(columns=["customerID"])

        X = df.drop("Churn", axis=1)
        y = df["Churn"]

        X = pd.get_dummies(X, drop_first=True)

        self.feature_columns = X.columns.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        self.scale_columns = [
            col for col in ["tenure", "MonthlyCharges",
                            "TotalCharges"]
            if col in X_train.columns
        ]

        X_train[self.scale_columns] = self.scaler.fit_transform(
            X_train[self.scale_columns]
        )

        X_test[self.scale_columns] = self.scaler.transform(
            X_test[self.scale_columns]
        )

        print("Eğitim veri boyutu:", X_train.shape)
        print("Test veri boyutu:", X_test.shape)

        print("\n===== VERİ ÖN İŞLEME TAMAMLANDI =====")

        return X_train, X_test, y_train, y_test

    def transform_new_customer(self, customer):

        customer = pd.DataFrame([customer])

        customer["TotalCharges"] = pd.to_numeric(
            customer["TotalCharges"], errors="coerce"
        )

        customer = pd.get_dummies(
            customer, drop_first=True
        )

        customer = customer.reindex(
            columns=self.feature_columns,
            fill_value=0
        )

        customer[self.scale_columns] = self.scaler.transform(
            customer[self.scale_columns]
        )

        return customer


# 6. Aşama tamamlandı
