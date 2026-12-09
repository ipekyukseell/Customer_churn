import numpy as np
import pandas as pd

from schema import ID_COLUMN, NUMERIC_FEATURES, TARGET_COLUMN


class DataCleaner:
    """Satır bazında temizlik yapar.

    Burada veriden istatistik (median, mode vb.) ÖĞRENİLMEZ. Eksik değer
    doldurma ve encoding, eğitim-test ayrımından sonra DataPreprocessor
    içinde yalnızca eğitim verisiyle yapılır; böylece data leakage oluşmaz.
    """

    def clean(self, df):
        df = df.copy()
        df.columns = df.columns.str.strip()

        # Metin sütunlarındaki boşlukları temizle, boş metinleri NaN yap
        text_columns = df.select_dtypes(include=["object", "string"]).columns
        for column in text_columns:
            df[column] = df[column].astype("string").str.strip()
            df[column] = df[column].replace("", pd.NA).astype(object)
            df[column] = df[column].where(df[column].notna(), np.nan)

        # TotalCharges veri setinde metin olarak geliyor ("" içeren satırlar var)
        for column in NUMERIC_FEATURES:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        # Aynı müşteri kaydı birden fazla kez varsa tekini bırak
        before = len(df)
        df = df.drop_duplicates()
        if len(df) != before:
            print(f"{before - len(df)} tekrarlanan kayıt silindi.")

        if ID_COLUMN in df.columns:
            df = df.drop(columns=[ID_COLUMN])

        if TARGET_COLUMN in df.columns:
            df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"No": 0, "Yes": 1})
            df = df.dropna(subset=[TARGET_COLUMN])
            df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

        return df.reset_index(drop=True)
