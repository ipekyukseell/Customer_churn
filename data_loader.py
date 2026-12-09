from pathlib import Path

import pandas as pd

DATASET_URL = "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"


class DataLoader:
    """CSV dosyasını okur. Dosya yoksa nasıl indirileceğini anlatan bir hata verir."""

    def __init__(self, file_path):
        self.file_path = Path(file_path)

    def load_data(self):
        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Veri dosyası bulunamadı: {self.file_path}\n"
                f"Veri setini şu adresten indirip 'data/' klasörüne koyun:\n"
                f"  {DATASET_URL}\n"
                f"ya da şu komutu çalıştırın:  python download_data.py"
            )

        df = pd.read_csv(self.file_path)
        print(f"Veri seti yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun")
        return df
