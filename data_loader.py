
import pandas as pd
import os


class DataLoader:

    def __init__(self, file_path):
        self.file_path = file_path

    def load_data(self):
        if not os.path.exists(self.file_path):
            raise FileNotFoundError("Veri dosyası bulunamadı!")

        df = pd.read_csv(self.file_path)

        print("Veri seti başarıyla yüklendi.")
        print("Veri setinin boyutu:", df.shape)

        return df


# 5. Aşama tamamlandı
