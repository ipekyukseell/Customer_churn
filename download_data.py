"""Telco Customer Churn veri setini Kaggle'dan indirir ve data/ klasörüne koyar.

Gereken: pip install kaggle  ve  ~/.kaggle/kaggle.json (Kaggle API anahtarı)
Anahtar yoksa veri setini elle indirin:
    https://www.kaggle.com/datasets/blastchar/telco-customer-churn
ve 'WA_Fn-UseC_-Telco-Customer-Churn.csv' dosyasını data/ klasörüne koyun.
"""

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DATASET = "blastchar/telco-customer-churn"
FILE_NAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DATA_DIR = Path("data")


def main():
    target = DATA_DIR / FILE_NAME
    if target.exists():
        print(f"Veri seti zaten var: {target}")
        return

    if shutil.which("kaggle") is None:
        print(__doc__)
        sys.exit(1)

    DATA_DIR.mkdir(exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", DATASET, "-p", str(DATA_DIR)], check=True)

    archive = DATA_DIR / "telco-customer-churn.zip"
    with zipfile.ZipFile(archive) as z:
        z.extract(FILE_NAME, DATA_DIR)
    archive.unlink()
    print(f"İndirildi: {target}")


if __name__ == "__main__":
    main()
