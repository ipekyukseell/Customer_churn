"""Kaydedilmiş model ile yeni müşteri tahmini.

Eğitimden (python main.py) sonra:
    python predict.py                          # bilgileri terminalden sor
    python predict.py --json ornek_musteri.json  # bilgileri JSON dosyasından oku
"""

import argparse
import json
from pathlib import Path

from data_preprocessor import DataPreprocessor
from input_validator import InvalidCustomerError, ask_customer, validate_customer

MODEL_DIR = Path("models")


def load_artifacts(model_dir=MODEL_DIR):
    from churn_predictor import ChurnPredictor

    model_dir = Path(model_dir)
    required = ["churn_model.keras", "preprocessor.joblib", "metadata.json"]
    missing = [name for name in required if not (model_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"{model_dir}/ içinde eksik dosyalar: {missing}. Önce 'python main.py' ile modeli eğitin."
        )

    with open(model_dir / "metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)
    predictor = ChurnPredictor.load(model_dir / "churn_model.keras", name=metadata["selected_model"])
    preprocessor = DataPreprocessor.load(model_dir / "preprocessor.joblib")
    return predictor, preprocessor, metadata


def predict_customer(predictor, preprocessor, customer, threshold=0.5):
    """Doğrulanmış müşteri sözlüğü için ayrılma olasılığını (0-1) döndürür."""
    features = preprocessor.transform_new_customer(customer)
    probability = float(predictor.predict_proba(features)[0])
    return probability, probability >= threshold


def print_result(probability, will_churn):
    print("\n===== TAHMİN SONUCU =====")
    print(f"Müşterinin ayrılma olasılığı: %{probability * 100:.2f}")
    if will_churn:
        print("Sonuç: Müşterinin ayrılma ihtimali yüksek.")
    else:
        print("Sonuç: Müşterinin ayrılma ihtimali düşük.")


def predict_interactive(predictor, preprocessor, threshold=0.5):
    customer = ask_customer()
    print_result(*predict_customer(predictor, preprocessor, customer, threshold))


def main():
    parser = argparse.ArgumentParser(description="Kaydedilmiş model ile churn tahmini")
    parser.add_argument("--json", help="Müşteri bilgilerini içeren JSON dosyası")
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    args = parser.parse_args()

    predictor, preprocessor, metadata = load_artifacts(args.model_dir)
    threshold = metadata.get("threshold", 0.5)
    print(f"Yüklenen model: {metadata['selected_model']} (eğitim: {metadata['trained_at']})")

    if args.json:
        with open(args.json, encoding="utf-8") as f:
            raw = json.load(f)
        try:
            customer = validate_customer(raw)
        except InvalidCustomerError as error:
            print("Müşteri bilgileri geçersiz:")
            for message in error.errors:
                print(f"  - {message}")
            raise SystemExit(1)
        print_result(*predict_customer(predictor, preprocessor, customer, threshold))
    else:
        predict_interactive(predictor, preprocessor, threshold)


if __name__ == "__main__":
    main()
