"""Müşteri kaybı (churn) tahmini – eğitim akışı.

Çalıştırma:
    python main.py                 # analiz + eğitim + model seçimi + test + kaydetme
    python main.py --skip-eda      # keşifsel analiz grafiklerini atla
    python main.py --predict       # eğitimden sonra terminalden yeni müşteri tahmini yap

Akış:
    1. Veri bir kez okunur ve satır bazında temizlenir.
    2. Veri eğitim / doğrulama / test olarak ayrılır (%60 / %20 / %20).
    3. Ön işleme (eksik değer, encoding, ölçekleme) yalnızca eğitim verisiyle öğrenilir.
    4. Aday modeller eğitilir (EarlyStopping ile) ve DOĞRULAMA verisinde karşılaştırılır.
    5. Seçilen model test verisinde YALNIZCA BİR KEZ değerlendirilir.
    6. Model, ön işleyici ve meta veriler models/ klasörüne kaydedilir.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from data_cleaner import DataCleaner
from data_loader import DataLoader
from data_preprocessor import DataPreprocessor
from data_visualizer import DataVisualizer
from evaluation import metrics_table
from schema import FEATURE_COLUMNS

DATA_PATH = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")

# Karşılaştırılacak aday modeller: ad -> gizli katman nöron sayıları
CANDIDATE_MODELS = {
    "Model A (32-16)": (32, 16),
    "Model B (64-32)": (64, 32),
}

# Dengesiz sınıflarda eşikten bağımsız ve pozitif sınıfa odaklı olduğu için
# model seçimi doğrulama PR-AUC değerine göre yapılır.
SELECTION_METRIC = "pr_auc"
THRESHOLD = 0.5


def parse_args():
    parser = argparse.ArgumentParser(description="Customer churn modeli eğitimi")
    parser.add_argument("--data", default=str(DATA_PATH), help="CSV dosyasının yolu")
    parser.add_argument("--epochs", type=int, default=100, help="En fazla epoch (EarlyStopping erken durdurabilir)")
    parser.add_argument("--patience", type=int, default=10, help="EarlyStopping sabrı")
    parser.add_argument("--skip-eda", action="store_true", help="Keşifsel analiz grafiklerini atla")
    parser.add_argument("--show-plots", action="store_true", help="Grafikleri ekranda da göster")
    parser.add_argument("--predict", action="store_true", help="Eğitimden sonra yeni müşteri tahmini yap")
    return parser.parse_args()


def explore_data(df):
    """Veri setinin genel özetini ekrana yazdırır."""
    print("\n===== VERİ SETİ ÖZETİ =====")
    print("Boyut:", df.shape)
    print("\nVeri tipleri:\n", df.dtypes)
    print("\nEksik değerler:\n", df.isnull().sum()[lambda s: s > 0])
    print("\nTekrarlanan kayıt sayısı:", df.duplicated().sum())

    print("\nMüşteri kaybı dağılımı (%):")
    print((df["Churn"].value_counts(normalize=True) * 100).round(2))

    print("\nOrtalama abonelik süresi (ay):", round(df["tenure"].mean(), 2))
    print("\nMüşteri kaybına göre ortalama aylık fatura:")
    print(df.groupby("Churn")["MonthlyCharges"].mean().round(2))
    print("\nSözleşme türüne göre kayıp oranları (%):")
    print((df.groupby("Contract")["Churn"].value_counts(normalize=True).unstack() * 100).round(2))


def train_candidates(X_train, y_train, X_val, y_val, epochs, patience):
    from churn_predictor import ChurnPredictor

    predictors = []
    for name, hidden_units in CANDIDATE_MODELS.items():
        print(f"\n===== {name} EĞİTİLİYOR =====")
        predictor = ChurnPredictor(name=name, hidden_units=hidden_units)
        predictor.train(X_train, y_train, X_val, y_val, epochs=epochs, patience=patience)
        predictors.append(predictor)
    return predictors


def compare_on_validation(predictors, X_val, y_val, visualizer):
    """Modelleri doğrulama verisinde karşılaştırır ve en iyisini seçer."""
    results = {p.name: p.evaluate(X_val, y_val, THRESHOLD) for p in predictors}
    table = metrics_table(results)

    print("\n===== DOĞRULAMA VERİSİNDE MODEL KARŞILAŞTIRMASI =====")
    print(table.to_string())
    table.to_csv(OUTPUT_DIR / "model_comparison_validation.csv")

    print("\n===== OVERFITTING KONTROLÜ =====")
    for predictor in predictors:
        report = predictor.overfitting_report()
        status = "şüphe var" if report["overfitting_suspected"] else "belirgin değil"
        print(
            f"{predictor.name}: en iyi epoch {report['best_epoch']}/{report['epochs_run']}, "
            f"eğitim kaybı {report['train_loss']:.4f}, doğrulama kaybı {report['val_loss']:.4f}, "
            f"fark {report['loss_gap']:.4f} -> aşırı öğrenme {status}"
        )

    visualizer.plot_training_history(predictors)
    visualizer.plot_model_comparison(table)
    visualizer.plot_pr_curves(y_val, {p.name: p.predict_proba(X_val) for p in predictors})

    best = max(predictors, key=lambda p: results[p.name][SELECTION_METRIC])
    print(f"\nSeçilen model ({SELECTION_METRIC} değerine göre): {best.name}")
    return best, results


def final_test(predictor, X_test, y_test):
    """Seçilen modeli test verisinde bir kez değerlendirir."""
    metrics = predictor.evaluate(X_test, y_test, THRESHOLD)
    print(f"\n===== TEST SONUÇLARI ({predictor.name}) =====")
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        print(f"{key:>10}: {metrics[key]:.4f}")
    print(f"Karışıklık matrisi -> TP: {metrics['tp']}  TN: {metrics['tn']}  "
          f"FP: {metrics['fp']}  FN: {metrics['fn']}")
    return metrics


def save_artifacts(predictor, preprocessor, val_results, test_metrics):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    predictor.save(MODEL_DIR / "churn_model.keras")
    preprocessor.save(MODEL_DIR / "preprocessor.joblib")

    def to_builtin(d):
        return {k: (float(v) if not isinstance(v, (bool, str)) else v) for k, v in d.items()}

    metadata = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "selected_model": predictor.name,
        "hidden_units": list(predictor.hidden_units),
        "best_epoch": predictor.best_epoch,
        "threshold": THRESHOLD,
        "selection_metric": SELECTION_METRIC,
        "input_columns": FEATURE_COLUMNS,
        "feature_names": preprocessor.feature_names,
        "validation_metrics": {name: to_builtin(m) for name, m in val_results.items()},
        "test_metrics": to_builtin(test_metrics),
    }
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\nKaydedilenler: {MODEL_DIR}/churn_model.keras, "
          f"{MODEL_DIR}/preprocessor.joblib, {MODEL_DIR}/metadata.json")


def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    visualizer = DataVisualizer(OUTPUT_DIR, show=args.show_plots)

    # 1. Veriyi bir kez oku
    raw_df = DataLoader(args.data).load_data()

    if not args.skip_eda:
        explore_data(raw_df)
        visualizer.plot_eda(raw_df)
        print(f"\nAnaliz grafikleri {OUTPUT_DIR}/ klasörüne kaydedildi.")

    # 2. Satır bazında temizlik (istatistik öğrenilmez)
    df = DataCleaner().clean(raw_df)

    # 3. Önce ayır, sonra yalnızca eğitim verisiyle öğren
    preprocessor = DataPreprocessor()
    X_train_df, X_val_df, X_test_df, y_train, y_val, y_test = preprocessor.split(df)
    preprocessor.fit(X_train_df)
    X_train = preprocessor.transform(X_train_df)
    X_val = preprocessor.transform(X_val_df)
    X_test = preprocessor.transform(X_test_df)

    # 4. Aday modelleri eğit ve doğrulama verisinde karşılaştır
    predictors = train_candidates(X_train, y_train, X_val, y_val, args.epochs, args.patience)
    best, val_results = compare_on_validation(predictors, X_val, y_val, visualizer)

    # 5. Test verisi yalnızca nihai değerlendirme için
    test_metrics = final_test(best, X_test, y_test)

    # 6. Kaydet
    save_artifacts(best, preprocessor, val_results, test_metrics)

    if args.predict:
        from predict import predict_interactive
        predict_interactive(best, preprocessor, THRESHOLD)


if __name__ == "__main__":
    main()
