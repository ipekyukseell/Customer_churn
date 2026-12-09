from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve


class DataVisualizer:
    """Grafikleri outputs/ klasörüne kaydeder. show=True ise ekranda da açar."""

    def __init__(self, output_dir="outputs", show=False):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.show = show
        if not show:
            plt.switch_backend("Agg")

    def _finish(self, filename):
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=120)
        if self.show:
            plt.show()
        plt.close("all")

    # ---------- Keşifsel veri analizi ----------
    def plot_eda(self, df):
        """df: ham (Churn sütunu Yes/No olan) veri."""
        plt.figure(figsize=(7, 5))
        df["Churn"].value_counts().plot(kind="bar")
        plt.title("Müşteri Kaybı Dağılımı")
        plt.xlabel("Müşteri Kaybı")
        plt.ylabel("Müşteri Sayısı")
        plt.xticks(rotation=0)
        self._finish("churn_distribution.png")

        for column, title, filename in [
            ("Contract", "Sözleşme Türüne Göre Müşteri Kaybı", "contract_churn.png"),
            ("InternetService", "İnternet Hizmetine Göre Müşteri Kaybı", "internet_churn.png"),
        ]:
            fig, ax = plt.subplots(figsize=(8, 5))
            pd.crosstab(df[column], df["Churn"]).plot(kind="bar", ax=ax)
            ax.set_title(title)
            ax.set_ylabel("Müşteri Sayısı")
            ax.tick_params(axis="x", rotation=0)
            self._finish(filename)

        plt.figure(figsize=(8, 5))
        plt.hist(df["tenure"], bins=20)
        plt.title("Müşterilerin Abonelik Süresi Dağılımı")
        plt.xlabel("Abonelik Süresi (Ay)")
        plt.ylabel("Müşteri Sayısı")
        self._finish("tenure_distribution.png")

        fig, ax = plt.subplots(figsize=(8, 5))
        df.boxplot(column="MonthlyCharges", by="Churn", ax=ax)
        ax.set_title("Müşteri Kaybına Göre Aylık Fatura")
        fig.suptitle("")
        ax.set_xlabel("Müşteri Kaybı")
        ax.set_ylabel("Aylık Fatura")
        self._finish("monthly_charges.png")

        plt.figure(figsize=(8, 5))
        for status in df["Churn"].dropna().unique():
            subset = df[df["Churn"] == status]
            plt.scatter(subset["tenure"], subset["MonthlyCharges"], label=status, alpha=0.5)
        plt.title("Abonelik Süresi ve Aylık Fatura İlişkisi")
        plt.xlabel("Abonelik Süresi (Ay)")
        plt.ylabel("Aylık Fatura")
        plt.legend(title="Müşteri Kaybı")
        self._finish("tenure_monthly_charges.png")

    # ---------- Model grafikleri ----------
    def plot_training_history(self, predictors):
        """Her model için kayıp (loss) ve doğruluk eğrilerini çizer."""
        fig, axes = plt.subplots(len(predictors), 2, figsize=(12, 4 * len(predictors)), squeeze=False)
        for row, predictor in enumerate(predictors):
            history = predictor.history
            best = predictor.best_epoch

            ax = axes[row][0]
            ax.plot(history["loss"], label="Eğitim kaybı")
            ax.plot(history["val_loss"], label="Doğrulama kaybı")
            ax.axvline(best - 1, color="gray", linestyle="--", label=f"En iyi epoch ({best})")
            ax.set_title(f"{predictor.name} – Loss")
            ax.set_xlabel("Epoch")
            ax.legend()
            ax.grid(alpha=0.3)

            ax = axes[row][1]
            ax.plot(history["accuracy"], label="Eğitim doğruluğu")
            ax.plot(history["val_accuracy"], label="Doğrulama doğruluğu")
            ax.axvline(best - 1, color="gray", linestyle="--")
            ax.set_title(f"{predictor.name} – Accuracy")
            ax.set_xlabel("Epoch")
            ax.legend()
            ax.grid(alpha=0.3)
        self._finish("training_history.png")

    def plot_model_comparison(self, table, filename="model_comparison.png"):
        """table: satırlar model, sütunlar metrik."""
        ax = table.T.plot(kind="bar", figsize=(10, 5))
        ax.set_title("Modellerin Doğrulama Verisi Üzerindeki Karşılaştırması")
        ax.set_ylabel("Skor")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", alpha=0.3)
        self._finish(filename)

    def plot_pr_curves(self, y_true, probabilities, filename="pr_curves.png"):
        """probabilities: {model_adı: olasılıklar}"""
        plt.figure(figsize=(7, 6))
        for name, proba in probabilities.items():
            precision, recall, _ = precision_recall_curve(y_true, proba)
            plt.plot(recall, precision, label=name)
        plt.axhline(float(pd.Series(y_true).mean()), color="gray", linestyle="--", label="Rastgele tahmin")
        plt.title("Precision-Recall Eğrileri (Doğrulama)")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.legend()
        plt.grid(alpha=0.3)
        self._finish(filename)
