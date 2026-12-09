# Customer Churn Prediction – Müşteri Kaybı Tahmini

Telekomünikasyon müşterilerinin aboneliğini iptal etme (churn) olasılığını TensorFlow ile eğitilmiş bir yapay sinir ağıyla tahmin eden proje.

*English summary at the bottom.*

## Kurulum

Python 3.9–3.12 önerilir.

```bash
git clone https://github.com/ipekyukseell/Customer_churn.git
cd Customer_churn

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

## Veri Seti

Projede Kaggle'daki **Telco Customer Churn** veri seti kullanılır (7043 satır, 21 sütun). Veri seti depoya eklenmemiştir, ayrıca indirilmesi gerekir:

- **Elle:** <https://www.kaggle.com/datasets/blastchar/telco-customer-churn> adresinden indirip `WA_Fn-UseC_-Telco-Customer-Churn.csv` dosyasını `data/` klasörüne koyun.
- **Kaggle API ile:** `pip install kaggle`, API anahtarınızı `~/.kaggle/kaggle.json` olarak kaydedin, ardından:

  ```bash
  python download_data.py
  ```

Dosya yoksa program, nereden indirileceğini söyleyen bir hata mesajı verir.

## Çalıştırma

```bash
# 1) Analiz + eğitim + model seçimi + test + kaydetme
python main.py

# Seçenekler
python main.py --skip-eda       # keşifsel analiz grafiklerini atla
python main.py --show-plots     # grafikleri ekranda da aç (varsayılan: sadece kaydet)
python main.py --epochs 200 --patience 15
python main.py --predict        # eğitimden sonra terminalden tahmin yap

# 2) Kaydedilmiş modelle yeni müşteri tahmini (yeniden eğitim gerekmez)
python predict.py                           # bilgileri terminalden sorar
python predict.py --json ornek_musteri.json # bilgileri dosyadan okur
```

## Proje Yapısı

| Dosya | Görevi |
|---|---|
| `main.py` | Eğitim akışı (fonksiyonlara ayrılmış, `if __name__ == "__main__":` ile çalışır) |
| `predict.py` | Kaydedilmiş model ve ön işleyiciyle tahmin |
| `schema.py` | Sütunlar, izin verilen kategoriler, sayısal sınırlar |
| `data_loader.py` | CSV okuma |
| `data_cleaner.py` | Satır bazında temizlik (istatistik öğrenmez) |
| `data_preprocessor.py` | Eğitim/doğrulama/test ayrımı, eksik değer doldurma, one-hot encoding, ölçekleme, kaydetme/yükleme |
| `data_visualizer.py` | Analiz, eğitim eğrisi, model karşılaştırma ve PR eğrisi grafikleri |
| `churn_predictor.py` | Yapay sinir ağı (EarlyStopping ile eğitim, kaydetme/yükleme) |
| `evaluation.py` | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC |
| `input_validator.py` | Kullanıcı girdisi kontrolü |
| `download_data.py` | Veri setini Kaggle'dan indirme |

## Yöntem

1. **Veri bir kez okunur** ve satır bazında temizlenir (`TotalCharges` sayıya çevrilir, `customerID` atılır, `Churn` 0/1 yapılır).
2. **Önce ayrım yapılır:** stratified olarak %60 eğitim, %20 doğrulama, %20 test.
3. **Ön işleme yalnızca eğitim verisinden öğrenilir:** median/mode ile eksik değer doldurma, `OneHotEncoder` ve `StandardScaler` eğitim kümesine fit edilir; doğrulama ve test kümelerine sadece uygulanır. Böylece data leakage oluşmaz.
4. **İki aday model** eğitilir: 32-16 ve 64-32 nöronlu, ReLU gizli katmanlar, sigmoid çıkış, Adam, binary crossentropy. `EarlyStopping` doğrulama kaybı iyileşmeyi bırakınca eğitimi durdurur ve en iyi ağırlıkları geri yükler.
5. **Model seçimi doğrulama verisinde yapılır.** Sınıflar dengesiz olduğu için (yaklaşık %26 churn) Accuracy'nin yanında Precision, Recall, F1, ROC-AUC ve PR-AUC raporlanır; seçim PR-AUC'ye göre yapılır.
6. **Test verisi yalnızca bir kez,** seçilen modelin nihai performansını ölçmek için kullanılır.
7. **Overfitting kontrolü:** eğitim/doğrulama loss ve accuracy eğrileri çizilir, en iyi epoch'taki eğitim-doğrulama kaybı farkı raporlanır.
8. **Kaydedilenler:** `models/churn_model.keras` (model), `models/preprocessor.joblib` (encoder + scaler + sütun bilgileri), `models/metadata.json` (seçilen model, eşik, sütunlar, metrikler). `predict.py` bu üç dosyayla eğitim yapmadan tahmin yapabilir.

### Girdi kontrolü

Tahmin sırasında şu durumlar reddedilir ve aynı soru yeniden sorulur:

- Sayısal alanlara metin girilmesi (`tenure: onbir`)
- Negatif abonelik süresi veya ücretler
- Listede olmayan kategoriler (büyük/küçük harf fark etmez: `fiber optic` kabul edilir)
- Çelişen bilgiler (ör. internet hizmeti `No` iken `OnlineSecurity: Yes`, telefon hizmeti yokken `MultipleLines: Yes`)

## Çıktılar

`python main.py` çalıştıktan sonra:

- `outputs/model_comparison_validation.csv` – modellerin doğrulama metrikleri
- `outputs/training_history.png` – loss ve accuracy eğrileri
- `outputs/model_comparison.png`, `outputs/pr_curves.png` – model karşılaştırma grafikleri
- `outputs/*.png` – keşifsel analiz grafikleri
- Terminalde: seçilen modelin test sonuçları ve karışıklık matrisi

### Örnek çıktı biçimi

Aşağıdaki sayılar yalnızca biçimi göstermek içindir; gerçek değerler sizin eğitim çalıştırmanıza göre değişir.

```text
===== DOĞRULAMA VERİSİNDE MODEL KARŞILAŞTIRMASI =====
                 accuracy  precision  recall      f1  roc_auc  pr_auc
Model A (32-16)    0.xxxx     0.xxxx  0.xxxx  0.xxxx   0.xxxx  0.xxxx
Model B (64-32)    0.xxxx     0.xxxx  0.xxxx  0.xxxx   0.xxxx  0.xxxx

Seçilen model (pr_auc değerine göre): Model A (32-16)

===== TEST SONUÇLARI (Model A (32-16)) =====
  accuracy: 0.xxxx
 precision: 0.xxxx
    recall: 0.xxxx
        f1: 0.xxxx
   roc_auc: 0.xxxx
    pr_auc: 0.xxxx
```

`python predict.py --json ornek_musteri.json` çıktısı:

```text
Yüklenen model: Model A (32-16) (eğitim: 2026-12-09T15:41:04)

===== TAHMİN SONUCU =====
Müşterinin ayrılma olasılığı: %xx.xx
Sonuç: Müşterinin ayrılma ihtimali yüksek.
```

Hatalı girişte:

```text
Müşteri bilgileri geçersiz:
  - tenure: sayı girilmeli, 'abc' geçersiz.
  - Contract: 'weekly' geçersiz. Seçenekler: Month-to-month, One year, Two year
  - MonthlyCharges: 0 değerinden küçük olamaz (girilen: -5.0).
```

## Sonuçlar

> Bu bölümü `python main.py` çalıştırdıktan sonra `outputs/model_comparison_validation.csv` ve terminaldeki test sonuçlarıyla doldurun.

| Model | Doğrulama PR-AUC | Doğrulama F1 | Doğrulama Recall |
|---|---:|---:|---:|
| Model A (32-16) | – | – | – |
| Model B (64-32) | – | – | – |

**Seçilen modelin test sonuçları:** Accuracy –, Precision –, Recall –, F1 –, PR-AUC –

---

## English

Predicts telecom customer churn with a TensorFlow neural network on the Kaggle *Telco Customer Churn* dataset.

- **Setup:** `pip install -r requirements.txt`, then put `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data/` (download from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) or run `python download_data.py`).
- **Train:** `python main.py` — splits into train/validation/test (60/20/20) *before* any preprocessing, fits imputers, one-hot encoder and scaler on the training set only, trains two candidate networks with EarlyStopping, selects the best by validation PR-AUC, evaluates once on the test set, and saves the model, preprocessor and metadata to `models/`.
- **Predict:** `python predict.py` (interactive, with input validation) or `python predict.py --json ornek_musteri.json`.
- **Metrics:** Accuracy, Precision, Recall, F1, ROC-AUC and PR-AUC, because the classes are imbalanced (~26% churn).
