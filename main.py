
import pandas as pd

# CSV dosyasını oku
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# İlk 10 müşteriyi göster
print("İLK 10 MÜŞTERİ:")
print(df.head(10))

# Satır ve sütun sayısını göster
print("\nVERİ SETİNİN BOYUTU:")
print(df.shape)

# Sütunların veri tiplerini göster
print("\nVERİ TİPLERİ:")
print(df.dtypes)


# ==========================================
# 2. AŞAMA: VERİ SETİNİ İNCELEME
# ==========================================



# 1. Veri setinin genel bilgileri
print("\nVERİ SETİ BİLGİLERİ:")
df.info()

# 2. Sayısal sütunların istatistiksel özeti
print("\nSAYISAL SÜTUNLARIN İSTATİSTİKLERİ:")
print(df.describe())

# 3. Kategorik sütunların istatistiksel özeti
print("\nKATEGORİK SÜTUNLAR:")
print(df.describe(include="object"))

# 4. Eksik değerlerin kontrolü
print("\nEKSİK DEĞER SAYILARI:")
print(df.isnull().sum())

# 5. Tekrarlanan kayıtların kontrolü
print("\nTEKRARLANAN KAYIT SAYISI:")
print(df.duplicated().sum())

# 6. Churn sütununun dağılımı
print("\nMÜŞTERİ KAYBI DAĞILIMI:")
print(df["Churn"].value_counts())


# ==========================================
# 3. AŞAMA: MÜŞTERİ ANALİZİ
# ==========================================

import numpy as np


# 1. Toplam müşteri sayısı
print("\nTOPLAM MÜŞTERİ SAYISI:")
print(len(df))

# 2. Müşteri kaybı sayıları
print("\nMÜŞTERİ KAYBI SAYILARI:")
print(df["Churn"].value_counts())

# 3. Müşteri kaybı yüzdeleri
print("\nMÜŞTERİ KAYBI YÜZDELERİ:")
print(df["Churn"].value_counts(normalize=True) * 100)

# 4. Ortalama abonelik süresi
print("\nORTALAMA ABONELİK SÜRESİ (AY):")
print(np.mean(df["tenure"]))

# 5. Müşteri kaybına göre ortalama aylık fatura
print("\nMÜŞTERİ KAYBINA GÖRE ORTALAMA FATURA:")
print(df.groupby("Churn")["MonthlyCharges"].mean())

# 6. Sözleşme türüne göre müşteri kaybı
print("\nSÖZLEŞME TÜRÜNE GÖRE MÜŞTERİ KAYBI:")
print(pd.crosstab(df["Contract"], df["Churn"]))

# 7. Sözleşme türüne göre müşteri kaybı yüzdesi
print("\nSÖZLEŞME TÜRÜNE GÖRE KAYIP ORANLARI:")
print(pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100)

# 8. Ortalama aylık fatura
print("\nGENEL ORTALAMA AYLIK FATURA:")
print(np.mean(df["MonthlyCharges"]))


# ==========================================
# 4. AŞAMA: VERİ GÖRSELLEŞTİRME
# ==========================================

import matplotlib.pyplot as plt



# 1. Müşteri kaybı dağılımı
plt.figure(figsize=(7, 5))
df["Churn"].value_counts().plot(
    kind="bar",
    title="Müşteri Kaybı Dağılımı"
)
plt.xlabel("Müşteri Kaybı")
plt.ylabel("Müşteri Sayısı")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("churn_distribution.png")
plt.show()

# 2. Sözleşme türüne göre müşteri kaybı
plt.figure(figsize=(8, 5))
contract_data = pd.crosstab(df["Contract"], df["Churn"])
contract_data.plot(kind="bar", ax=plt.gca())
plt.title("Sözleşme Türüne Göre Müşteri Kaybı")
plt.xlabel("Sözleşme Türü")
plt.ylabel("Müşteri Sayısı")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("contract_churn.png")
plt.show()

# 3. İnternet hizmetine göre müşteri kaybı
plt.figure(figsize=(8, 5))
internet_data = pd.crosstab(df["InternetService"], df["Churn"])
internet_data.plot(kind="bar", ax=plt.gca())
plt.title("İnternet Hizmetine Göre Müşteri Kaybı")
plt.xlabel("İnternet Hizmeti")
plt.ylabel("Müşteri Sayısı")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("internet_churn.png")
plt.show()

# 4. Abonelik süresi dağılımı
plt.figure(figsize=(8, 5))
plt.hist(df["tenure"], bins=20)
plt.title("Müşterilerin Abonelik Süresi Dağılımı")
plt.xlabel("Abonelik Süresi (Ay)")
plt.ylabel("Müşteri Sayısı")
plt.tight_layout()
plt.savefig("tenure_distribution.png")
plt.show()

# 5. Müşteri kaybına göre aylık fatura
plt.figure(figsize=(8, 5))
df.boxplot(column="MonthlyCharges", by="Churn")
plt.title("Müşteri Kaybına Göre Aylık Fatura")
plt.suptitle("")
plt.xlabel("Müşteri Kaybı")
plt.ylabel("Aylık Fatura (TL)")
plt.tight_layout()
plt.savefig("monthly_charges.png")
plt.show()

# 6. Abonelik süresi ve aylık fatura ilişkisi
plt.figure(figsize=(8, 5))

for status in df["Churn"].unique():
    customer_data = df[df["Churn"] == status]
    plt.scatter(
        customer_data["tenure"],
        customer_data["MonthlyCharges"],
        label=status,
        alpha=0.5
    )

plt.title("Abonelik Süresi ve Aylık Fatura İlişkisi")
plt.xlabel("Abonelik Süresi (Ay)")
plt.ylabel("Aylık Fatura (TL)")
plt.legend(title="Müşteri Kaybı")
plt.tight_layout()
plt.savefig("tenure_monthly_charges.png")
plt.show()


# 5. AŞAMA - VERİ YÜKLEME SINIFI

from data_loader import DataLoader

file_path = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

loader = DataLoader(file_path)

df = loader.load_data()

print("\n===== 5. AŞAMA TAMAMLANDI =====")
print("Veri seti başarıyla yüklendi!")
print("Veri boyutu:", df.shape)



# 6. AŞAMA - VERİ ÖN İŞLEME

from data_preprocessor import DataPreprocessor

# Veri ön işleme sınıfını oluştur
preprocessor = DataPreprocessor()

# Verileri eğitim ve test kümelerine ayır
X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)

print("\n===== 6. AŞAMA TAMAMLANDI =====")
print("Eğitim verisi:", X_train.shape)
print("Test verisi:", X_test.shape)




# ==========================================
# 7. AŞAMA: TENSORFLOW İLE YAPAY SİNİR AĞI
# ==========================================

from churn_predictor import ChurnPredictor

# Model nesnesini oluştur
predictor = ChurnPredictor()

# Yapay sinir ağını eğit
model, history = predictor.train_model(
    X_train,
    y_train
)

# Model bilgilerini ekrana yazdır
print("\n===== MODEL EĞİTİMİ TAMAMLANDI =====")

model.summary()

print("\nEğitim doğruluğu:",
      history.history["accuracy"][-1])

print("\nDoğrulama doğruluğu:",
      history.history["val_accuracy"][-1])

# 7. Aşama tamamlandı


# ==========================================
# 8. AŞAMA: MODEL PERFORMANSINI ANALİZ ET
# ==========================================

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# 1. Eğitim ve doğrulama doğruluklarını karşılaştır
train_accuracy = history.history["accuracy"]
val_accuracy = history.history["val_accuracy"]

print("\n===== DOĞRULUK KARŞILAŞTIRMASI =====")
print("Eğitim doğruluğu:", train_accuracy[-1])
print("Doğrulama doğruluğu:", val_accuracy[-1])

# 2. Eğitim ve doğrulama doğruluk grafiği
plt.figure(figsize=(8, 5))
plt.plot(train_accuracy, label="Eğitim Doğruluğu")
plt.plot(val_accuracy, label="Doğrulama Doğruluğu")
plt.title("Eğitim ve Doğrulama Doğruluğu")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.show()

# Eğitim ve doğrulama kayıp grafiği
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Eğitim Kaybı")
plt.plot(history.history["val_loss"], label="Doğrulama Kaybı")
plt.title("Eğitim ve Doğrulama Kayıp Grafiği")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()

# 3. Test verileri üzerinde tahmin yap
y_probability = model.predict(X_test)

# 4. Olasılıkları 0 veya 1 sınıfına dönüştür
y_pred = (y_probability >= 0.5).astype(int).flatten()
y_true = np.asarray(y_test).astype(int).flatten()

# 5. TP, TN, FP ve FN değerlerini hesapla
TP = np.sum((y_true == 1) & (y_pred == 1))
TN = np.sum((y_true == 0) & (y_pred == 0))
FP = np.sum((y_true == 0) & (y_pred == 1))
FN = np.sum((y_true == 1) & (y_pred == 0))

print("\n===== KARIŞIKLIK MATRİSİ DEĞERLERİ =====")
print("TP:", TP)
print("TN:", TN)
print("FP:", FP)
print("FN:", FN)

# 6. Performans metriklerini hesapla
accuracy = (TP + TN) / (TP + TN + FP + FN)

precision = TP / (TP + FP) if (TP + FP) > 0 else 0

recall = TP / (TP + FN) if (TP + FN) > 0 else 0

f1_score = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) > 0 else 0
)

print("\n===== MODEL PERFORMANS SONUÇLARI =====")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1_score)

# 7. Overfitting kontrolü
print("\n===== OVERFITTING KONTROLÜ =====")

if train_accuracy[-1] - val_accuracy[-1] > 0.10:
    print("Modelde aşırı öğrenme belirtisi olabilir.")
else:
    print("Belirgin bir doğruluk farkına göre aşırı öğrenme görünmüyor.")

# 8. Aşama ilk bölüm tamamlandı


# ==========================================
# 8. AŞAMA - İKİNCİ MODELİ OLUŞTUR VE KARŞILAŞTIR
# ==========================================

print("\n===== İKİNCİ MODEL EĞİTİMİ =====")

# İkinci yapay sinir ağı modelini oluştur
second_model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(X_train.shape[1],)),

    tf.keras.layers.Dense(64, activation="relu"),

    tf.keras.layers.Dense(32, activation="relu"),

    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Modeli derle
second_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# İkinci modeli eğit
second_history = second_model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# İkinci modeli test verisiyle değerlendir
second_loss, second_accuracy = second_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

# İlk ve ikinci modelin sonuçlarını karşılaştır
print("\n===== MODEL KARŞILAŞTIRMASI =====")

print("Birinci Model Test Doğruluğu:", accuracy)

print("İkinci Model Test Doğruluğu:", second_accuracy)

if second_accuracy > accuracy:
    print("\nİkinci model daha başarılı!")
elif second_accuracy < accuracy:
    print("\nBirinci model daha başarılı!")
else:
    print("\nİki modelin test doğruluğu eşit!")

# Modellerin doğruluk grafiği
plt.figure(figsize=(8, 5))

plt.bar(
    ["Birinci Model", "İkinci Model"],
    [accuracy, second_accuracy]
)

plt.title("İki Modelin Test Doğruluğu Karşılaştırması")
plt.ylabel("Accuracy")
plt.grid(axis="y")

plt.show()

print("\n===== 8. AŞAMA TAMAMLANDI =====")


# ==========================================
# 9. AŞAMA: YENİ MÜŞTERİ TAHMİNİ
# ==========================================

print("\n===== YENİ MÜŞTERİ TAHMİNİ =====")

# Kullanıcıdan müşteri bilgilerini al
print("\nLütfen müşteri bilgilerini giriniz.")

customer = {}

customer["gender"] = input("Cinsiyet (Male/Female): ")
customer["SeniorCitizen"] = int(input("65 yaş üstü mü? (0: Hayır, 1: Evet): "))
customer["Partner"] = input("Eşi/partneri var mı? (Yes/No): ")
customer["Dependents"] = input("Bakmakla yükümlü olduğu kişi var mı? (Yes/No): ")
customer["tenure"] = float(input("Abonelik süresi (ay): "))
customer["PhoneService"] = input("Telefon hizmeti var mı? (Yes/No): ")
customer["MultipleLines"] = input("Birden fazla hat var mı? (Yes/No/No phone service): ")
customer["InternetService"] = input("İnternet hizmeti (DSL/Fiber optic/No): ")
customer["OnlineSecurity"] = input("Online güvenlik (Yes/No/No internet service): ")
customer["OnlineBackup"] = input("Online yedekleme (Yes/No/No internet service): ")
customer["DeviceProtection"] = input("Cihaz koruması (Yes/No/No internet service): ")
customer["TechSupport"] = input("Teknik destek (Yes/No/No internet service): ")
customer["StreamingTV"] = input("TV yayını (Yes/No/No internet service): ")
customer["StreamingMovies"] = input("Film yayını (Yes/No/No internet service): ")
customer["Contract"] = input("Sözleşme (Month-to-month/One year/Two year): ")
customer["PaperlessBilling"] = input("Elektronik fatura (Yes/No): ")
customer["PaymentMethod"] = input("Ödeme yöntemi (Electronic check/Mailed check/Bank transfer (automatic)/Credit card (automatic)): ")
customer["MonthlyCharges"] = float(input("Aylık ücret: "))
customer["TotalCharges"] = float(input("Toplam ödenen ücret: "))

# Yeni müşteri verisini modele uygun hâle getir
new_customer = preprocessor.transform_new_customer(customer)

# TensorFlow modeli ile tahmin yap
prediction = model.predict(new_customer, verbose=0)

# Ayrılma olasılığını hesapla
churn_probability = float(prediction[0][0]) * 100

print("\n===== TAHMİN SONUCU =====")

print(f"Müşterinin ayrılma olasılığı: %{churn_probability:.2f}")

if churn_probability >= 50:
    print("Sonuç: Müşterinin ayrılma ihtimali yüksek.")
else:
    print("Sonuç: Müşterinin ayrılma ihtimali düşük.")

print("\n===== 9. AŞAMA TAMAMLANDI =====")


# ==========================================
# 10. AŞAMA: PROJEYİ TAMAMLAMA
# ==========================================

# Eğitilmiş TensorFlow modelini kaydet
model.save("customer_churn_model.keras")

print("\nModel başarıyla kaydedildi!")
print("Dosya: customer_churn_model.keras")

print("\n===== 10. AŞAMA BAŞLADI =====")

