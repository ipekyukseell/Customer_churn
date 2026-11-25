# Customer Churn Prediction – Müşteri Kaybı Tahmini

## 🇹🇷 Türkçe

### Proje Hakkında

Bu proje, telekomünikasyon sektöründeki müşterilerin aboneliklerini iptal etme (Customer Churn) olasılıklarını tahmin etmek amacıyla geliştirilmiştir.

Proje kapsamında müşteri verileri analiz edilmiş, veri ön işleme adımları uygulanmış ve TensorFlow kullanılarak yapay sinir ağı modeli oluşturulmuştur.

### Projenin Amacı

Müşteri davranışlarını analiz ederek aboneliğini iptal etme ihtimali bulunan müşterileri önceden tahmin etmek ve müşteri kaybını azaltmaya yönelik veri odaklı kararlar alınmasına yardımcı olmak.

### Kullanılan Teknolojiler

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TensorFlow
- Keras

### Veri Seti

Projede Kaggle üzerinde bulunan **Telco Customer Churn** veri seti kullanılmıştır.

- 7043 satır
- 21 sütun

Veri seti; müşterilerin abonelik süreleri, ödeme bilgileri, sözleşme türleri ve hizmet tercihleri gibi özellikleri içermektedir.

### Proje Aşamaları

1. Veri setinin yüklenmesi ve incelenmesi
2. Veri temizleme işlemleri
3. Keşifsel veri analizi ve görselleştirme
4. Veri yükleme sınıfının oluşturulması
5. Veri yükleme işlemlerinin düzenlenmesi
6. Veri ön işleme ve eğitim-test ayrımı
7. TensorFlow ile yapay sinir ağı oluşturulması ve eğitilmesi
8. Model performansının analiz edilmesi ve modellerin karşılaştırılması
9. Yeni müşteri bilgileriyle tahmin yapılması
10. Modelin kaydedilmesi ve proje raporunun hazırlanması

### Yapay Sinir Ağı Mimarisi

Projede TensorFlow ve Keras kullanılarak üç katmanlı bir yapay sinir ağı oluşturulmuştur.

- İlk gizli katman: 32 nöron (ReLU)
- İkinci gizli katman: 16 nöron (ReLU)
- Çıkış katmanı: 1 nöron (Sigmoid)

Model eğitiminde kullanılan parametreler:

- Optimizer: Adam
- Loss Function: Binary Crossentropy
- Epoch: 30
- Batch Size: 32

### Model Sonuçları

İki farklı yapay sinir ağı modeli karşılaştırılmıştır.

| Model | Test Doğruluğu |
|---|---:|
| Birinci Model (32-16 nöron) | %79,56 |
| İkinci Model (64-32 nöron) | %78,99 |

Test doğruluğu sonuçlarına göre birinci model daha başarılı sonuç vermiştir.

### Yeni Müşteri Tahmini

Eğitilen model kullanılarak terminal üzerinden yeni müşteri bilgileri alınabilmektedir.

Müşterinin özellikleri modele aktarılır ve aboneliğini iptal etme olasılığı yüzde olarak tahmin edilir.

### Model Dosyası

Eğitilen model `customer_churn_model.keras` adıyla kaydedilmiştir.

---

## 🇬🇧 English

### About the Project

This project was developed to predict the probability of customer churn in the telecommunications industry.

Customer data was analyzed, preprocessing operations were performed, and an artificial neural network model was developed using TensorFlow.

### Project Objective

The main objective is to analyze customer behavior, identify customers who are likely to cancel their subscriptions, and support data-driven decisions to reduce customer churn.

### Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TensorFlow
- Keras

### Dataset

The project uses the **Telco Customer Churn** dataset available on Kaggle.

- 7,043 rows
- 21 columns

The dataset includes customer information such as subscription duration, payment details, contract types, and service preferences.

### Project Workflow

1. Loading and exploring the dataset
2. Data cleaning
3. Exploratory data analysis and visualization
4. Creating the data loading class
5. Organizing data loading operations
6. Data preprocessing and train-test splitting
7. Building and training an artificial neural network with TensorFlow
8. Evaluating model performance and comparing models
9. Predicting churn for new customers
10. Saving the model and preparing project documentation

### Neural Network Architecture

A three-layer artificial neural network was developed using TensorFlow and Keras.

- First hidden layer: 32 neurons (ReLU)
- Second hidden layer: 16 neurons (ReLU)
- Output layer: 1 neuron (Sigmoid)

Training parameters:

- Optimizer: Adam
- Loss Function: Binary Crossentropy
- Epochs: 30
- Batch Size: 32

### Model Results

Two different neural network models were compared.

| Model | Test Accuracy |
|---|---:|
| First Model (32-16 neurons) | 79.56% |
| Second Model (64-32 neurons) | 78.99% |

Based on test accuracy, the first model achieved better results.

### New Customer Prediction

The trained model can receive new customer information through the terminal.

Customer features are processed and passed to the model to estimate the probability of subscription cancellation as a percentage.

### Model File

The trained model is saved as `customer_churn_model.keras`.S