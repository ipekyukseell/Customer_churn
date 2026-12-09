"""Veri setinin şeması: sütun adları, izin verilen kategoriler ve sayısal sınırlar.

Ön işleme, girdi doğrulama ve tahmin aynı tanımları buradan okur,
böylece eğitim ve tahmin sırasında aynı sütunlar kullanılır.
"""

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

# Sayısal özellikler ve geçerli aralıkları (min, max)
NUMERIC_RULES = {
    "SeniorCitizen": (0, 1),
    "tenure": (0, 240),            # ay
    "MonthlyCharges": (0, 10_000),
    "TotalCharges": (0, 1_000_000),
}
NUMERIC_FEATURES = list(NUMERIC_RULES)

# Kategorik özellikler ve izin verilen değerler
CATEGORICAL_OPTIONS = {
    "gender": ["Male", "Female"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
CATEGORICAL_FEATURES = list(CATEGORICAL_OPTIONS)

# İnternet hizmetine bağlı ek hizmetler
INTERNET_ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
