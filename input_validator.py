"""Kullanıcıdan gelen müşteri bilgilerini kontrol eder.

Negatif ücretler, geçersiz kategoriler, negatif abonelik süresi,
sayısal alanlara metin girilmesi ve birbiriyle çelişen hizmet
bilgileri (ör. internet yokken "Online güvenlik: Yes") reddedilir.
"""

import math

from schema import CATEGORICAL_OPTIONS, INTERNET_ADDONS, NUMERIC_RULES

QUESTIONS = {
    "gender": "Cinsiyet",
    "SeniorCitizen": "65 yaş üstü mü? (0: Hayır, 1: Evet)",
    "Partner": "Eşi/partneri var mı?",
    "Dependents": "Bakmakla yükümlü olduğu kişi var mı?",
    "tenure": "Abonelik süresi (ay)",
    "PhoneService": "Telefon hizmeti var mı?",
    "MultipleLines": "Birden fazla hat var mı?",
    "InternetService": "İnternet hizmeti",
    "OnlineSecurity": "Online güvenlik",
    "OnlineBackup": "Online yedekleme",
    "DeviceProtection": "Cihaz koruması",
    "TechSupport": "Teknik destek",
    "StreamingTV": "TV yayını",
    "StreamingMovies": "Film yayını",
    "Contract": "Sözleşme",
    "PaperlessBilling": "Elektronik fatura",
    "PaymentMethod": "Ödeme yöntemi",
    "MonthlyCharges": "Aylık ücret",
    "TotalCharges": "Toplam ödenen ücret",
}


class InvalidCustomerError(ValueError):
    def __init__(self, errors):
        self.errors = errors
        super().__init__("\n".join(errors))


def parse_numeric(field, value):
    """Sayısal alanı çevirir ve aralığını kontrol eder. Hata varsa ValueError."""
    low, high = NUMERIC_RULES[field]
    text = str(value).strip().replace(",", ".")
    try:
        number = float(text)
    except ValueError:
        raise ValueError(f"{field}: sayı girilmeli, '{value}' geçersiz.")

    if math.isnan(number) or math.isinf(number):
        raise ValueError(f"{field}: geçerli bir sayı girilmeli.")
    if number < low:
        raise ValueError(f"{field}: {low} değerinden küçük olamaz (girilen: {number}).")
    if number > high:
        raise ValueError(f"{field}: {high} değerinden büyük olamaz (girilen: {number}).")

    if field == "SeniorCitizen":
        if number not in (0, 1):
            raise ValueError("SeniorCitizen: yalnızca 0 veya 1 olabilir.")
        return int(number)
    return number


def parse_category(field, value):
    """Kategorik alanı büyük/küçük harf duyarsız eşleştirir ve doğru yazımı döndürür."""
    options = CATEGORICAL_OPTIONS[field]
    text = str(value).strip().lower()
    for option in options:
        if option.lower() == text:
            return option
    raise ValueError(f"{field}: '{value}' geçersiz. Seçenekler: {', '.join(options)}")


def check_consistency(customer):
    """Alanlar arasındaki mantıksal tutarlılığı kontrol eder."""
    errors = []

    if customer.get("PhoneService") == "No" and customer.get("MultipleLines") != "No phone service":
        errors.append("MultipleLines: telefon hizmeti yoksa 'No phone service' olmalı.")
    if customer.get("PhoneService") == "Yes" and customer.get("MultipleLines") == "No phone service":
        errors.append("MultipleLines: telefon hizmeti varken 'No phone service' seçilemez.")

    internet = customer.get("InternetService")
    for addon in INTERNET_ADDONS:
        value = customer.get(addon)
        if internet == "No" and value != "No internet service":
            errors.append(f"{addon}: internet hizmeti yoksa 'No internet service' olmalı.")
        if internet in ("DSL", "Fiber optic") and value == "No internet service":
            errors.append(f"{addon}: internet hizmeti varken 'No internet service' seçilemez.")

    tenure = customer.get("tenure")
    total = customer.get("TotalCharges")
    monthly = customer.get("MonthlyCharges")
    if tenure == 0 and total not in (None, 0):
        errors.append("TotalCharges: abonelik süresi 0 ise toplam ücret 0 olmalı.")
    if tenure and monthly and total is not None and total == 0 and monthly > 0:
        errors.append("TotalCharges: abonelik süresi 0'dan büyükken toplam ücret 0 olamaz.")

    return errors


def validate_customer(raw):
    """Ham müşteri sözlüğünü doğrular; temizlenmiş sözlük döndürür.

    Hataların tamamı tek seferde InvalidCustomerError ile bildirilir.
    """
    customer = {}
    errors = []

    for field in QUESTIONS:
        if field not in raw or raw[field] is None or str(raw[field]).strip() == "":
            errors.append(f"{field}: boş bırakılamaz.")
            continue
        try:
            if field in NUMERIC_RULES:
                customer[field] = parse_numeric(field, raw[field])
            else:
                customer[field] = parse_category(field, raw[field])
        except ValueError as error:
            errors.append(str(error))

    if not errors:
        errors.extend(check_consistency(customer))
    if errors:
        raise InvalidCustomerError(errors)
    return customer


def ask_customer(input_fn=input):
    """Terminalden müşteri bilgilerini alır; geçersiz girişte aynı soruyu tekrar sorar."""
    print("\nLütfen müşteri bilgilerini giriniz.")

    while True:
        customer = {}
        for field, question in QUESTIONS.items():
            if field in CATEGORICAL_OPTIONS:
                prompt = f"{question} ({'/'.join(CATEGORICAL_OPTIONS[field])}): "
            else:
                prompt = f"{question}: "

            while True:
                value = input_fn(prompt)
                try:
                    if field in NUMERIC_RULES:
                        customer[field] = parse_numeric(field, value)
                    else:
                        customer[field] = parse_category(field, value)
                    break
                except ValueError as error:
                    print(f"  Hatalı giriş -> {error}")

        consistency_errors = check_consistency(customer)
        if not consistency_errors:
            return customer

        print("\nGirilen bilgiler birbiriyle çelişiyor:")
        for error in consistency_errors:
            print(f"  - {error}")
        print("Lütfen bilgileri yeniden giriniz.")
