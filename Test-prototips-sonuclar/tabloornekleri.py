import pandas as pd
from tabulate import tabulate

# Veri: 4 farklı model
models = ["Hedef", "Makale 1 (arXiv:1810.00523)", "Makale 2 (arXiv:2008.04024)", "Makale 3 (arXiv:2206.08826)"]

# Kriter 1: Kullanılan Veri Türü
veri_turu = ["MRI + GDS/MADRS", "MRI (T1-weighted)", "MRI (structural)", "Multimodal (MRI + genetic + clinical)"]

# Kriter 2: Model Yapısı
model_turu = ["Multi-input CNN", "3D CNN (voxel-based)", "3D ResAttNet", "Attention-based Deep Network"]

# Kriter 3: Başarım (Accuracy)
dogruluk = [91.2, 94.1, 96.5, 96.88]  # örnek veriler, güncellenebilir

# Kriter 4: Açıklanabilirlik
explainability = ["Kısmen (test skoru yorumlanabilir)", "Yok", "Var (Grad-CAM)", "Var (Cross-modal attention)"]

# Kriter 5: Pratik Kullanım
uyg_kolayligi = ["Yüksek (web arayüzü var)", "Orta", "Düşük", "Düşük"]

# Her bir tablo için ayrı DataFrame
df1 = pd.DataFrame({"Model": models, "Veri Türü": veri_turu})
df2 = pd.DataFrame({"Model": models, "Model Türü": model_turu})
df3 = pd.DataFrame({"Model": models, "Doğruluk (%)": dogruluk})
df4 = pd.DataFrame({"Model": models, "Açıklanabilirlik": explainability})
df5 = pd.DataFrame({"Model": models, "Uygulama Kolaylığı": uyg_kolayligi})

# Tabloları yazdır
print("1️⃣ Veri Türü Karşılaştırması\n")
print(tabulate(df1, headers='keys', tablefmt='fancy_grid'))

print("\n2️⃣ Model Türü Karşılaştırması\n")
print(tabulate(df2, headers='keys', tablefmt='fancy_grid'))

print("\n3️⃣ Doğruluk Karşılaştırması\n")
print(tabulate(df3, headers='keys', tablefmt='fancy_grid'))

print("\n4️⃣ Açıklanabilirlik Karşılaştırması\n")
print(tabulate(df4, headers='keys', tablefmt='fancy_grid'))

print("\n5️⃣ Uygulama Kolaylığı Karşılaştırması\n")
print(tabulate(df5, headers='keys', tablefmt='fancy_grid'))
