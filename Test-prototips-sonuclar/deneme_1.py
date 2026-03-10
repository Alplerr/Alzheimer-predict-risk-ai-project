import os

# Yeni dosya yolları
depression_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\depression_dataseti_ayrilmis"
oasis_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\oasis_dataseti_ayrilmis"

# Çalışma dizinini kontrol et
print("Mevcut Çalışma Dizini:", os.getcwd())

# Depression veri setini listele
if os.path.exists(depression_path):
    print("\nDepression Dataset Klasöründeki Dosyalar:", os.listdir(depression_path))
else:
    print("\nHata: Depression dataset klasörü bulunamadı!")

# OASIS veri setini listele
if os.path.exists(oasis_path):
    print("\nOASIS Dataset Klasöründeki Dosyalar:", os.listdir(oasis_path))
else:
    print("\nHata: OASIS dataset klasörü bulunamadı!")
