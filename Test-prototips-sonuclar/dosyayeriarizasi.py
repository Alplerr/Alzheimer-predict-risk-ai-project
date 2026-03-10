import os

depression_data_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\depression_dataseti_ayrilmis\data\scores.csv"

if os.path.exists(depression_data_path):
    print("✅ Dosya bulundu!")
else:
    print("❌ Dosya BULUNAMADI! Lütfen dosya adını ve uzantısını kontrol et.")
