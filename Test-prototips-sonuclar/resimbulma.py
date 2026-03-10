import pandas as pd

depression_data_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\depression_dataseti_ayrilmis\data\scores.csv"
depression_scores = pd.read_csv(depression_data_path)

print(depression_scores.columns)  # Sütun isimlerini gösterir
print(depression_scores.head())   # İlk 5 satırı gösterir
