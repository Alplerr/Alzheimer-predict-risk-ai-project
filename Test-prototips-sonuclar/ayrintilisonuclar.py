from sklearn.metrics import ConfusionMatrixDisplay
from tabulate import tabulate
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Sınıf isimleri
labels = ["Mild Dementia", "Moderate Dementia", "Non Demented", "Very Mild Dementia"]

# Classification raporu verileri
report_data = {
    "precision": [0.42, 0.00, 0.94, 0.46],
    "recall":    [0.36, 0.00, 0.84, 0.75],
    "f1-score":  [0.39, 0.00, 0.89, 0.58],
    "support":   [5002, 488, 67222, 13725]
}
df_report = pd.DataFrame(report_data, index=labels)

# Ek satırlar
extra_rows = pd.DataFrame({
    "precision": [None, 0.46, 0.83],
    "recall":    [None, 0.49, 0.79],
    "f1-score":  [0.79, 0.46, 0.80],
    "support":   [86437, 86437, 86437]
}, index=["accuracy", "macro avg", "weighted avg"])

# Tam tablo
df_full = pd.concat([df_report, extra_rows])

# Tablo çıktısı (print edilirse kod çıktısı gibi görünür)
table_output = tabulate(df_full, headers='keys', tablefmt='grid', showindex=True)
print(table_output)

# Heatmap (performans tablosu)
plt.figure(figsize=(8, 5))
sns.heatmap(df_report[["precision", "recall", "f1-score"]], annot=True, cmap="YlGnBu", fmt=".2f")
plt.title("Sınıf Bazında Precision, Recall ve F1-Skorları")
plt.tight_layout()
plt.savefig("performans_tablosu.png", dpi=300)
plt.close()

# Confusion matrix (görsel tablo)
conf_matrix = np.array([
    [1792, 0, 713, 2497],
    [105, 0, 12, 371],
    [1737, 0, 56427, 9058],
    [622, 0, 2742, 10361]
])

disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=labels)
fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(cmap=plt.cm.Blues, ax=ax)
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()
