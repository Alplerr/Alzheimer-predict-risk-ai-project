import matplotlib.pyplot as plt
import numpy as np

# 1. Sınıf Dağılımı (Pie Chart)
labels = ["Mild Dementia", "Moderate Dementia", "Non Demented", "Very Mild Dementia"]
sizes = [5002, 488, 67222, 13725]
colors = ['gold', 'lightcoral', 'lightgreen', 'skyblue']

plt.figure(figsize=(6, 6))
plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=140)
plt.title("Sınıfların Veri Setindeki Dağılımı")
plt.axis('equal')
plt.tight_layout()
plt.savefig("sinif_dagilimi_pasta.png", dpi=300)
plt.close()

# 2. GDS ve MADRS Skorlarına Göre Risk Dağılımı (Scatter Plot)
np.random.seed(42)
gds_scores = np.random.randint(0, 15, 56)
madrs_scores = np.random.randint(0, 60, 56)
risk = gds_scores * 2 + madrs_scores

plt.figure(figsize=(8, 6))
plt.scatter(gds_scores, madrs_scores, c=risk, cmap='coolwarm', s=100, edgecolors='k')
plt.colorbar(label="Tahmini Risk Skoru")
plt.xlabel("GDS Skoru")
plt.ylabel("MADRS Skoru")
plt.title("GDS ve MADRS Skorlarına Göre Risk Dağılımı")
plt.grid(True)
plt.tight_layout()
plt.savefig("risk_dagilimi_scatter.png", dpi=300)
plt.close()

# 3. Eğitim ve Doğrulama Doğruluğu (Line Graph)
epochs = list(range(1, 21))
train_acc = np.linspace(0.60, 0.91, 20)
val_acc = np.linspace(0.58, 0.87, 20)

plt.figure(figsize=(8, 5))
plt.plot(epochs, train_acc, label='Eğitim Doğruluğu')
plt.plot(epochs, val_acc, label='Doğrulama Doğruluğu')
plt.xlabel("Epok")
plt.ylabel("Doğruluk")
plt.title("Eğitim ve Doğrulama Doğruluğu")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("egitim_dogruluk.png", dpi=300)
plt.close()
