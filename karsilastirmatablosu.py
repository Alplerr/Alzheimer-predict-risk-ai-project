import matplotlib.pyplot as plt
import numpy as np

# Etiketler
etiketler = ["Açıklanabilirlik", "Kullanım Kolaylığı", "Maliyet", "Psikolojik Veri"]

# Her modelin 0-5 ölçeğinde puanları
model1 = [1, 3, 3, 0]  # 3D CNN
model2 = [2, 1, 1, 1]  # MADDi
model3 = [1, 1, 1, 0]  # fMRI
model4 = [4, 3, 3, 0]  # ResAttNet
model5 = [3, 5, 5, 1]  # Önerilen

veriler = [model1, model2, model3, model4, model5]
etiketler_uzun = np.concatenate((etiketler, [etiketler[0]]))  # Kapanış için

# Radar için açıları hesapla
açı = np.linspace(0, 2 * np.pi, len(etiketler), endpoint=False).tolist()
açı += açı[:1]  # Kapanış

# Şekil başlat
plt.figure(figsize=(8,8))
ax = plt.subplot(111, polar=True)

# Her modelin çizimi
renkler = ["blue", "orange", "red", "purple", "green"]
isimler = ["3D CNN", "MADDi", "fMRI", "ResAttNet", "Bizim Yöntem"]

for i, veri in enumerate(veriler):
    veri += veri[:1]  # Kapanış
    ax.plot(açı, veri, label=isimler[i], linewidth=2)
    ax.fill(açı, veri, alpha=0.1)

# Ayarlar
ax.set_title("Modellerin Çoklu Kriterlere Göre Değerlendirilmesi", size=14, pad=20)
ax.set_xticks(açı[:-1])
ax.set_xticklabels(etiketler_uzun[:-1])
ax.set_yticklabels([])
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

# Kaydet
plt.savefig("sekil_radar_karsilastirma.png", dpi=300, bbox_inches='tight')
plt.show()
