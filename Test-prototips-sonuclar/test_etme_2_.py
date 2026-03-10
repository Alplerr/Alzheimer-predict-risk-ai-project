import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split

# 📂 Dosya yolları
dataset_path = "C:/Users/MONSTER/Desktop/yapay zeka modeli-1/"
images_file = os.path.join(dataset_path, "dataset_images.npy")
labels_file = os.path.join(dataset_path, "dataset_labels.npy")
model_file = os.path.join(dataset_path, r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\alzheimer_depresyon_model.h5")


# 🔎 Model dosyası var mı?
if not os.path.exists(model_file):
    print(f"❌ Hata: Model dosyası bulunamadı! ({model_file})")
    exit()

# ✅ Kaydedilen modeli yükle
print("✅ Kaydedilen model yükleniyor...")
model = load_model(model_file)

# 📊 Veri setini yükle
if os.path.exists(images_file) and os.path.exists(labels_file):
    print("✅ Veri seti bulundu, yükleniyor...")
    X = np.load(images_file)
    y = np.load(labels_file)
else:
    print("❌ Hata: Veri seti bulunamadı!")
    exit()

# 🔀 Veri setini eğitim (%80) ve test (%20) olarak ayır
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 📉 Modeli test verisiyle doğrula
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"📊 Test Sonuçları → Kaybı: {test_loss:.4f}, Doğruluk: {test_acc:.4%}")
