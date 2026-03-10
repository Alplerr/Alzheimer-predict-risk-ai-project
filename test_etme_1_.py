import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model

# 📌 1️⃣ Veri Setini Yükle
dataset_path_X = "C:/Users/MONSTER/Desktop/yapay zeka modeli-1/dataset_images.npy"
dataset_path_y = "C:/Users/MONSTER/Desktop/yapay zeka modeli-1/dataset_labels.npy"

try:
    X = np.load(dataset_path_X)
    y = np.load(dataset_path_y)
    print(f"✅ Veri başarıyla yüklendi! Görüntü şekli: {X.shape}, Etiket şekli: {y.shape}")
except FileNotFoundError as e:
    print(f"❌ Veri yüklenemedi! Hata: {e}")
    exit()

# 📌 2️⃣ Veri Setini %80 Eğitim, %20 Test Olarak Böl
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"✅ Veri seti bölündü! Eğitim: {X_train.shape}, Test: {X_test.shape}")

# 📌 3️⃣ Modeli Yükle
model_path = "C:/Users/MONSTER/Desktop/yapay zeka modeli-1/alzheimer_depresyon_model.h5"

try:
    model = load_model(model_path)
    print("✅ Model başarıyla yüklendi!")
except FileNotFoundError as e:
    print(f"❌ Model yüklenemedi! Hata: {e}")
    exit()

# 📌 4️⃣ Modeli Test Seti Üzerinde Değerlendir
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=1)
print(f"✅ Model test edildi! Test Kaybı: {test_loss:.4f}, Test Doğruluğu: {test_acc:.4f}")
