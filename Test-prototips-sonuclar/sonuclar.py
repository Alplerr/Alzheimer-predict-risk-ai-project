import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# Model dosya yolu (eğitilmiş modelin kayıtlı olduğu yer)
model_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\alzheimer_depresyon_model.h5"
model = load_model(model_path)  # Modeli yükle

# Test veri setinin ana dizini (alt klasörlerde sınıflar var)
test_base_dir = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\oasis_dataseti_ayrilmis\Data"

# Modelin çıktısıyla eşleşen sınıf isimleri
classes = ['Mild Dementia', 'Moderate Dementia', 'Non Demented', 'Very Mild Dementia']

# Görüntüleri modele uygun hale getirmek için ön işleme fonksiyonu
def preprocess_image(image_path):
    img = load_img(image_path, target_size=(128, 128))  # Resmi 128x128 boyutuna getir (model input boyutu)
    img = img_to_array(img) / 255.0  # Piksel değerlerini 0-1 arası normalize et
    img = np.expand_dims(img, axis=0)  # Batch boyutu ekle, (1, 128, 128, 3) şekline getir
    return img

# Test veri setini klasörlerden okuyup, görüntüleri ve etiketleri yükleyen fonksiyon
def load_test_data(base_dir, classes):
    X = []  # Görüntü verileri burada tutulacak
    y = []  # Etiketler burada tutulacak

    for idx, class_name in enumerate(classes):  # Her sınıf için
        class_dir = os.path.join(base_dir, class_name)  # Sınıfın klasör yolu

        if not os.path.exists(class_dir):  # Klasör yoksa uyarı ver ve devam et
            print(f"Uyarı: {class_dir} klasörü bulunamadı!")
            continue

        files = os.listdir(class_dir)  # Klasördeki dosyaları listele
        for file in files:
            image_path = os.path.join(class_dir, file)  # Görüntünün tam yolu
            try:
                img = preprocess_image(image_path)  # Görüntüyü işle
                X.append(img)  # Görüntüyü listeye ekle
                y.append(idx)  # İlgili sınıfın indexini etiket olarak ekle
            except Exception as e:  # Eğer hata çıkarsa dosya ve hata mesajı yazdır
                print(f"Hata {image_path} yüklenirken: {e}")

    if not X:  # Hiç görüntü yüklenmediyse hata fırlat
        raise Exception("Hiç test verisi bulunamadı!")

    X = np.vstack(X)  # Liste halindeki görüntüleri tek bir numpy dizisine dönüştür (batch olarak)
    y = np.array(y)  # Etiket listesini numpy dizisine dönüştür
    return X, y  # Görüntü ve etiket dizilerini döndür

# Programın ana çalışma fonksiyonu
def main():
    print("Test verisi yükleniyor...")
    X_test, y_test = load_test_data(test_base_dir, classes)  # Test verisini yükle
    print(f"Toplam test örneği: {len(y_test)}")

    print("Model tahminleri hesaplanıyor...")
    y_pred_probs = model.predict(X_test)  # Modelin test verisi üzerindeki tahmin olasılıkları
    y_pred = np.argmax(y_pred_probs, axis=1)  # En yüksek olasılığa sahip sınıfı seç

    # Performans metriklerini hesapla
    acc = accuracy_score(y_test, y_pred)  # Doğruluk (accuracy)
    f1 = f1_score(y_test, y_pred, average='weighted')  # Ağırlıklı F1 skoru
    cm = confusion_matrix(y_test, y_pred)  # Confusion matrix (karışıklık matrisi)

    # Sonuçları yazdır
    print(f"\nDoğruluk (Accuracy): {acc:.4f}")
    print(f"F1 Skoru (Weighted): {f1:.4f}")
    print("\nSınıflandırma Raporu:\n")
    print(classification_report(y_test, y_pred, target_names=classes))  # Detaylı sınıf bazlı rapor
    print("Confusion Matrix:\n")
    print(cm)

# Bu dosya doğrudan çalıştırıldığında main fonksiyonunu çağır
if __name__ == "__main__":
    main()
