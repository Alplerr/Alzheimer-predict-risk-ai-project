import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

# 📂 Dosya yolları
depression_data_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\depression_dataseti_ayrilmis\data\scores.csv"
oasis_data_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\oasis_dataseti_ayrilmis\Data"
model_save_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\alzheimer_depresyon_model.h5"

# **Depression Dataset Yükleme**
depression_scores = pd.read_csv(depression_data_path)
print("✅ Depresyon veri kümesi yüklendi. Kişi sayısı:", len(depression_scores))

# **OASIS MRI Verileri için Veri Artırma**
datagen_oasis = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

# **OASIS MRI Verilerini Yükleme**
train_generator_oasis = datagen_oasis.flow_from_directory(
    oasis_data_path,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_generator_oasis = datagen_oasis.flow_from_directory(
    oasis_data_path,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# **CNN Modeli Tanımlama**
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(4, activation='softmax')  # Mild Dementia, Moderate Dementia, Non Demented, Very Mild Dementia
])

# **Modeli Derleme**
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# **Modeli Eğitme**
history = model.fit(
    train_generator_oasis,
    epochs=10,
    validation_data=val_generator_oasis
)

# **Modeli Kaydetme**
model.save(model_save_path)
print("✅ Model başarıyla kaydedildi:", model_save_path)

# **Eğitim ve Doğruluk Grafikleri**
plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
plt.xlabel('Epok')
plt.ylabel('Doğruluk')
plt.legend()
plt.show()

# **Depresyon Verileri ile Özet İstatistikler**
print("📊 Depresyon veri kümesi istatistikleri:")
print(depression_scores.describe())

# **Modelin Kaydedildiğini Test Etme**
if os.path.exists(model_save_path):
    print("✅ Kaydedilen model bulundu! Şimdi tekrar yükleyelim...")
    
    # **Kaydedilen modeli yükle**
    loaded_model = load_model(model_save_path)
    print("✅ Model başarıyla yüklendi!")
    
    # **Model özetini yazdır**
    loaded_model.summary()

    # **Bir MRI Görüntüsü ile Tahmin Yapma**
    test_image_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\oasis_dataseti_ayrilmis\Data\test_mri.jpg"  # Test için bir MRI görüntüsü yolu
    if os.path.exists(test_image_path):
        img = image.load_img(test_image_path, target_size=(128, 128))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalizasyon

        prediction = loaded_model.predict(img_array)
        predicted_class = np.argmax(prediction)

        print(f"🧠 Model tahmini: {predicted_class}")
    else:
        print("⚠️ Test MRI görüntüsü bulunamadı, tahmin yapılamadı!")
else:
    print("⚠️ Kaydedilen model bulunamadı, lütfen tekrar eğitip kaydetmeyi deneyin!")
