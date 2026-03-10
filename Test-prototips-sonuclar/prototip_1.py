import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

# Veri seti yolları
depression_data_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\depression_dataseti_ayrilmis\data\scores.csv"
oasis_data_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\oasis_dataseti_ayrilmis\Data"

# OASIS Dataset için veri artırma (MRI görüntüleri)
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

# Depression Dataset için veri yükleme
if os.path.exists(depression_data_path):
    depression_scores = pd.read_csv(depression_data_path)  
    print("Depresyon veri kümesi yüklendi. Kişi sayısı:", len(depression_scores))
else:
    print("Hata: Depresyon veri kümesi dosyası bulunamadı!")

# OASIS MRI verileri için veri yükleme
if os.path.exists(oasis_data_path):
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
else:
    print("Hata: OASIS veri seti klasörü bulunamadı!")

# CNN Modeli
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

# Modeli derleme
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Modeli eğitme 
if os.path.exists(oasis_data_path):
    history = model.fit(
        train_generator_oasis,
        epochs=20,
        validation_data=val_generator_oasis
    )

    # Modeli kaydetme
    model.save('alzheimer_depresyon_model.h5')

    # Eğitim ve doğruluk grafikleri
    plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
    plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
    plt.xlabel('Epok')
    plt.ylabel('Doğruluk')
    plt.legend()
    plt.show()
else:
    print("Model eğitimi başarısız: OASIS veri seti bulunamadı!")

# Depresyon verileriyle analiz (Özet İstatistikler)
if os.path.exists(depression_data_path):
    print(depression_scores.describe())
model.save('alzheimer_depresyon_model.h5')
