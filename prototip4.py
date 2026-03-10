import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, concatenate
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import os
import matplotlib.pyplot as plt
import numpy as np

# Veri seti yolları
oasis_data_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\oasis_dataseti_ayrilmis\Data"
depression_scores_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\depression_dataseti_ayrilmis\data\scores.csv"

# --- GÖRÜNTÜ VERİLERİ İÇİN ---
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    oasis_data_path,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    oasis_data_path,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# --- DEPRESYON SKORLARI YÜKLEME ---
import pandas as pd
dep_scores = pd.read_csv(depression_scores_path)

# Depresyon skorlarını normalize edelim
dep_scores['gds_norm'] = dep_scores['gds_score'] / 15.0  # 15 soru varsayımı
dep_scores['madrs_norm'] = dep_scores['madrs_score'] / 60.0  # maksimum 60 puan varsayımı



# --- MODEL TANIMI ---

# Görüntü girişi
input_img = Input(shape=(128, 128, 3))

x = Conv2D(32, (3,3), activation='relu')(input_img)
x = MaxPooling2D(2,2)(x)
x = Conv2D(64, (3,3), activation='relu')(x)
x = MaxPooling2D(2,2)(x)
x = Conv2D(128, (3,3), activation='relu')(x)
x = MaxPooling2D(2,2)(x)
x = Flatten()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)

# Depresyon skorları girişi (2 özellik: gds_norm, madrs_norm)
input_scores = Input(shape=(2,))
y = Dense(16, activation='relu')(input_scores)
y = Dense(32, activation='relu')(y)

# İki giriş birleştiriliyor
combined = concatenate([x, y])
z = Dense(64, activation='relu')(combined)
z = Dropout(0.5)(z)
output = Dense(4, activation='softmax')(z)

model = Model(inputs=[input_img, input_scores], outputs=output)

model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# --- Veri besleme için basit generator (görüntü + skor) ---

def combined_generator(image_generator, dep_scores_df):
    while True:
        imgs, labels = next(image_generator)
        # Burada dep_scores_df ile görüntülerin sıralı uyumu varsayılıyor
        # Gerçek projede dosya isimlerine göre eşleştirme şart
        batch_size = imgs.shape[0]
        # Basitçe ilk batch_size satırından skorları alıyoruz (
        scores = dep_scores_df[['gds_norm', 'madrs_norm']].values[:batch_size]
        yield [imgs, scores], labels

train_combined_gen = combined_generator(train_gen, dep_scores)
val_combined_gen = combined_generator(val_gen, dep_scores)

# Modeli eğit (örnek 5 epoch)
history = model.fit(
    train_combined_gen,
    steps_per_epoch=len(train_gen),
    epochs=5,
    validation_data=val_combined_gen,
    validation_steps=len(val_gen)
)

# Kaydet
model.save('alzheimer_depresyon_model_multiinput.h5')

# Eğitim doğruluğunu grafikle
plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
plt.xlabel('Epoch')
plt.ylabel('Doğruluk')
plt.legend()
plt.show()
