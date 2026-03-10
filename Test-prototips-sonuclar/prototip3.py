import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, concatenate
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.optimizers import Adam
import pandas as pd
import numpy as np
import os

# --- Veri Yolları ---
depression_data_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\depression_dataseti_ayrilmis\data\scores.csv"
oasis_data_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\oasis_dataseti_ayrilmis\Data"

# --- GDS ve MADRS skorlarını içeren CSV dosyasını yükle ---
depression_scores = pd.read_csv(depression_data_path)

# 'label' -> 0,1,2,3 (dementia sınıfları)

# --- Görüntü boyutu ---
IMG_SIZE = (128, 128)

# --- Görüntüleri ve skorları eşleştirip numpy array'lerine dönüştürmek için fonksiyon ---
def load_data(oasis_dir, scores_df):
    images = []
    scores = []
    labels = []
    
    for idx, row in scores_df.iterrows():
        img_name = row['image_filename']
        img_path = os.path.join(oasis_dir, img_name)
        
        if os.path.exists(img_path):
            # Görüntüyü yükle ve normalize et
            img = load_img(img_path, target_size=IMG_SIZE)
            img_array = img_to_array(img) / 255.0
            
            images.append(img_array)
            scores.append([row['gds_norm'], row['madrs_norm']])
            labels.append(row['label'])
        else:
            print(f"Resim bulunamadı: {img_path}")
    
    return np.array(images), np.array(scores), np.array(labels)

# --- Veri yükleme ---
X_images, X_scores, y_labels = load_data(oasis_data_path, depression_scores)

# --- Label'ları one-hot encode et ---
y_onehot = tf.keras.utils.to_categorical(y_labels, num_classes=4)

# --- Model tanımı ---
# Görüntü girişi
image_input = Input(shape=(128, 128, 3))

x = Conv2D(32, (3,3), activation='relu')(image_input)
x = MaxPooling2D(2,2)(x)
x = Conv2D(64, (3,3), activation='relu')(x)
x = MaxPooling2D(2,2)(x)
x = Conv2D(128, (3,3), activation='relu')(x)
x = MaxPooling2D(2,2)(x)
x = Flatten()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)

# Skorlar girişi
scores_input = Input(shape=(2,))  # gds_norm, madrs_norm
y = Dense(64, activation='relu')(scores_input)
y = Dropout(0.3)(y)
y = Dense(32, activation='relu')(y)

# Birleştirme
combined = concatenate([x, y])
z = Dense(128, activation='relu')(combined)
z = Dropout(0.5)(z)
output = Dense(4, activation='softmax')(z)

model = Model(inputs=[image_input, scores_input], outputs=output)

model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# --- Model eğitimi ---
history = model.fit(
    [X_images, X_scores], y_onehot,
    epochs=20,
    batch_size=32,
    validation_split=0.2
)

# --- Model kaydet ---
model.save('alzheimer_depresyon_model_multiinput.h5')

# --- Eğitim doğruluk grafiği ---
import matplotlib.pyplot as plt

plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
plt.xlabel('Epoch')
plt.ylabel('Doğruluk')
plt.legend()
plt.show()
