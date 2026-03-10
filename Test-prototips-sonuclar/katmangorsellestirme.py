import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing import image
from tensorflow.keras.utils import plot_model
import tensorflow as tf

# --- MODELİ OLUŞTUR ---
input_img = Input(shape=(128, 128, 3))

x = Conv2D(32, (3,3), activation='relu', name='conv1')(input_img)
x = MaxPooling2D(2,2, name='pool1')(x)
x = Conv2D(64, (3,3), activation='relu', name='conv2')(x)
x = MaxPooling2D(2,2, name='pool2')(x)
x = Conv2D(128, (3,3), activation='relu', name='conv3')(x)
x = MaxPooling2D(2,2, name='pool3')(x)
x = Flatten(name='flatten')(x)
x = Dense(256, activation='relu', name='dense1')(x)
x = Dropout(0.5, name='dropout')(x)

model = Model(inputs=input_img, outputs=x)

# --- MODEL ÖZETİ ---
model.summary()

# --- TEST GÖRÜNTÜYÜ YÜKLE ---
img_path = 'C:/Users/MONSTER/Desktop/yapay zeka modeli-1/dataset/oasis_dataseti_ayrilmis/Data/Non Demented/OAS1_0001_MR1_mpr-1_101.jpg'  # Kendi test görüntünü bu dosya adıyla koy
img = image.load_img(img_path, target_size=(128, 128))
img_tensor = image.img_to_array(img)
img_tensor = np.expand_dims(img_tensor, axis=0)
img_tensor /= 255.  # Normalizasyon

# --- ARA KATMAN ÇIKTILARI AL ---
layer_outputs = [layer.output for layer in model.layers if 'conv' in layer.name or 'pool' in layer.name]
activation_model = Model(inputs=model.input, outputs=layer_outputs)

# --- AKTİVASYONLARI HESAPLA ---
activations = activation_model.predict(img_tensor)
layer_names = [layer.name for layer in model.layers if 'conv' in layer.name or 'pool' in layer.name]

# --- HER KATMANI GÖSTER ---
for layer_name, layer_activation in zip(layer_names, activations):
    n_features = layer_activation.shape[-1]  # Kanal sayısı
    size = layer_activation.shape[1]         # Yükseklik/genişlik

    n_cols = min(n_features // 8, 8)  # Maks 8x8 grid çiz
    display_grid = np.zeros((size * n_cols, size * 8))

    for col in range(n_cols):
        for row in range(8):
            idx = col * 8 + row
            if idx >= n_features:
                break
            channel_image = layer_activation[0, :, :, idx]
            channel_image -= channel_image.mean()
            channel_image /= (channel_image.std() + 1e-5)
            channel_image *= 64
            channel_image += 128
            channel_image = np.clip(channel_image, 0, 255).astype('uint8')
            display_grid[col * size : (col + 1) * size,
                         row * size : (row + 1) * size] = channel_image

    scale = 1. / size
    plt.figure(figsize=(scale * display_grid.shape[1],
                        scale * display_grid.shape[0]))
    plt.title(f"Katman: {layer_name}")
    plt.grid(False)
    plt.imshow(display_grid, aspect='auto', cmap='viridis')
    plt.axis('off')
    plt.show()
