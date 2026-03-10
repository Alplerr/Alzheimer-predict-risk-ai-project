import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing import image

# --- Modeli Oluştur ---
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

# --- Test Görselini Yükle (Senin MRI resminle değiştir) ---
img_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\oasis_dataseti_ayrilmis\Data\Non Demented\OAS1_0001_MR1_mpr-1_101.jpg"
img = image.load_img(img_path, target_size=(128, 128))
img_tensor = image.img_to_array(img)
img_tensor = np.expand_dims(img_tensor, axis=0) / 255.

# --- Katman Çıktıları Modeli ---
layer_outputs = [layer.output for layer in model.layers if 'conv' in layer.name or 'pool' in layer.name]
layer_names = [layer.name for layer in model.layers if 'conv' in layer.name or 'pool' in layer.name]

activation_model = Model(inputs=model.input, outputs=layer_outputs)
activations = activation_model.predict(img_tensor)

# --- Çıktıları Kaydet ---
output_dir = "katman_gorselleri"
os.makedirs(output_dir, exist_ok=True)

for layer_name, layer_activation in zip(layer_names, activations):
    num_features = layer_activation.shape[-1]
    size = layer_activation.shape[1]

    # Sadece ilk 8 kanalı çiziyoruz
    fig, axes = plt.subplots(1, 8, figsize=(20, 5))
    fig.suptitle(f"{layer_name} çıktısı", fontsize=16)

    for i in range(8):
        ax = axes[i]
        feature_map = layer_activation[0, :, :, i]
        ax.imshow(feature_map, cmap='viridis')
        ax.axis('off')
        ax.set_title(f"Filter {i+1}")

    plt.tight_layout()
    plt.subplots_adjust(top=0.85)
    save_path = os.path.join(output_dir, f"{layer_name}.png")
    plt.savefig(save_path)
    plt.close()

print(f"Tüm katman görselleri '{output_dir}' klasörüne kaydedildi.")
