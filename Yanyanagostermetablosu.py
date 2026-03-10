import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# 1. Modeli yükle
model_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\alzheimer_depresyon_model.h5"
model = tf.keras.models.load_model(model_path)

# 2. Modeli bir kere dummy veri ile çalıştır (model.input oluşturmak için zorunlu)
dummy_img = np.random.random((1, 128, 128, 3)).astype(np.float32)
dummy_scores = np.random.random((1, 2)).astype(np.float32)
model.predict([dummy_img, dummy_scores])

# 3. İlk konvolüsyon ve pooling katmanlarını seç
layer_outputs = []
for layer in model.layers:
    if 'conv' in layer.name or 'pool' in layer.name:
        layer_outputs.append(layer.output)



# 5. Gerçek bir resmi yükle ve hazırla
img_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\oasis_dataseti_ayrilmis\Data\Non Demented\OAS1_0001_MR1_mpr-1_101.jpg"
img = load_img(img_path, target_size=(128, 128))
img_array = img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)  # batch dimension ekle

# 6. Ara katman çıktıları (aktivasyonlar) al

# 7. İlk konvolüsyon katmanının çıktısını al ve görselleştir (6 kanal gösteriyoruz)
first_layer_activation = activations[0]
plt.figure(figsize=(20,8))
for i in range(min(6, first_layer_activation.shape[-1])):
    plt.subplot(1, 6, i+1)
    plt.imshow(first_layer_activation[0, :, :, i], cmap='viridis')
    plt.axis('off')
plt.suptitle("İlk Conv Katmanı Aktivasyonları")
plt.show()
