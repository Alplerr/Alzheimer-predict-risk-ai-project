from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
import datetime

app = Flask(__name__)  # Flask uygulamasını başlatıyoruz

UPLOAD_FOLDER = "uploads"  # Yüklenen dosyaların kaydedileceği klasör adı
if not os.path.exists(UPLOAD_FOLDER):  # Eğer uploads klasörü yoksa
    os.makedirs(UPLOAD_FOLDER)  # Klasörü oluştur

# Eğitilmiş modeli belirtilen yoldan yüklüyoruz
model_path = r"C:\Users\MONSTER\Desktop\yapay zeka modeli-1\dataset\alzheimer_depresyon_model.h5"
model = load_model(model_path)

# GDS (Geriatrik Depresyon Ölçeği) skorunu hesaplayan fonksiyon
def hesapla_gds_score(form):
    score = 0
    # GDS sorularında 1,5,7,11,13 numaralı sorularda 'hayır' cevabı 1 puan
    pozitif_sorular = [1, 5, 7, 11, 13]
    for i in range(1, 16):  # 15 soru var
        cevap = form.get(f"gds_{i}", "").lower()  # Formdan cevabı al, küçük harfe çevir
        if i in pozitif_sorular:
            if cevap == "hayır":  # Pozitif sorularda 'hayır' puan kazandırır
                score += 1
        else:
            if cevap == "evet":  # Diğer sorularda 'evet' puan kazandırır
                score += 1
    return score

# MADRS (Montgomery-Åsberg Depression Rating Scale) skorunu hesaplayan fonksiyon
def hesapla_madrs_score(form):
    score = 0
    for i in range(1, 11):  # 10 soru var
        try:
            cevap = int(form.get(f"madrs_{i}", "0"))  # Formdan integer cevap al, yoksa 0
            score += cevap  # Topla
        except:
            pass  # Hata varsa o soruyu atla
    return score

# Ana sayfa, formun gösterildiği sayfa
@app.route("/")
def index():
    return render_template("form.html")  # form.html dosyasını render et

# /hesapla route'u, form gönderildiğinde çalışır
@app.route("/hesapla", methods=["POST"])
def hesapla():
    if "mri" not in request.files:  # Eğer MRI dosyası yüklenmemişse
        return "MRI görüntüsü eksik!"

    mri_file = request.files["mri"]  # MRI dosyasını al
    # Dosya adını zaman damgası ile benzersiz yap
    filename = datetime.datetime.now().strftime("%Y%m%d%H%M%S") + "_" + mri_file.filename
    filepath = os.path.join(UPLOAD_FOLDER, filename)  # Kaydedilecek yol
    mri_file.save(filepath)  # Dosyayı kaydet

    try:
        # Görüntüyü 128x128 boyutunda yükle
        img = load_img(filepath, target_size=(128, 128))
        img = img_to_array(img) / 255.0  # Piksel değerlerini normalize et (0-1 arası)
        img = np.expand_dims(img, axis=0)  # Model için batch boyutu ekle (4 boyutlu)
    except:
        return "Görüntü işlenemedi!"  # Görüntü işlenemezse hata mesajı

    try:
        # Formdan GDS ve MADRS skorlarını hesapla
        gds_score = hesapla_gds_score(request.form)
        madrs_score = hesapla_madrs_score(request.form)
        # Skorları normalize et (maksimum puana böl)
        gds_norm = gds_score / 15.0
        madrs_norm = madrs_score / 60.0
        scores = np.array([[gds_norm, madrs_norm]])  # Model inputu için array oluştur
    except:
        return "Depresyon skorları hatalı veya eksik!"

    try:
        # Modelin MRI görüntüsünden tahmini (%50 ağırlık)
        mri_pred = model.predict(img)[0]
        # GDS ve MADRS skorlarının toplam ağırlığı %50 (yani %25 + %25)
        weighted_scores = np.array([gds_norm * 0.25 + madrs_norm * 0.25] * 4)
        # Final tahmin, MRI ve skorların ağırlıklı toplamı
        final_pred = (mri_pred * 0.5) + weighted_scores
        class_idx = np.argmax(final_pred)  # En yüksek olasılığa sahip sınıf
        confidence = round(float(np.max(final_pred)) * 100, 2)  # Yüzde güven skoru
    except Exception as e:
        return f"Model tahmin hatası: {e}"

    # Modelin tahmin ettiği sınıflar
    classes = ['Mild Dementia', 'Moderate Dementia', 'Non Demented', 'Very Mild Dementia']
    result = classes[class_idx]  # Sınıf ismini al

    # Sonuçları HTML formatında kullanıcıya göster
    return f"""
    <h2>Tahmin: {result}</h2>
    <p>Güven: %{confidence}</p>
    <p>GDS Skoru: {gds_score} / 15</p>
    <p>MADRS Skoru: {madrs_score} / 60</p>
    <p>Yüklenen Görüntü: {filename}</p>
    <br><a href='/'>Yeni test yap</a>
    """

if __name__ == "__main__":
    app.run(debug=True)  # Uygulamayı debug modda başlat
