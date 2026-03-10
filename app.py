from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import mysql.connector
import os
import datetime

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = load_model("dataset/alzheimer_depresyon_model.h5")

@app.route("/")
def index():
    return render_template("form.html")

@app.route("/hesapla", methods=["POST"])
def hesapla():
    # 1. MRI görüntüsünü al
    if "mri" not in request.files:
        return "MRI görüntüsü eksik!"
    mri_file = request.files["mri"]
    filename = datetime.datetime.now().strftime("%Y%m%d%H%M%S") + "_" + mri_file.filename
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    mri_file.save(filepath)

    # 2. Görüntüyü AI modeli için hazırla
    try:
        img = load_img(filepath, target_size=(128, 128))
        img = img_to_array(img) / 255.0
        img = np.expand_dims(img, axis=0)
    except:
        return "Görüntü işlenemedi!"

    # 3. GDS skorunu topla (15 soru, evet=1, hayır=0)
    try:
        gds_score = sum(int(request.form.get(f"gds_{i}")) for i in range(1, 16))
        gds_norm = gds_score / 15
    except:
        return "GDS form verisi hatalı veya eksik!"

    # 4. MADRS skorunu topla (10 soru, 0-6 arası)
    try:
        madrs_score = sum(int(request.form.get(f"madrs_{i}")) for i in range(1, 11))
        madrs_norm = madrs_score / 60  # maksimum 60 puan
    except:
        return "MADRS form verisi hatalı veya eksik!"

    # 5. AI modeli ile tahmin yap
    try:
        # Modelin girişleri img, gds_norm, madrs_norm olabilir.
        prediction = model.predict([img, np.array([[gds_norm]]), np.array([[madrs_norm]])])
        ai_risk = round(float(prediction[0][0]) * 100, 2)
    except Exception as e:
        return f"Model tahmin hatası: {e}"

    # 6. Risk seviyesi belirle
    if ai_risk < 41:
        risk_seviye = "Düşük"
    elif ai_risk <= 60:
        risk_seviye = "Orta"
    else:
        risk_seviye = "Yüksek"

    # 7. Veritabanına kaydet
    try:
        db = mysql.connector.connect(
            host="localhost",
            user="root",
            password="Password1081",  
            database="alzheimer_ai_db"
        
        )
        
        cursor = db.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS kayitlar (
                id INT AUTO_INCREMENT PRIMARY KEY,
                filename VARCHAR(255),
                gds_score INT,
                madrs_score INT,
                risk_orani FLOAT,
                risk_seviye VARCHAR(20),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("""
            INSERT INTO kayitlar (filename, gds_score, madrs_score, risk_orani, risk_seviye)
            VALUES (%s, %s, %s, %s, %s)
        """, (filename, gds_score, madrs_score, ai_risk, risk_seviye))
        db.commit()
        cursor.close()
        db.close()
    except Exception as e:
        return f"Veritabanı hatası: {e}"

    # 8. Sonucu göster
    return f"""
    <h2>AI Tahminine Göre Alzheimer Risk Oranı: %{ai_risk}</h2>
    <p>Risk Seviyesi: <strong>{risk_seviye}</strong></p>
    <p>GDS Skoru: {gds_score} / 15</p>
    <p>MADRS Skoru: {madrs_score} / 60</p>
    <p>Yüklenen Görüntü: {filename}</p>
    <br><a href='/'>Yeni test yap</a> | <a href='/admin'>Admin Paneli</a>
    """

@app.route("/admin")
def admin():
    try:
        db = mysql.connector.connect(
            host="localhost",
            user="root",
            password="Password1081",  
            database="alzheimer_ai_db"
        )
        cursor = db.cursor()
        cursor.execute("SELECT * FROM kayitlar ORDER BY created_at DESC")
        kayitlar = cursor.fetchall()
        cursor.close()
        db.close()
        return render_template("admin.html", kayitlar=kayitlar)
    except Exception as e:
        return f"<h2>Veritabanı hatası: {e}</h2>"

if __name__ == "__main__":
    app.run(debug=True)
try:
    model = load_model("dataset/alzheimer_depresyon_model.h5")
except Exception as e:
    print("Model yüklenirken hata:", e)
    import sys
    sys.exit(3)  # Veya hata kodu