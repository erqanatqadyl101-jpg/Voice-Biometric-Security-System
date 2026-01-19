import speech_recognition as sr
import librosa
import numpy as np
import pickle
import os

def parmak_izi_cikar(audio_data):
    # Sesi analiz edip matematiksel vektöre çevirir
    ses_verisi = np.frombuffer(audio_data.get_raw_data(), dtype=np.int16).astype(float)
    mfccs = librosa.feature.mfcc(y=ses_verisi, sr=16000, n_mfcc=13)
    return np.mean(mfccs.T, axis=0)

r = sr.Recognizer()
dosya_yolu = "ses_imzasi.pkl"

with sr.Microphone() as source:
    r.adjust_for_ambient_noise(source)
    
    if not os.path.exists(dosya_yolu):
        print("KAYIT MODU: Lütfen 'motosiklet' diyerek sesinizi sisteme tanıtın...")
        audio = r.listen(source)
        imza = parmak_izi_cikar(audio)
        with open(dosya_yolu, 'wb') as f:
            pickle.dump(imza, f)
        print("Sesiniz başarıyla kaydedildi! Programı tekrar çalıştırarak giriş yapabilirsiniz.")
    else:
        print("GİRİŞ MODU: Lütfen şifreyi söyleyin...")
        audio = r.listen(source)
        try:
            gelen_metin = r.recognize_google(audio, language="tr-TR")
            yeni_imza = parmak_izi_cikar(audio)
            
            # Kayıtlı imza ile karşılaştır
            with open(dosya_yolu, 'rb') as f:
                kayitli_imza = pickle.load(f)
            
            # İki ses arasındaki farkı hesapla (Öklid mesafesi)
            mesafe = np.linalg.norm(kayitli_imza - yeni_imza)
            
            if gelen_metin.lower() == "motosiklet" and mesafe < 30: # 30 eşik değeridir
                print(f"BAŞARILI! Hoş geldin. (Mesafe: {mesafe:.2f})")
            else:
                print(f"ERİŞİM REDDEDİLDİ! Ses uyuşmuyor veya yanlış şifre. (Mesafe: {mesafe:.2f})")
        except:
            print("Ses anlaşılamadı.")