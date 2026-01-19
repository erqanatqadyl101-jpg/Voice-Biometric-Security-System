import customtkinter as ctk
import speech_recognition as sr
import librosa
import numpy as np
import pickle
import os

# Görünüm ayarları
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class BiyometrikSistem(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("TÜBİTAK Biyometrik Ses Güvenliği")
        self.geometry("400x300")
        
        self.label = ctk.CTkLabel(self, text="Sistem Hazır", font=("Arial", 20))
        self.label.pack(pady=40)
        
        self.btn = ctk.CTkButton(self, text="Giriş İçin Şifreyi Söyle", command=self.giris_yap)
        self.btn.pack(pady=20)
        
        self.r = sr.Recognizer()
        self.dosya_yolu = "ses_imzasi.pkl"

    def parmak_izi_cikar(self, audio_data):
        ses_verisi = np.frombuffer(audio_data.get_raw_data(), dtype=np.int16).astype(float)
        mfccs = librosa.feature.mfcc(y=ses_verisi, sr=16000, n_mfcc=13)
        return np.mean(mfccs.T, axis=0)

    def giris_yap(self):
        self.label.configure(text="Dinleniyor...", text_color="yellow")
        self.update()
        
        with sr.Microphone() as source:
            self.r.adjust_for_ambient_noise(source)
            audio = self.r.listen(source)
            
            try:
                metin = self.r.recognize_google(audio, language="tr-TR")
                yeni_imza = self.parmak_izi_cikar(audio)
                
                with open(self.dosya_yolu, 'rb') as f:
                    kayitli_imza = pickle.load(f)
                
                mesafe = np.linalg.norm(kayitli_imza - yeni_imza)
                
                if metin.lower() == "motosiklet" and mesafe < 60:
                    self.label.configure(text="ERİŞİM ONAYLANDI", text_color="green")
                else:
                    self.label.configure(text="ERİŞİM REDDEDİLDİ", text_color="red")
            except:
                self.label.configure(text="Ses Anlaşılamadı", text_color="orange")

if __name__ == "__main__":
    app = BiyometrikSistem()
    app.mainloop()