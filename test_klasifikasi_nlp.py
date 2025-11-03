import re
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory


# ============================================================
# 1. PREPROCESSING TEKS
# ============================================================
def preprocess_text(text):
    """Membersihkan teks dari angka, tanda baca, dan ubah jadi huruf kecil"""
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def sastrawi_cleaning(text):
    """Membersihkan teks dengan stopword removal + stemming"""
    factory_stopword = StopWordRemoverFactory()
    stopword_remover = factory_stopword.create_stop_word_remover()
    cleaned = stopword_remover.remove(text)

    factory_stemmer = StemmerFactory()
    stemmer = factory_stemmer.create_stemmer()
    cleaned = stemmer.stem(cleaned)

    return cleaned


# ============================================================
# 2. FUNGSI UTAMA PREDIKSI
# ============================================================
def predict_new_abstract():
    """Memuat model dan melakukan prediksi terhadap input abstrak baru"""
    print("=" * 60)
    print("PROGRAM KLASIFIKASI ABSTRAK SKRIPSI INFORMATIKA (MODE UJI)")
    print("=" * 60)

    try:
        # Load model dan objek pendukung
        model = load_model("model_skripsi.h5")
        with open("tokenizer.pkl", "rb") as f:
            tokenizer = pickle.load(f)
        with open("label_encoder.pkl", "rb") as f:
            label_encoder = pickle.load(f)
    except FileNotFoundError:
        print("\nModel atau tokenizer belum ditemukan.")
        print("Silakan jalankan dulu program training: klasifikasi_skripsi.py\n")
        return

    print("\nModel dan tokenizer berhasil dimuat.")
    print("Ketik 'exit' untuk keluar dari mode prediksi.\n")

    while True:
        # Input dari user
        text = input("Masukkan abstrak baru:\n> ")
        if text.lower() == "exit":
            print("\nTerima kasih! Program selesai.\n")
            break

        # Preprocessing teks
        cleaned = preprocess_text(text)
        cleaned = sastrawi_cleaning(cleaned)

        # Ubah ke sequence dan padding
        seq = tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(seq, maxlen=200, padding='post')

        # Prediksi
        pred = model.predict(padded, verbose=0)
        predicted_class = np.argmax(pred, axis=1)[0]
        confidence = pred[0][predicted_class] * 100
        label = label_encoder.classes_[predicted_class]

        print("\nHASIL PREDIKSI")
        print("-" * 60)
        print(f"Kategori: {label}")
        print(f"Confidence: {confidence:.2f}%")
        print("\nProbabilitas per kategori:")
        for idx, lbl in enumerate(label_encoder.classes_):
            print(f"  {lbl:<30} : {pred[0][idx] * 100:.2f}%")
        print("-" * 60 + "\n")


# ============================================================
# 3. MAIN
# ============================================================
if __name__ == "__main__":
    predict_new_abstract()
