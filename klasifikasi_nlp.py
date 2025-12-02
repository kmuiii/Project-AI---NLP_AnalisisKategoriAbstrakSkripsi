import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. LOAD DATASET
# ============================================
def load_dataset(filepath='dataset_skripsi.csv'):
    """Membaca dataset dari file CSV"""
    print("=" * 60)
    print("MEMUAT DATASET")
    print("=" * 60)
    
    df = pd.read_csv(filepath, sep=';')
    print(f"\nTotal data: {len(df)}")
    print(f"\nKolom dataset: {df.columns.tolist()}")
    
    # Tampilkan jumlah data per kategori
    print("\nDistribusi data per kategori:")
    print(df['kategori'].value_counts())
    
    return df

# ============================================
# 2. FILTER KATEGORI (SEBELUM PREPROCESSING!)
# ============================================
def filter_categories(df, min_samples=10):
    """
    PENTING: Filter kategori yang sampelnya terlalu sedikit
    Dilakukan SEBELUM split data untuk menghindari error stratified split
    """
    print("\n" + "=" * 60)
    print("FILTER KATEGORI")
    print("=" * 60)
    
    # Hitung jumlah sampel per kategori
    category_counts = df['kategori'].value_counts()
    
    # Kategori yang tidak memenuhi syarat
    rare_categories = category_counts[category_counts < min_samples].index.tolist()
    
    if len(rare_categories) > 0:
        print(f"\nKategori dengan sampel < {min_samples}:")
        for cat in rare_categories:
            print(f"  - {cat}: {category_counts[cat]} sampel")
        
        # Filter dataset
        df_filtered = df[~df['kategori'].isin(rare_categories)].copy()
        
        print(f"\nDataset setelah filter:")
        print(f"  Total data: {len(df_filtered)}")
        print(f"  Kategori tersisa: {df_filtered['kategori'].nunique()}")
        print(f"  Data dibuang: {len(df) - len(df_filtered)}")
        
        print("\nDistribusi kategori final:")
        print(df_filtered['kategori'].value_counts())
        
        return df_filtered
    else:
        print(f"\nSemua kategori memiliki minimal {min_samples} sampel")
        return df

# ============================================
# 3. PREPROCESSING TEKS
# ============================================
def preprocess_text(text):
    """Membersihkan dan preprocessing teks bahasa Indonesia"""
    # Ubah ke huruf kecil
    text = text.lower()
    
    # Hilangkan angka
    text = re.sub(r'\d+', '', text)
    
    # Hilangkan tanda baca
    text = re.sub(r'[^\w\s]', '', text)
    
    # Hilangkan whitespace berlebih
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def apply_preprocessing(df):
    """Menerapkan preprocessing ke seluruh dataset"""
    print("\n" + "=" * 60)
    print("PREPROCESSING TEKS")
    print("=" * 60)
    
    # Inisialisasi Sastrawi
    factory_stemmer = StemmerFactory()
    stemmer = factory_stemmer.create_stemmer()
    
    factory_stopword = StopWordRemoverFactory()
    stopword_remover = factory_stopword.create_stop_word_remover()
    
    cleaned_texts = []
    
    print("\nMemproses teks...")
    total = len(df)
    for idx, text in enumerate(df['abstrak']):
        # Cleaning dasar
        cleaned = preprocess_text(text)
        
        # Hilangkan stopword
        cleaned = stopword_remover.remove(cleaned)
        
        # Stemming
        cleaned = stemmer.stem(cleaned)
        
        cleaned_texts.append(cleaned)
        
        # Progress indicator
        if (idx + 1) % 50 == 0 or (idx + 1) == total:
            print(f"Diproses: {idx + 1}/{total} abstrak ({(idx+1)/total*100:.1f}%)")
    
    df['cleaned_text'] = cleaned_texts
    print(f"\nPreprocessing selesai!")
    print(f"\nContoh hasil preprocessing:")
    print(f"Original: {df['abstrak'].iloc[0][:100]}...")
    print(f"Cleaned: {df['cleaned_text'].iloc[0][:100]}...")
    
    return df

# ============================================
# 4. TEXT VECTORIZATION
# ============================================
def vectorize_text(texts, max_words=5000, max_len=200, tokenizer=None):
    """Mengubah teks menjadi sequence angka"""
    print("\n" + "=" * 60)
    print("VEKTORISASI TEKS")
    print("=" * 60)
    
    if tokenizer is None:
        # Buat tokenizer baru
        tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
        tokenizer.fit_on_texts(texts)
        print(f"\nTokenizer dibuat dengan {len(tokenizer.word_index)} kata unik")
    
    # Ubah teks menjadi sequences
    sequences = tokenizer.texts_to_sequences(texts)
    
    # Padding sequences
    padded = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')
    
    print(f"Shape data setelah padding: {padded.shape}")
    
    return padded, tokenizer

# ============================================
# 5. ENCODING LABEL
# ============================================
def encode_labels(labels):
    """Mengubah label kategori menjadi one-hot encoding"""
    print("\n" + "=" * 60)
    print("ENCODING LABEL")
    print("=" * 60)
    
    # Label encoding
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)
    
    print(f"\nKategori yang tersedia ({len(label_encoder.classes_)}):")
    for idx, label in enumerate(label_encoder.classes_):
        print(f"  {idx}: {label}")
    
    # One-hot encoding
    categorical_labels = to_categorical(encoded_labels)
    
    print(f"\nShape label setelah one-hot encoding: {categorical_labels.shape}")
    
    return categorical_labels, label_encoder

# ============================================
# 6. SPLIT DATA
# ============================================
def split_data(X, y, test_size=0.2, random_state=42):
    """
    Membagi data menjadi training dan testing set
    
    FUNGSI SPLIT DATA:
    - Training set (80%): Untuk melatih model agar belajar pola dari data
    - Testing set (20%): Untuk menguji model pada data yang BELUM PERNAH DILIHAT
    
    Analogi: Training = belajar dari soal latihan, Testing = ujian dengan soal baru
    
    Parameter stratify memastikan proporsi kategori sama di train & test
    """
    print("\n" + "=" * 60)
    print("SPLIT DATA")
    print("=" * 60)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"\nPembagian data:")
    print(f"  Training: {X_train.shape[0]} sampel ({(1-test_size)*100:.0f}%)")
    print(f"  Testing: {X_test.shape[0]} sampel ({test_size*100:.0f}%)")
    
    return X_train, X_test, y_train, y_test

# ============================================
# 7. BANGUN MODEL
# ============================================
def build_model(vocab_size=5000, embedding_dim=128, max_len=200, num_classes=6):
    """Membangun arsitektur model LSTM"""
    print("\n" + "=" * 60)
    print("MEMBANGUN MODEL")
    print("=" * 60)
    
    model = Sequential([
        # Layer Embedding
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_len),
        
        # Layer LSTM
        LSTM(128, dropout=0.2, recurrent_dropout=0.2),
        
        # Layer Dense
        Dense(64, activation='relu'),
        Dropout(0.5),
        
        # Output layer
        Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nArsitektur Model:")
    model.summary()
    
    return model

# ============================================
# 8. TRAIN MODEL
# ============================================
def train_model(model, X_train, y_train, X_test, y_test, epochs=10, batch_size=32):
    """Melatih model dengan data training"""
    print("\n" + "=" * 60)
    print("MELATIH MODEL")
    print("=" * 60)
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        verbose=1
    )
    
    print("\nPelatihan selesai!")
    
    return history

# ============================================
# 9. EVALUASI MODEL
# ============================================
def plot_training_history(history):
    """Menampilkan grafik akurasi dan loss"""
    print("\n" + "=" * 60)
    print("VISUALISASI TRAINING")
    print("=" * 60)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot akurasi
    ax1.plot(history.history['accuracy'], label='Train Accuracy', marker='o')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', marker='s')
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Train Loss', marker='o')
    ax2.plot(history.history['val_loss'], label='Validation Loss', marker='s')
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    print("\nGrafik disimpan sebagai 'training_history.png'")
    plt.show()

def evaluate_model(model, X_test, y_test, label_encoder):
    """Evaluasi model dan tampilkan metrik"""
    print("\n" + "=" * 60)
    print("EVALUASI MODEL")
    print("=" * 60)
    
    # Prediksi
    y_pred = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    # 🔥 FIX: Pastikan labels sesuai dengan kelas yang ada di y_test
    unique_classes = np.unique(y_true_classes)
    target_names = [label_encoder.classes_[i] for i in unique_classes]
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        y_true_classes, 
        y_pred_classes,
        labels=unique_classes,
        target_names=target_names
    ))
    
    # Confusion matrix
    cm = confusion_matrix(y_true_classes, y_pred_classes, labels=unique_classes)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=target_names,
        yticklabels=target_names
    )
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("\nConfusion matrix disimpan sebagai 'confusion_matrix.png'")
    plt.show()

# ============================================
# 10. SIMPAN MODEL
# ============================================
def save_model_and_tokenizer(model, tokenizer, label_encoder):
    """Simpan model dan tokenizer ke file"""
    print("\n" + "=" * 60)
    print("MENYIMPAN MODEL")
    print("=" * 60)
    
    # Simpan model
    model.save('model_skripsi.h5')
    print("\nModel disimpan sebagai 'model_skripsi.h5'")
    
    # Simpan tokenizer
    with open('tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    print("Tokenizer disimpan sebagai 'tokenizer.pkl'")
    
    # Simpan label encoder
    with open('label_encoder.pkl', 'wb') as f:
        pickle.dump(label_encoder, f)
    print("Label encoder disimpan sebagai 'label_encoder.pkl'")

# ============================================
# MAIN PROGRAM
# ============================================
def main():
    """Fungsi utama untuk menjalankan seluruh pipeline"""
    print("\n" + "=" * 80)
    print("  PROGRAM KLASIFIKASI TOPIK SKRIPSI INFORMATIKA")
    print("=" * 80)
    
    # Hyperparameters
    MAX_WORDS = 5000
    MAX_LEN = 200
    EMBEDDING_DIM = 128
    EPOCHS = 10
    BATCH_SIZE = 32
    MIN_SAMPLES = 10  # Minimal sampel per kategori
    
    # 1. Load dataset
    df = load_dataset('dataset_skripsi.csv')
    
    # 2. FILTER KATEGORI (SEBELUM PREPROCESSING!)
    df = filter_categories(df, min_samples=MIN_SAMPLES)
    
    # 3. Preprocessing
    df = apply_preprocessing(df)
    
    # 4. Vectorization
    X, tokenizer = vectorize_text(df['cleaned_text'], max_words=MAX_WORDS, max_len=MAX_LEN)
    
    # 5. Encoding labels
    y, label_encoder = encode_labels(df['kategori'])
    
    # 6. Split data
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # 7. Build model
    num_classes = len(label_encoder.classes_)
    model = build_model(
        vocab_size=MAX_WORDS, 
        embedding_dim=EMBEDDING_DIM, 
        max_len=MAX_LEN, 
        num_classes=num_classes
    )
    
    # 8. Train model
    history = train_model(model, X_train, y_train, X_test, y_test, epochs=EPOCHS, batch_size=BATCH_SIZE)
    
    # 9. Evaluasi
    plot_training_history(history)
    evaluate_model(model, X_test, y_test, label_encoder)
    
    # 10. Simpan model
    save_model_and_tokenizer(model, tokenizer, label_encoder)
    
    print("\n" + "=" * 80)
    print("PROGRAM SELESAI")
    print("=" * 80 + "\n")

# ============================================
# JALANKAN PROGRAM
# ============================================
if __name__ == "__main__":
    main()