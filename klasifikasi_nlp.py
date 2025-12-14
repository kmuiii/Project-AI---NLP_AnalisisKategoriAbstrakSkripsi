import pandas as pd
import numpy as np
import re
import pickle
import warnings
from statistics import median

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

import seaborn as sns
import matplotlib.pyplot as plt

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

warnings.filterwarnings('ignore')

# LOAD DATASET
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

# FILTER KATEGORI MINIMAL
def filter_categories(df, min_samples=10):
    print("\n" + "=" * 60)
    print(f"FILTER KATEGORI (min {min_samples} sampel)")
    print("=" * 60)

    counts = df["kategori"].value_counts()
    allowed = counts[counts >= min_samples].index
    dropped = counts[counts < min_samples]

    if len(dropped) > 0:
        print("\nKategori yang dibuang:")
        print(dropped)

    df = df[df["kategori"].isin(allowed)].reset_index(drop=True)

    print("\nKategori tersisa:")
    print(df["kategori"].value_counts())

    return df

# UNDERSAMPLING OTOMATIS
def auto_undersample(df, strategy='median', max_per_class=None, random_state=42):
    print("\n" + "=" * 60)
    print("AUTOMATIC UNDERSAMPLING")
    print("=" * 60)

    counts = df['kategori'].value_counts()

    if strategy == 'median':
        target = int(median(counts.values))
    elif strategy == 'min':
        target = int(counts.min())
    else:
        target = max_per_class

    if max_per_class is not None:
        target = min(target, max_per_class)

    print(f"\nTarget undersample per kategori = {target}")

    sampled_list = []
    for kategori, jumlah in counts.items():
        df_cat = df[df['kategori'] == kategori]

        if jumlah > target:
            df_cat = df_cat.sample(n=target, random_state=random_state)
            print(f" - {kategori}: {jumlah} → {target}")
        else:
            print(f" - {kategori}: {jumlah} → keep")

        sampled_list.append(df_cat)

    df_balanced = pd.concat(sampled_list).reset_index(drop=True)

    print("\nDistribusi setelah undersampling:")
    print(df_balanced['kategori'].value_counts())

    return df_balanced

# PREPROCESSING TEKS
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def sastrawi_clean(text):
    stop_factory = StopWordRemoverFactory()
    stopword_remover = stop_factory.create_stop_word_remover()

    stem_factory = StemmerFactory()
    stemmer = stem_factory.create_stemmer()

    text = stopword_remover.remove(text)
    text = stemmer.stem(text)

    return text

def apply_preprocessing(df):
    print("\n" + "=" * 60)
    print("PREPROCESSING")
    print("=" * 60)

    cleaned_list = []

    for i, abstrak in enumerate(df["abstrak"], 1):
        clean = preprocess_text(abstrak)
        clean = sastrawi_clean(clean)
        cleaned_list.append(clean)

        if i % 100 == 0:
            print(f"Diproses: {i}/{len(df)}")

    df["cleaned_text"] = cleaned_list

    return df

# TEXT VECTORIZATION
def vectorize(df, max_words=5000, max_len=200):
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(df["cleaned_text"])

    seqs = tokenizer.texts_to_sequences(df["cleaned_text"])
    padded = pad_sequences(seqs, maxlen=max_len, padding="post")

    return padded, tokenizer

# ENCODING LABEL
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

# SPLIT DATA
def split_data(X, y, test_size=0.2, random_state=42):
    print("\n" + "=" * 60)
    print("SPLIT DATA")
    print("=" * 60)

    y_labels = np.argmax(y, axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y_labels
    )

    print(f"\nPembagian data:")
    print(f"  Training: {X_train.shape[0]} sampel ({(1-test_size)*100:.0f}%)")
    print(f"  Testing: {X_test.shape[0]} sampel ({test_size*100:.0f}%)")

    return X_train, X_test, y_train, y_test


# BUILD MODEL
def build_model(vocab_size=5000, embedding_dim=EMBEDDING_DIM, max_len=200, num_classes=6, label_smoothing=0.1):
    print("\n" + "=" * 60)
    print("MEMBANGUN MODEL")
    print("=" * 60)
    
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_len),
        LSTM(128, dropout=0.2, recurrent_dropout=0.2),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)

    model.compile(
        optimizer='adam',
        loss=loss_fn,
        metrics=['accuracy']
    )

    print("\nArsitektur Model:")
    model.summary()
    
    return model

# TRAIN MODEL
def train_model(model, X_train, y_train, X_test, y_test, epochs=25, batch_size=32):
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

# EVALUASI MODEL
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

# SIMPAN MODEL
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

# MAIN PROGRAM
def main():
    print("\n" + "=" * 60)
    print("  PROGRAM KLASIFIKASI TOPIK SKRIPSI INFORMATIKA")
    print("=" * 60 + "\n")
    
    # Hyperparameters
    MAX_WORDS = 5000
    MAX_LEN = 200
    EMBEDDING_DIM = 256
    EPOCHS = 10
    BATCH_SIZE = 32
    MIN_SAMPLES = 10 
    
    # 1. Load dataset
    df = load_dataset('dataset_skripsi.csv')
    
    # 2. FILTER KATEGORI (SEBELUM PREPROCESSING!)
    df = filter_categories(df, min_samples=MIN_SAMPLES)
    
    # 3. Undersampling
    df = auto_undersample(df, strategy="median", max_per_class=None)

    # 4. Preprocessing
    df = apply_preprocessing(df)
    
    # 5. Vectorization
    X, tokenizer = vectorize(df, max_words=MAX_WORDS, max_len=MAX_LEN)
    
    # 7. Encoding labels
    y, label_encoder = encode_labels(df['kategori'])
    
    # 8. Split data
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 9. Build model
    num_classes = len(label_encoder.classes_)
    model = build_model(
        vocab_size=MAX_WORDS, 
        embedding_dim=EMBEDDING_DIM, 
        max_len=MAX_LEN, 
        num_classes=num_classes
    )
    
    # 10. Train model
    history = train_model(model, X_train, y_train, X_test, y_test, epochs=EPOCHS, batch_size=BATCH_SIZE)
    
    # 11. Evaluasi
    plot_training_history(history)
    evaluate_model(model, X_test, y_test, label_encoder)
    
    # 12. Simpan model
    save_model_and_tokenizer(model, tokenizer, label_encoder)
    
    print("\n" + "=" * 80)
    print("PROGRAM SELESAI")
    print("=" * 80 + "\n")

# RUN MAIN
if __name__ == "__main__":
    main()