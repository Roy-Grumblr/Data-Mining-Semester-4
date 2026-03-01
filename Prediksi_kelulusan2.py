"""
Prediksi_kelulusan.py
Script lengkap untuk:
- Memuat dataset 'lulus.csv' (harus berada di folder yang sama dengan script)
- Membuat label 'Kelulusan' secara otomatis berdasarkan total skor (median)
- Melatih model KNN (cari k terbaik dengan GridSearchCV)
- Menampilkan evaluasi (accuracy, confusion matrix, classification report)
- Menerima input manual lewat terminal untuk prediksi mahasiswa baru
- Semua langkah diberi komentar inline untuk penjelasan
"""

# ===================== IMPORT LIBRARY =====================
import sys
import os
import warnings
warnings.filterwarnings('ignore')  # Mengabaikan warning agar output lebih bersih

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ===================== LOAD DATA =====================
def load_data(csv_path='lulus.csv'):
    """
    Membaca file CSV dan mengembalikan DataFrame.
    Jika file tidak ditemukan, akan menampilkan error.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File '{csv_path}' tidak ditemukan. Pastikan file berada di folder yang sama dengan script.")
    df = pd.read_csv(csv_path)
    return df

# ===================== PERSIAPAN LABEL =====================
def prepare_labels(df, feature_cols):
    """
    Membuat kolom total_skor dan label 'Kelulusan' berdasarkan median.
    total_skor = jumlah semua fitur yang dipilih
    Kelulusan = 1 jika total_skor >= median, 0 jika < median
    """
    # Cek apakah semua kolom fitur ada
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Kolom fitur berikut tidak ditemukan di dataset: {missing}")
    
    # Hitung total skor
    df['total_skor'] = df[feature_cols].sum(axis=1)
    median_skor = df['total_skor'].median()

    # Buat label Kelulusan
    df['Kelulusan'] = (df['total_skor'] >= median_skor).astype(int)
    return df, median_skor

# ===================== TRAIN KNN =====================
def train_knn(X, y, cv=5, k_range=range(1, 11), random_state=42):
    """
    Mencari k terbaik untuk KNN menggunakan GridSearchCV.
    X = fitur, y = label
    k_range = range nilai k yang dicoba
    cv = jumlah fold cross-validation
    """
    knn = KNeighborsClassifier()
    param_grid = {'n_neighbors': list(k_range)}
    grid = GridSearchCV(knn, param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
    grid.fit(X, y)

    best_k = grid.best_params_['n_neighbors']  # k terbaik
    best_score = grid.best_score_              # skor cross-validation terbaik

    # Latih model final dengan k terbaik
    final_model = KNeighborsClassifier(n_neighbors=best_k)
    final_model.fit(X, y)

    return final_model, best_k, best_score, grid

# ===================== EVALUASI MODEL =====================
def evaluate_model(model, X_test, y_test):
    """
    Mengevaluasi model dengan:
    - Akurasi
    - Confusion matrix
    - Classification report (precision, recall, f1-score)
    """
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=4)
    return acc, cm, report, y_pred

# ===================== INPUT MANUAL =====================
def ask_float(prompt, min_val=None, max_val=None):
    """
    Fungsi untuk meminta input angka dari user.
    - Memastikan input berupa float
    - Memastikan input berada dalam batas min_val dan max_val
    - Bisa keluar dengan mengetik 'q', 'quit', atau 'exit'
    """
    while True:
        try:
            val = input(prompt).strip()
            if val.lower() in ('q', 'quit', 'exit'):
                print("Keluar dari input.")
                return None
            num = float(val)
            if (min_val is not None and num < min_val) or (max_val is not None and num > max_val):
                print(f"Nilai harus di antara {min_val} dan {max_val}. Silakan coba lagi (atau ketik 'q' untuk keluar).")
                continue
            return num
        except ValueError:
            print("Input tidak valid. Masukkan angka yang benar (contoh: 3.2).")

# ===================== MAIN PROGRAM =====================
def main():
    csv_name = 'lulus.csv'
    print("== Prediksi Kelulusan Mahasiswa dengan KNN ==\n")

    # ----- Load Data -----
    try:
        df = load_data(csv_name)
    except Exception as e:
        print(f"Gagal memuat data: {e}")
        sys.exit(1)

    # ----- Fitur yang digunakan -----
    feature_cols = [
        'IPK',
        'Pelatihan Pengembangan Diri',
        'Prestasi',
        'Forum Komunikasi Kuliah',
        'Kegiatan Organisasi'
    ]

    # ----- Persiapan label -----
    try:
        df, median_skor = prepare_labels(df, feature_cols)
    except Exception as e:
        print(f"Gagal menyiapkan label: {e}")
        sys.exit(1)

    print(f"Median total_skor = {median_skor:.3f}")
    print("Distribusi label 'Kelulusan':")
    print(df['Kelulusan'].value_counts().to_string())

    # ----- Pisahkan fitur dan label -----
    X = df[feature_cols].values
    y = df['Kelulusan'].values

    # ----- Split data train/test -----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    # ----- Standarisasi fitur -----
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ----- Latih model KNN dan cari k terbaik -----
    print("\nMencari k terbaik (1-10) dengan GridSearchCV...")
    model_knn, best_k, best_cv_score, _ = train_knn(X_train_scaled, y_train, cv=5)
    print(f"Best k ditemukan: {best_k} (CV score: {best_cv_score:.4f})")

    # ----- Evaluasi model -----
    acc, cm, report, _ = evaluate_model(model_knn, X_test_scaled, y_test)
    print(f"\nAkurasi pada data test: {acc:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(report)

    # ----- Input manual mahasiswa baru -----
    print("\n--- Prediksi Mahasiswa Baru (Input Manual) ---")
    print("Ketik 'q' kapan pun untuk keluar.\n")

    while True:
        print("Masukkan data mahasiswa baru:")
        contoh = []

        # Input IPK
        ipk = ask_float("IPK (0.0 - 4.0): ", min_val=0.0, max_val=4.0)
        if ipk is None: break
        contoh.append(ipk)

        # Input Pelatihan
        pelatihan = ask_float("Pelatihan Pengembangan Diri: ", min_val=0.0)
        if pelatihan is None: break
        contoh.append(pelatihan)

        # Input Prestasi
        prestasi = ask_float("Prestasi: ", min_val=0.0)
        if prestasi is None: break
        contoh.append(prestasi)

        # Input Forum
        forum = ask_float("Forum Komunikasi Kuliah: ", min_val=0.0)
        if forum is None: break
        contoh.append(forum)

        # Input Organisasi
        organisasi = ask_float("Kegiatan Organisasi: ", min_val=0.0)
        if organisasi is None: break
        contoh.append(organisasi)

        # ----- Prediksi -----
        contoh_arr = np.array(contoh).reshape(1, -1)
        contoh_scaled = scaler.transform(contoh_arr)
        pred = model_knn.predict(contoh_scaled)[0]
        prob = model_knn.predict_proba(contoh_scaled)[0]

        label_text = "Lulus" if pred == 1 else "Tidak Lulus"
        print("\n=== Hasil Prediksi ===")
        print(f"Prediksi Kelulusan: {label_text}")
        print(f"Probabilitas -> Tidak Lulus: {prob[0]:.4f}, Lulus: {prob[1]:.4f}")

        lagi = input("\nPrediksi lagi? (y/n): ").strip().lower()
        if lagi not in ('y', 'yes'):
            break

    print("Program selesai. Terima kasih!")

# ===================== JALANKAN PROGRAM =====================
if __name__ == "__main__":
    main()
