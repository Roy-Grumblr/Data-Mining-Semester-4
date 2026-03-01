# ===============================
# Aplikasi KNN Kelulusan (GUI Tkinter) - Versi Fix
# ===============================

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import tkinter as tk
from tkinter import messagebox

# ===============================
# 1. Load Dataset dan Persiapan Data
# ===============================
df = pd.read_csv('lulus.csv')  # otomatis dari folder yang sama

# Cek kolom yang ada
print("Kolom CSV:", df.columns.tolist())

# Buat label 'Kelulusan' berdasarkan total skor (misal median)
# Pastikan nama kolom persis sama dengan di CSV
df['Total'] = df[['IPK', 'Pelatihan Pengembangan Diri', 'Prestasi','Forum Komunikasi Kuliah', 'Kegiatan Organisasi']].sum(axis=1)

median_total = df['Total'].median()
df['Kelulusan'] = df['Total'].apply(lambda x: 1 if x >= median_total else 0)  # 1=Lulus, 0=Tidak Lulus

X = df[['IPK', 'Pelatihan Pengembangan Diri', 'Prestasi',
        'Forum Komunikasi Kuliah', 'Kegiatan Organisasi']]
y = df['Kelulusan']

# ===============================
# 2. Latih Model KNN
# ===============================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# GridSearch untuk cari k terbaik
params = {'n_neighbors': list(range(1, 21))}
knn = KNeighborsClassifier()
grid = GridSearchCV(knn, params, cv=5)
grid.fit(X_train, y_train)

best_k = grid.best_params_['n_neighbors']
model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train, y_train)

# ===============================
# 3. Fungsi Prediksi
# ===============================
def prediksi_kelulusan():
    try:
        # Ambil input user
        ipk = float(entry_ipk.get())
        pelatihan = float(entry_pelatihan.get())
        prestasi = float(entry_prestasi.get())
        forum = float(entry_forum.get())
        kegiatan = float(entry_kegiatan.get())

        # Prediksi
        input_data = [[ipk, pelatihan, prestasi, forum, kegiatan]]
        hasil = model.predict(input_data)[0]

        if hasil == 1:
            hasil_text = "Prediksi: Lulus"
        else:
            hasil_text = "Prediksi: Tidak Lulus"

        label_hasil.config(text=hasil_text)
    except ValueError:
        messagebox.showerror("Input Error", "Masukkan semua nilai dengan angka valid!")

# ===============================
# 4. Desain GUI Tkinter
# ===============================
root = tk.Tk()
root.title("Aplikasi KNN Kelulusan")
root.geometry("400x350")

# Judul
tk.Label(root, text="Aplikasi KNN Kelulusan", font=("Arial", 16, "bold")).pack(pady=10)

# Frame Input
frame_input = tk.Frame(root)
frame_input.pack(pady=10)

# Label & Entry
tk.Label(frame_input, text="IPK").grid(row=0, column=0, sticky='w', pady=5)
entry_ipk = tk.Entry(frame_input)
entry_ipk.grid(row=0, column=1)

tk.Label(frame_input, text="Pelatihan Pengembangan Diri").grid(row=1, column=0, sticky='w', pady=5)
entry_pelatihan = tk.Entry(frame_input)
entry_pelatihan.grid(row=1, column=1)

tk.Label(frame_input, text="Prestasi").grid(row=2, column=0, sticky='w', pady=5)
entry_prestasi = tk.Entry(frame_input)
entry_prestasi.grid(row=2, column=1)

tk.Label(frame_input, text="Forum Komunikasi Kuliah").grid(row=3, column=0, sticky='w', pady=5)
entry_forum = tk.Entry(frame_input)
entry_forum.grid(row=3, column=1)

tk.Label(frame_input, text="Kegiatan Organisasi").grid(row=4, column=0, sticky='w', pady=5)
entry_kegiatan = tk.Entry(frame_input)
entry_kegiatan.grid(row=4, column=1)

# Tombol Prediksi
tk.Button(root, text="Prediksi", command=prediksi_kelulusan, bg="blue", fg="white").pack(pady=15)

# Label Hasil
label_hasil = tk.Label(root, text="", font=("Arial", 14, "bold"))
label_hasil.pack(pady=10)

# Jalankan GUI
root.mainloop()
