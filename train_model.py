import pandas as pd
from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split # Tambahan untuk membagi dataset otomatis
import joblib
import time

# 1. Load data dari file yang BENAR (dataset.csv)
print("Membaca dataset dari dataset.csv...")
# Tambahkan header=None karena data dari main.py tidak memiliki baris judul kolom
df = pd.read_csv('dataset.csv', header=None) 

# 2. Persiapkan Data (Label ada di kolom TERAKHIR)
def prepare_data(dataframe):
    # Bersihkan baris yang kosong
    dataframe = dataframe.dropna()
    
    # Ambil semua kolom KECUALI kolom terakhir sebagai Fitur (X)
    X = dataframe.iloc[:, :-1] 
    
    # Ambil kolom TERAKHIR sebagai Label (y)
    y = dataframe.iloc[:, -1].astype(str)
    
    # Pastikan X hanya berisi angka
    X = X.apply(pd.to_numeric, errors='coerce').fillna(0)
    
    return X.values, y.values

# Ekstrak X dan y dari dataset.csv
X, y = prepare_data(df)

# 3. Bagi data secara otomatis: 80% untuk Training, 20% untuk Validasi
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Training Random Forest (Stabil & Ringan)
print(f"Melatih Random Forest dengan {len(X_train)} baris data latih...!")
start_time = time.time()

# Menggunakan 10 pohon (n_estimators=10)
model = RandomForestClassifier(n_estimators=10, max_depth=30, random_state=42)
model.fit(X_train, y_train)

# 5. Simpan Model
# Namanya tetap bisindo_rf.pkl agar test_realtime.py tidak perlu diubah
joblib.dump(model, 'bisindo_rf.pkl')

print(f"--- SELESAI DALAM {time.time() - start_time:.2f} DETIK ---")
print(f"Akurasi Random Forest (10 Pohon): {model.score(X_val, y_val):.2%}")