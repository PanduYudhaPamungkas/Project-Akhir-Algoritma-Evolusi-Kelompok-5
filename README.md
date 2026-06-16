# Prediksi Nilai Tukar Rupiah (IDR/USD) Menggunakan Hybrid Genetic Algorithm dan Long Short-Term Memory (LSTM) untuk Optimasi Hyperparameter

## 📝 1. Deskripsi Program

Program ini merupakan proyek _Machine Learning_ yang mengimplementasikan metode gabungan (hybrid) **Algoritma Genetika (GA)** dan **Long Short-Term Memory (LSTM)** untuk memprediksi pergerakan nilai tukar (kurs) mata uang USD terhadap IDR.

Arsitektur jaringan saraf tiruan seperti LSTM sangat sensitif terhadap pengaturan konfigurasi awal. Oleh karena itu, Algoritma Genetika diintegrasikan dalam sistem ini untuk bertugas secara otomatis mencari kombinasi _hyperparameter_ paling optimal (mencakup Jumlah Neuron, Dropout Rate, Epochs, Batch Size, dan Learning Rate). Tujuannya adalah untuk membangun model LSTM terbaik yang mampu menekan tingkat kesalahan (_error_) prediksi seminimal mungkin. Performa dari Model Hybrid ini nantinya akan dikomparasikan secara langsung dengan model Baseline LSTM standar untuk melihat efisiensi peningkatannya.

**📊 Informasi Dataset:**
Dataset yang digunakan dalam penelitian ini merupakan data historis pergerakan nilai tukar mata uang USD ke IDR dalam rentang waktu **10 tahun** yang diperoleh dari situs **investing.com**. Atribut atau kolom data yang termuat di dalam dataset ini meliputi:

- **Tanggal**: Menunjukkan waktu pencatatan nilai tukar pasar harian.
- **Terakhir** (_Close_): Harga penutupan kurs pada hari tersebut (berperan sebagai target utama prediksi model).
- **Pembukaan** (_Open_): Harga pembukaan nilai tukar pasar pada hari tersebut.
- **Tertinggi** (_High_): Titik nilai tukar tertinggi yang sempat dicapai pada hari tersebut.
- **Terendah** (_Low_): Titik nilai tukar terendah yang sempat dicapai pada hari tersebut.
- **Vol.** (_Volume_): Volume total transaksi harian di pasar keuangan.
- **Perubahan%**: Persentase naik atau turunnya fluktuasi harga dibandingkan dengan penutupan hari sebelumnya.

## 📚 2. Library/Framework yang Digunakan Beserta Fungsinya

Proyek ini memanfaatkan sejumlah pustaka (_library_) eksternal maupun bawaan Python berikut demi kelancaran komputasi:

- **`pandas`**: Berfungsi untuk manajemen dan manipulasi data terstruktur berbentuk tabular. Digunakan untuk memuat dataset dari file CSV, menyeleksi kolom target, serta merapikan format penanggalan data historis.
- **`numpy`**: Berfungsi untuk komputasi numerik arrays multidimensi dengan performa tinggi. Sangat krusial saat merombak dimensi (_reshaping_) matriks data agar sesuai dengan format input 3D yang diwajibkan oleh arsitektur LSTM.
- **`pywt` (PyWavelets)**: Berfungsi untuk melakukan transformasi matematis berbasis Wavelet. Digunakan khusus pada tahap awal untuk menyaring atau membersihkan komponen _noise_ (fluktuasi liar harian) tanpa menghilangkan esensi tren utama dari pergerakan kurs.
- **`tensorflow` / `keras`**: Merupakan _framework Deep Learning_ utama dalam program. Digunakan untuk menyusun arsitektur model sekuensial, menambahkan lapisan-lapisan (_layers_) LSTM, Dropout, Dense, menentukan _optimizer_, serta mengeksekusi pelatihan model.
- **`scikit-learn`**: Berfungsi menyediakan perkakas siap pakai untuk keperluan _Machine Learning_. Digunakan untuk melakukan normalisasi rentang data menggunakan fungsi `MinMaxScaler` serta memanggil berbagai metrik untuk perhitungan evaluasi model.
- **`matplotlib.pyplot` & `seaborn`**: Berfungsi untuk pembuatan grafik dan visualisasi data. Digunakan untuk memplot grafik pergerakan tren harga, grafik fungsi kebugaran (_fitness_) algoritma evolusi, hingga visualisasi hasil prediksi akhir.
- **`warnings`**: _Library_ bawaan (_built-in_) Python yang berfungsi untuk mengelola dan mengabaikan pesan peringatan sistem (seperti _Deprecation Warning_). Ini memastikan tampilan log di terminal atau Jupyter Notebook tetap bersih, rapi, dan fokus pada hasil penting.
- **`random`**: _Library_ bawaan Python yang bertugas mengontrol pembuatan angka acak. Pustaka ini sangat vital dalam operasional Algoritma Genetika, khususnya saat pembangkitan populasi kromosom awal, penentuan titik pindah silang (_crossover_), serta eksekusi mutasi gen.

## 💻 3. Kebutuhan/Dependensi Sistem atau Library

Untuk dapat menjalankan program ini tanpa kendala, pastikan perangkat Anda telah memenuhi spesifikasi lingkungan kerja berikut:

- **Environment**: Python dengan versi minimal 3.7 atau di atasnya. Sangat direkomendasikan dijalankan pada IDE interaktif seperti Jupyter Notebook, Jupyter Lab, Google Colab, atau Kaggle Notebook.
- **Dependensi Pustaka Utama**:
    - `pandas`
    - `numpy`
    - `matplotlib`
    - `seaborn`
    - `PyWavelets`
    - `tensorflow`
    - `scikit-learn`
    - `random` (bawaan Python)
    - `warnings` (bawaan Python)

## 🛠️ 4. Langkah Instalasi

1. **Unduh Kode**: Download atau kloning file _source code_ program utama yang berformat `.ipynb` ke dalam penyimpanan komputer lokal Anda.
2. **Siapkan Dataset**: Unduh file dataset pergerakan harga 10 tahun dari _investing.com_, lalu simpan file tersebut (misalnya beri nama `Data Historis USD_IDR.csv`) ke dalam direktori atau folder yang sama dengan file kode program Anda.
3. **Instalasi Library**: Jika Anda mengeksekusinya di komputer lokal secara mandiri (bukan via platform _cloud_ seperti Google Colab/Kaggle yang umumnya sudah terinstal otomatis), buka _Terminal_ atau _Command Prompt_, lalu ketik perintah instalasi berikut:
    ```bash
    pip install pandas numpy matplotlib seaborn PyWavelets tensorflow scikit-learn
    ```

## 🚀 5. Cara Menjalankan Program

1. **Buka Aplikasi:** Jalankan environment Jupyter Notebook Anda (atau platform _cloud_ seperti Google Colab/Kaggle), lalu buka file program `.ipynb` yang sudah diunduh.
2. **Atur Path Dataset:** Gulir ke bawah hingga menemukan blok kode (_cell_) pada bagian **"Load Data & EDA"**. Cari variabel `file_path` dan sesuaikan jalurnya (_path_) agar mengarah tepat ke lokasi penyimpanan file CSV dataset historis Anda.
3. **Eksekusi Kode:** Pada bar menu navigasi di bagian atas, pilih menu **Cell** > **Run All** (atau klik **Runtime** > **Run All** jika menggunakan Google Colab).
4. **Tunggu Proses:** Biarkan proses komputasi berlangsung. Program akan berjalan secara otomatis mulai dari pengolahan data, proses evolusi genetika, pelatihan model LSTM, hingga mencetak grafik evaluasi.

## 📥 6. Penjelasan Input dan Output Program

**🎯 Input Program:**

- **Dataset Historis (CSV)**: Berkas data mentah rekaman harian nilai tukar USD-IDR selama rentang waktu 10 tahun terakhir.
- **Konfigurasi Evolusi GA**: Parameter statis untuk memicu algoritma evolusi yang diinputkan di dalam kode, meliputi: ukuran populasi (30), jumlah iterasi generasi (30), tingkat probabilitas _crossover_ (0.8), dan tingkat probabilitas mutasi (0.2).
- **Look-back Window**: Parameter yang menentukan jumlah hari historis di masa lalu yang dilihat oleh model (misal 15 hari ke belakang) untuk mempelajari pola sebelum menebak harga di satu hari berikutnya.

**📤 Output Program:**

- **Log Konvergensi GA**: Pesan teks berkala yang melacak riwayat perbaikan nilai kebugaran (_fitness/loss_) dari generasi ke-1 hingga ke-30. Pada tahap akhir, program akan otomatis mencetak kombinasi 5 _hyperparameter_ terbaik yang ditemukan.
- **Perbandingan Loss & Metrik Evaluasi**: Ringkasan teks numerik yang mengomparasikan tingkat kesalahan tebakan (_loss/error_) antara **Model Baseline LSTM** dengan **Model Hybrid GA-LSTM**. Evaluasi ini ditinjau menggunakan metrik:
    - _Mean Squared Error_ (MSE) & _Root Mean Squared Error_ (RMSE)
    - _Mean Absolute Error_ (MAE)
    - _Mean Absolute Percentage Error_ (MAPE)
    - _R-Squared_ ($R^2$)
      _(Catatan: Output akan membuktikan bahwa Model Hybrid GA-LSTM memiliki nilai loss/error yang jauh lebih rendah dan skor $R^2$ yang lebih tinggi dibandingkan baseline)._
- **Visualisasi Komparasi Prediksi**: Grafik plot visual yang menyandingkan secara langsung garis pergerakan harga aktual di pasar dengan garis hasil prediksi model _Baseline LSTM_ maupun _Hybrid GA-LSTM_.
- **Analisis Kesalahan Terburuk (_Worst Errors_)**: Cetakan daftar _Top 5_ tanggal kejadian di mana model menghasilkan selisih kesalahan (harga aktual vs prediksi) paling besar. Hasil ini menjadi _insight_ batasan kemampuan model saat menghadapi volatilitas pasar ekstrem.
- **Proyeksi Masa Depan (_Future Forecasting_)**: Grafik visualisasi yang menebak arah pergerakan nilai tukar USD-IDR secara mandiri untuk rentang waktu **30 hari ke depan**.
