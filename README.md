# Klasifikasi Kalimat Retoris pada Artikel Ilmiah Berbahasa Indonesia

Proyek ini dibuat untuk mengelompokkan kalimat dari artikel ilmiah bidang Teknologi Informasi (IT) berbahasa Indonesia ke dalam empat kategori retoris: **Celah Penelitian**, **Keterbatasan**, **Saran Penelitian**, dan **Bukan Ketiganya**.

## 1. Deskripsi

Saat melakukan studi literatur, peneliti biasanya harus membaca banyak artikel satu per satu untuk mencari celah riset, kelemahan penelitian terdahulu, atau saran pengembangan selanjutnya. Bagian-bagian tersebut sering kali tidak berada di satu subbab khusus, melainkan tersebar di pendahuluan, pembahasan, hingga kesimpulan.

Proyek ini membagi pekerjaan ke dalam dua notebook utama:

1. **`buat_dataset.ipynb`**: Menyiapkan data dari korpus mentah, memecah artikel menjadi kalimat tunggal, menyaring kandidat dengan Regex, menguji keandalan pedoman anotasi (Cohen's Kappa), hingga melabeli data menggunakan Gemini API.
2. **`eksperimen.ipynb`**: Menjalankan eksplorasi data, prapemrosesan teks, ekstraksi fitur, pelatihan model, evaluasi pada data uji, visualisasi grafik, dan pengecekan kesalahan prediksi.

### Pendekatan yang Digunakan

* **Prapemrosesan:** Pembersihan ringan tanpa menghapus *stopword* dan tanpa *stemming* (`teks_raw_clean`) agar kata penunjuk seperti *"ini"*, *"tersebut"*, dan *"selanjutnya"* tetap utuh. Jalur teks khusus Regex (`teks_regex`) hanya diubah ke huruf kecil agar tanda baca dan jarak antarkata terjaga.
* **Ekstraksi Fitur:** Gabungan **TF-IDF `(1, 3)`-gram** (12.136 fitur) dan **4 fitur biner Regex jarak jauh** (`rx_ld_celah`, `rx_ld_batasan`, `rx_ld_saran`, `rx_ld_kontras_batasan`) dengan total 12.140 fitur.
* **Pemodelan & Penanganan Data Tidak Seimbang:** Membandingkan **Multinomial Naive Bayes** dan **Linear SVM (`LinearSVC`)** pada 3 strategi penanganan kelas tidak seimbang khusus data latih (**Tanpa Resampling**, **Random Undersampling**, dan **SMOTE**). Seluruh proses ekstraksi fitur dan *resampling* dikunci di dalam `ImbPipeline` dengan *5-Fold Stratified Cross-Validation* agar tidak terjadi kebocoran data (*data leakage*).
* **Ringkasan Hasil Utama:** Skenario **SMOTE + SVM Linear (TF-IDF)** memperoleh *Macro-F1* tertinggi sebesar **70,08%** (Akurasi **84,19%**) pada 1.309 data uji murni, sedangkan **Tanpa Resampling + SVM Linear (TF-IDF + Regex)** dengan bobot kelas seimbang mencatat Akurasi tertinggi sebesar **85,94%** (*Macro-F1* **68,35%**).

### Struktur Folder Proyek

```text
EKSPERIMEN FINAL STKI/
├── DATASET/
│   ├── DATASET FINAL/
│   │   └── dataset_ML_READY_Final.xlsx             # Dataset final siap pakai (doc_id, text, label)
│   ├── DATASET PROSES/
│   │   ├── idscholar_dataset.xlsx                  # 1.500 artikel IT hasil filter korpus
│   │   ├── dataset_pre_labeled_siap_validasi.xlsx  # 235.929 kalimat hasil segmentasi + pre-label awal
│   │   ├── dataset_v4_progress_kuota.csv           # File simpan sementara (checkpoint) saat anotasi LLM
│   │   └── dataset_v4_semua_berlabel_kuota.csv     # 6.543 kalimat lengkap hasil anotasi LLM
│   └── SAMPEL LABEL MANUAL/
│       └── sampel_100_cohens_kappa.xlsx            # 100 sampel kalimat untuk uji kesepakatan 2 penilai
├── buat_dataset.ipynb                              # Notebook penyiapan dan anotasi dataset
├── eksperimen.ipynb                                # Notebook pemodelan, evaluasi, dan visualisasi
└── README.md                                       # Dokumentasi proyek
```

*(Catatan: Saat `eksperimen.ipynb` dijalankan, 4 file gambar grafik `.png` yaitu `distribusi_kelas_6543.png`, `grafik_perbandingan_imbalanced.png`, `grafik_perbandingan_eksperimen.png`, dan `confusion_matrix_terbaik.png` akan otomatis terbentuk di folder utama proyek.)*

## 2. Dataset

### Sumber dan Alur Penyaringan

Data diambil dari korpus terbuka [`Wikidepia/id_scholar`](https://huggingface.co/datasets/Wikidepia/id_scholar) di Hugging Face (519.218 artikel ilmiah Indonesia). Alur pembentukannya sebagai berikut:

1. **Pengambilan Sampel IT:** Menarik 10.000 artikel pertama secara *streaming*, lalu menyaringnya memakai 29 kata kunci bidang IT pada kolom `text` dan `url` (4.099 artikel lolos). Dari jumlah tersebut diambil **1.500 artikel pertama** (`DATASET/DATASET PROSES/idscholar_dataset.xlsx`).
2. **Segmentasi & Pembersihan:** Artikel dipecah menjadi kalimat tunggal memakai `sent_tokenize` (NLTK) dengan panjang lebih dari 20 karakter, menghasilkan 235.929 kalimat mentah. Setelah menghapus nilai kosong, duplikat, artefak PDF (`##`, `@`, URL), daftar bernomor, teks kapital penuh, kalimat terlalu pendek (`< 8` kata) atau terlalu panjang (`> 55` kata), serta kalimat berbahasa asing, tersisa **140.370 kalimat bersih**.
3. **Penyaringan Kandidat (Tahap 1):** Pemindaian Regex menangkap **4.043 kandidat kalimat retoris (2,88%)**. Seluruh kandidat ini digabungkan dengan **2.500 sampel acak kalimat umum** sehingga terkumpul **6.543 kalimat kandidat**.
4. **Validasi Pedoman Anotasi:** Sebelum pelabelan massal, 100 kalimat awal (`DATASET/SAMPEL LABEL MANUAL/sampel_100_cohens_kappa.xlsx`) dilabeli secara terpisah oleh dua penilai. Hasil uji **Cohen's Kappa** mencapai $\kappa = 0{,}8262$ (87 kesepakatan dari 100 kalimat; $p_o = 0{,}8700$; $p_e = 0{,}2522$), masuk kategori *Almost Perfect* dan lolos ambang kelayakan $\kappa \ge 0{,}61$.
5. **Anotasi LLM:** Seluruh 6.543 kalimat dilabeli memakai `gemini-3.5-flash-lite` (10 kalimat per *batch*) mengacu pada pedoman kelas yang sudah divalidasi.

### Struktur Kolom & Sebaran Kelas (`dataset_ML_READY_Final.xlsx`)

Dataset final berada di `DATASET/DATASET FINAL/dataset_ML_READY_Final.xlsx` dan terdiri atas 3 kolom:

* `doc_id` : ID dokumen asal artikel.
* `text`   : Isi kalimat tunggal berbahasa Indonesia.
* `label`  : Kode kelas numerik (`0`, `1`, `2`, atau `3`).

Dataset dibagi secara berstrata (*stratified split*) dengan rasio **80% data latih** dan **20% data uji murni**:

| Kode | Kategori Kelas | Total Kalimat | Persentase | Data Latih (80%) | Data Uji (20%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `0` | Bukan Ketiganya | 5.106 | 78,04% | 4.085 | 1.021 |
| `1` | Celah Penelitian | 420 | 6,42% | 336 | 84 |
| `2` | Keterbatasan | 509 | 7,78% | 407 | 102 |
| `3` | Saran Penelitian | 508 | 7,76% | 406 | 102 |
| **Total** | **Semua Kelas** | **6.543** | **100,00%** | **5.234** | **1.309** |

## 3. Panduan

### 3.1 Persiapan Lingkungan

Pastikan **Python 3.10+** dan **Jupyter Notebook** (atau VS Code dengan ekstensi Jupyter) sudah terpasang. Instal seluruh pustaka yang dibutuhkan melalui terminal:

```bash
pip install pandas numpy scipy scikit-learn imbalanced-learn matplotlib seaborn openpyxl nltk PySastrawi datasets tqdm google-genai
```

Setelah itu, unduh paket data NLTK (cukup dilakukan satu kali):

```python
import nltk

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
```

### 3.2 Tahap 1: Membuat Dataset (`buat_dataset.ipynb`)

Langkah ini dijalankan terlebih dahulu untuk membentuk dataset final dari korpus mentah hingga anotasi LLM. *(Jika file `DATASET/DATASET FINAL/dataset_ML_READY_Final.xlsx` sudah tersedia dan tidak ingin mengulang proses anotasi, Anda bisa langsung melompat ke Tahap 2.)*

1. Siapkan koneksi internet dan pastikan path file di sel konfigurasi `buat_dataset.ipynb` sudah sesuai dengan struktur folder `DATASET/`:

   ```python
   FILE_IT_1500  = "DATASET/DATASET PROSES/idscholar_dataset.xlsx"
   FILE_PRELABEL = "DATASET/DATASET PROSES/dataset_pre_labeled_siap_validasi.xlsx"
   FILE_KAPPA    = "DATASET/SAMPEL LABEL MANUAL/sampel_100_cohens_kappa.xlsx"
   FILE_PROGRESS = "DATASET/DATASET PROSES/dataset_v4_progress_kuota.csv"
   FILE_AUDIT    = "DATASET/DATASET PROSES/dataset_v4_semua_berlabel_kuota.csv"
   FILE_ML_READY = "DATASET/DATASET FINAL/dataset_ML_READY_Final.xlsx"
   ```

2. Atur API Key Gemini sebelum menjalankan Bagian 5 (Anotasi LLM). Sebaiknya simpan lewat *environment variable* agar tidak ikut terunggah jika proyek disimpan ke repositori publik:

   **Windows (PowerShell):**

   ```powershell
   $env:GEMINI_API_KEY_1="API_KEY_PERTAMA_ANDA"
   $env:GEMINI_API_KEY_2="API_KEY_KEDUA_ANDA"
   ```

   **Linux / macOS:**

   ```bash
   export GEMINI_API_KEY_1="API_KEY_PERTAMA_ANDA"
   export GEMINI_API_KEY_2="API_KEY_KEDUA_ANDA"
   ```

3. Jalankan sel dari Bagian 1 sampai Bagian 6 secara berurutan.
4. Jika proses anotasi berhenti di tengah jalan karena kuota harian API habis atau koneksi terputus, cukup jalankan ulang sel *batch* pada Bagian 5. Progres otomatis dilanjutkan dari file *checkpoint* `DATASET/DATASET PROSES/dataset_v4_progress_kuota.csv` tanpa mengulang dari awal.
5. Setelah semua 6.543 baris selesai dilabeli, Bagian 6 akan mengekspor file final `DATASET/DATASET FINAL/dataset_ML_READY_Final.xlsx`.

### 3.3 Tahap 2: Menjalankan Eksperimen Pemodelan (`eksperimen.ipynb`)

Setelah file `dataset_ML_READY_Final.xlsx` siap di folder `DATASET/DATASET FINAL/`, lanjutkan ke tahap pemodelan:

1. Buka `eksperimen.ipynb` di Jupyter Notebook atau VS Code.
2. Pastikan path pembacaan file di sel pertama sudah mengarah ke lokasi dataset final:

   ```python
   df = pd.read_excel("DATASET/DATASET FINAL/dataset_ML_READY_Final.xlsx")
   ```

3. Jalankan sel satu per satu dari atas ke bawah (atau pilih **Run All**).
4. Beberapa catatan saat eksekusi:
   * Bagian prapemrosesan teks membutuhkan waktu sekitar **1-5 menit** karena menjalankan *stemming* Sastrawi untuk jalur pembanding.
   * Bagian pemodelan 9 skenario (*Grid Search 5-Fold CV*) memakai `n_jobs=-1` sehingga menggunakan seluruh *core* CPU yang tersedia.
5. Setelah selesai, 4 file gambar grafik (`.png`) akan tersimpan otomatis di folder utama proyek, beserta tabel rekapitulasi metrik dan cuplikan analisis kesalahan di *output* sel.