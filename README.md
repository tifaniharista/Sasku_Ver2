# AI Analyst — Sentiment Analysis (Class Weighting)

Aplikasi Streamlit untuk analisis sentimen ulasan marketplace dengan model fitted Pipeline TF-IDF + Logistic Regression `class_weight="balanced"`. Aplikasi ini tidak menggunakan Sastrawi pada preprocessing inferensi.

## Model yang disertakan

- Artefak: `model_final_class_weighting.joblib`
- Pipeline: `TfidfVectorizer` → `LogisticRegression`
- Kelas: negatif, netral, positif
- Class weighting: `balanced`
- Detail parameter: lihat `MODEL_INFO.json`.

**Catatan provenance:** artefak model merupakan pipeline terlatih yang disertakan pada ZIP sumber. Dataset training dan laporan evaluasi asal tidak disertakan di dalam ZIP. Karena itu, jangan mengutip metrik evaluasi notebook sebagai metrik model ini sebelum model dan notebook dicocokkan serta diuji ulang.

## Optimasi pemrosesan

- Validasi awal hanya memeriksa nilai kosong; preprocessing tidak dijalankan saat setiap rerun UI.
- Regex dikompilasi sekali.
- Preprocessing teks memakai cache LRU (maksimum 100.000 teks).
- Prediksi dilakukan pada teks hasil preprocessing yang unik, lalu hasil dipetakan kembali ke seluruh baris.
- Tidak ada stemming Sastrawi.

Optimasi tersebut tidak mengubah parameter model atau urutan fitur TF-IDF pada artefak. Perubahan preprocessing tetap harus diuji dengan sampel berlabel sebelum digunakan sebagai hasil penelitian.

## Instalasi dan menjalankan

1. Ekstrak ZIP.
2. Buka folder `Dataset-Streamlit-Regresi-Logistik-main` di VS Code.
3. Buat virtual environment (disarankan).
4. Instal dependensi:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Jika ingin menggunakan AI Analyst, salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml`, lalu isi `GROQ_API_KEY` dengan API key milik sendiri. Jangan unggah file secrets ke GitHub.
6. Jalankan:

   ```bash
   python -m streamlit run app.py
   ```

## Catatan penggunaan

- Kolom teks ulasan dapat dipilih saat upload CSV/XLSX/XLS.
- Dataset implementasi tidak memerlukan label sentimen.
- Mode satu periode dan dua periode tersedia.
- Analisis keluhan menggunakan BERTopic untuk pengelompokan topik, c-TF-IDF untuk ekstraksi kata kunci representatif, dan Keyword-Based Classification untuk pemetaan ke kategori keluhan FnB.
- Analisis keluhan dijalankan terpisah setelah prediksi sentimen selesai, baik untuk satu periode maupun dua periode.
- Embedding topik menggunakan TF-IDF + TruncatedSVD, kemudian BERTopic menjalankan UMAP dan HDBSCAN. Dengan demikian, aplikasi tidak perlu mengunduh model sentence-transformer.
- Taksonomi awal kategori keluhan FnB: rasa/cita rasa; kualitas/kesegaran; kondisi/kemasan; porsi/kuantitas; harga/kesesuaian nilai; kebersihan/keamanan pangan; pengiriman/pelayanan penjual.
- Hasil topik dan kategorisasi perlu divalidasi manual menggunakan sampel ulasan.
- API GroqCloud bersifat opsional untuk fitur AI Analyst.

## Informasi ulasan yang dilewati

Setelah prediksi selesai, buka panel **Informasi ulasan dilewati** pada halaman Analisis Sentimen. Panel ini menampilkan jumlah dan persentase baris yang tidak diprediksi, ringkasan alasan, nomor baris sumber, teks ulasan asli, serta tombol ekspor PDF dan CSV. Penyebab dicatat pada saat preprocessing: teks kosong/spasi atau teks yang menjadi kosong setelah pembersihan (misalnya hanya angka, emoji, URL, atau simbol). Baris yang dilewati tetap dipertahankan pada tabel hasil dengan status `tidak tersedia` dan kolom `alasan_dilewati`.


## Analisis keluhan: catatan implementasi

Lihat `METODE_ANALISIS_KELUHAN.md` untuk uraian alur BERTopic, c-TF-IDF, Keyword-Based Classification, taksonomi FnB, batas pemrosesan, dan langkah validasi. Analisis keluhan baru dijalankan setelah pengguna menekan tombol khusus pada halaman Analisis Keluhan (atau tombol analisis dua periode), bukan saat prediksi sentimen berlangsung.


## AI Analyst: laporan dataset menyeluruh

- AI Analyst menerima ringkasan kualitas dataset: total baris, jumlah berhasil diprediksi, baris dilewati, teks unik, duplikat teks, dan alasan baris dilewati.
- Konteks AI mencakup distribusi sentimen (jumlah dan persentase), contoh ulasan positif/netral/negatif, ringkasan topik BERTopic, kata kunci c-TF-IDF, frekuensi kategori keluhan, serta rekomendasi.
- Tombol `Buat Laporan Analisis Menyeluruh` menghasilkan laporan numerik dan naratif dengan struktur eksekutif, kualitas data, sentimen, keluhan, implikasi, rekomendasi, keterbatasan, dan kesimpulan.
- Mode dua periode menyertakan ringkasan kedua periode dan perubahan poin persentase.
- AI tidak mengarang accuracy/precision/recall/F1 atau confusion matrix jika laporan evaluasi model tidak tersedia pada konteks. Distribusi prediksi dataset tidak disamakan dengan metrik evaluasi model.
- Contoh ulasan yang dikirim ke AI dibatasi maksimal tiga contoh per kelas dan dipotong maksimal 350 karakter per ulasan agar konteks tetap ringkas.


## AI Dataset Assistant — tanya jawab bebas

AI Analyst mendukung pertanyaan bebas **hanya seputar hasil analisis dataset aktif**, tidak terbatas pada daftar contoh atau laporan otomatis. Pertanyaan di luar itu (pengetahuan umum, coding, obrolan, dsb.) ditolak dengan pesan baku dan tidak disimpan ke riwayat percakapan. Pembatasan diterapkan lewat aturan prompt sistem berprioritas tertinggi dan penanda `[[DILUAR_KONTEKS]]` yang diganti aplikasi dengan pesan penolakan tetap. Konteks yang diberikan mencakup profil kolom, tipe data, jumlah kosong/terisi, jumlah nilai unik, statistik numerik dasar, distribusi sentimen, contoh ulasan terpilih, serta ringkasan BERTopic/c-TF-IDF bila tersedia. AI harus menyatakan secara terbuka bila pertanyaan memerlukan baris atau nilai yang tidak ada di konteks ringkasan; AI tidak boleh mengaku telah membaca seluruh isi dataset jika hanya ringkasan yang dikirim.


## Ekspor hasil: pilihan PDF atau CSV (1 dataset dan 2 dataset)

Menu **Ekspor Data** menyediakan pemilih **Format ekspor: PDF / CSV** pada mode **1 Periode** maupun **2 Periode**. Logika PDF berada di `pdf_export.py`.

**Cara pakai:** buka `Ekspor Data` → pilih format → tekan `Siapkan ...` → tekan `Unduh ...`. File dibuat hanya saat tombol Siapkan ditekan sehingga halaman tidak melambat, dan disimpan sementara selama data/opsi tidak berubah.

**Format PDF** (laporan siap baca)
- *Laporan Lengkap* (1 dataset) / *Laporan Perbandingan Lengkap* (2 dataset): ringkasan, interpretasi, grafik sentimen, kualitas data, analisis keluhan, rekomendasi, catatan metodologi, dan lampiran opsional.
- Tabel terpisah: prediksi, distribusi, kategorisasi keluhan, frekuensi keluhan, rekomendasi, ulasan dilewati; mode 2 periode menambah perbandingan sentimen dan kategori keluhan.
- Tabel besar dibatasi (default 1.000 baris; 500 pada mode 2 periode; maks. 5.000). Teks berisi `<`, `>`, `&` aman; emoji dan karakter yang tidak didukung font tidak ditampilkan.

**Format CSV** (data untuk diolah lagi)
- Tabel yang sama dengan PDF, tetapi seluruh baris tanpa pembatasan; tabel prediksi dan keluhan memuat semua kolom dataset asli.
- Encoding UTF-8 dengan BOM sehingga terbuka benar di Excel.
- *Paket Semua Tabel* (ZIP berisi seluruh CSV yang tersedia) untuk 1 maupun 2 dataset.

Bagian keluhan dan rekomendasi hanya tersedia setelah Analisis Keluhan dijalankan; bila belum, tombol terkait dinonaktifkan dan laporan PDF memuat keterangan.
