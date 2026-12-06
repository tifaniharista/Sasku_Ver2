# Perubahan pada paket ini

1. Mengganti nama artefak model menjadi `model_final_class_weighting.joblib`; isi binary model dipertahankan dari artefak ZIP sumber.
2. Menambahkan pemeriksaan bahwa model merupakan Pipeline TF-IDF + Logistic Regression dengan `class_weight="balanced"`.
3. Menghapus preprocessing ganda saat validasi upload: pemeriksaan awal sekarang hanya menghitung ulasan kosong.
4. Menambahkan cache preprocessing dan regex yang dikompilasi sekali.
5. Prediksi dilakukan pada teks bersih unik, kemudian label dipetakan kembali ke semua baris asal.
6. Menambahkan `MODEL_INFO.json` untuk mendokumentasikan parameter yang terbaca dari artefak.
7. Memastikan dependency scikit-learn dipatok ke 1.6.1 sesuai versi serialisasi model.

Tidak ada Sastrawi atau Random Oversampling yang ditambahkan. Model tetap Logistic Regression Class Weighting.
8. Menambahkan pencatatan setiap ulasan yang dilewati setelah preprocessing, termasuk nomor baris, teks asli, dan alasan spesifik.
9. Menambahkan ringkasan jumlah/persentase ulasan dilewati, rekap penyebab, tabel detail, dan ekspor CSV pada halaman Analisis Sentimen.
10. Memisahkan metrik ulasan valid awal dari jumlah final ulasan yang benar-benar diprediksi agar angka sebelum dan sesudah preprocessing tidak tercampur.


## Pengembangan Analisis Keluhan BERTopic

- Mengintegrasikan BERTopic untuk mengelompokkan ulasan dengan sentimen negatif.
- Menggunakan c-TF-IDF internal BERTopic untuk mengekstraksi kata kunci representatif setiap topik.
- Mengintegrasikan Keyword-Based Classification untuk memetakan kata kunci topik ke kategori keluhan FnB.
- Mengubah taksonomi awal agar sesuai dengan konteks makanan dan minuman.
- Memisahkan proses analisis keluhan dari tombol prediksi sentimen.
- Menyediakan pemrosesan keluhan terpisah untuk mode satu periode dan dua periode.
- Menggunakan embedding TF-IDF + TruncatedSVD agar tidak memerlukan unduhan model sentence-transformer.
- Menambahkan ringkasan topik, kata kunci c-TF-IDF, topic ID, cakupan kategori, dan sampel validasi manual.
- Model sentimen, artefak joblib, parameter TF-IDF, Logistic Regression Class Weighting, serta preprocessing tanpa Sastrawi tetap dipertahankan.

- Embedding BERTopic menggunakan TF-IDF + TruncatedSVD dan fitting clustering dibatasi maksimal 8.000 ulasan negatif per eksekusi; dokumen tambahan dipetakan melalui transform.
- Menambahkan daftar stopword bahasa Indonesia ringan untuk mengurangi kata umum pada representasi topik, tanpa menghapus kata negasi seperti 'tidak', 'bukan', dan 'belum'.


## AI Analyst — penjelasan hasil dataset secara menyeluruh

- Memperluas konteks AI dengan kualitas dataset, baris berhasil diprediksi/dilewati, alasan dilewati, teks unik, dan duplikasi teks.
- Menambahkan contoh ulasan positif, netral, dan negatif untuk membantu penjelasan naratif yang tetap berbasis bukti.
- Memasukkan ringkasan BERTopic, c-TF-IDF, kategori keluhan, frekuensi, serta metadata metode jika analisis keluhan telah dijalankan.
- Menambahkan tombol `Buat Laporan Analisis Menyeluruh` tanpa menghilangkan chat tanya-jawab.
- Memperjelas instruksi AI agar membedakan distribusi prediksi dataset dengan metrik evaluasi model.
- Memperbesar batas token jawaban untuk mendukung laporan yang lebih lengkap.


## AI Dataset Assistant — pertanyaan bebas

- AI Analyst kini secara eksplisit mendukung pertanyaan bebas mengenai dataset aktif, bukan hanya laporan menyeluruh.
- Menambahkan profil kolom: nama, tipe data, jumlah kosong/terisi, jumlah nilai unik, statistik numerik dasar, dan frekuensi nilai kategori berkardinalitas rendah.
- Instruksi AI membedakan jawaban langsung untuk pertanyaan spesifik dan laporan terstruktur jika diminta.
- Menegaskan batas konteks: AI tidak boleh mengarang atau mengklaim telah memeriksa seluruh baris jika konteks hanya berisi ringkasan dan contoh terpilih.
- Memperbarui petunjuk halaman dan placeholder chat agar pengguna memahami bahwa pertanyaan dapat ditulis bebas.


## Ekspor PDF untuk 1 dataset dan 2 dataset

- Menambahkan modul `pdf_export.py` yang menggantikan fungsi `buat_pdf_tabel` lama di `app.py`.
- Halaman Ekspor Data menyediakan pilihan format PDF atau CSV (termasuk paket ZIP berisi seluruh CSV) untuk mode 1 dan 2 dataset. CSV memuat seluruh baris/kolom (UTF-8 BOM).
- Menambahkan *Laporan Lengkap* (1 dataset) dan *Laporan Perbandingan Lengkap* (2 dataset) yang memuat ringkasan, interpretasi, grafik, analisis keluhan, rekomendasi, metodologi, dan lampiran.
- Menambahkan ekspor PDF per tabel untuk kedua mode, termasuk tabel perbandingan sentimen dan kategori keluhan, serta tombol PDF pada panel "Informasi ulasan dilewati".
- PDF dibuat on-demand (tombol Siapkan) dan di-cache di `session_state`; sebelumnya seluruh PDF dihitung ulang pada setiap rerun halaman Ekspor Data.
- Memperbaiki kegagalan pembuatan PDF pada ulasan yang mengandung teks mirip tag (`<b>`, `<`, `&`).
- Memperbaiki emoji/karakter non-Latin yang tampil sebagai kotak hitam dengan menggunakan font Unicode DejaVu Sans dan membuang karakter yang tidak didukung.
- Lebar kolom adaptif, header kolom tidak terpotong, dan batas baris dapat diatur (maks. 5.000) agar dataset besar tidak membekukan aplikasi.
- Mode 2 periode: PDF keluhan/rekomendasi tidak lagi kosong tanpa penjelasan; bagian yang belum tersedia diberi keterangan dan tombolnya dinonaktifkan.
- Model sentimen, preprocessing, BERTopic, dan AI Analyst tidak diubah.
