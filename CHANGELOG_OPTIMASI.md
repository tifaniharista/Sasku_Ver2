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
