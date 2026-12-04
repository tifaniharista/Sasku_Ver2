# Metode Analisis Keluhan FnB pada Aplikasi

## Tujuan
Mengidentifikasi kelompok permasalahan pada ulasan yang telah diprediksi memiliki sentimen negatif. Analisis keluhan dijalankan terpisah dari prediksi sentimen agar tombol prediksi tetap ringan.

## Alur
1. Mengambil baris dengan `prediksi_sentimen == negatif`.
2. Melakukan preprocessing ringan yang sama dengan aplikasi: lowercase, penghapusan URL, simbol, dan spasi berlebih. Tidak menggunakan Sastrawi.
3. Membentuk representasi numerik dokumen menggunakan TF-IDF dan TruncatedSVD.
4. Menjalankan BERTopic: reduksi dimensi UMAP, pengelompokan HDBSCAN, dan representasi topik.
5. Menggunakan c-TF-IDF internal BERTopic (`ClassTfidfTransformer`) untuk mengambil istilah representatif setiap topik.
6. Melakukan Keyword-Based Classification: mencocokkan kata kunci c-TF-IDF dengan taksonomi kategori keluhan FnB.
7. Jika topik merupakan outlier atau tidak terpetakan, sistem mencoba pencocokan kata kunci langsung pada teks ulasan. Jika tetap tidak cocok, ulasan diberi status `Perlu ditinjau`.
8. Menghitung frekuensi kategori dan menyusun urutan prioritas peninjauan.

## Taksonomi awal FnB
- Rasa dan cita rasa
- Kualitas dan kesegaran produk
- Kondisi dan kemasan produk
- Porsi dan kuantitas produk
- Harga dan kesesuaian nilai
- Kebersihan dan keamanan pangan
- Pengiriman dan pelayanan penjual

Taksonomi ini adalah kamus awal aplikasi, bukan label ground-truth. Kata kunci perlu ditinjau dan disesuaikan berdasarkan domain dataset dan hasil validasi manual.

## Kinerja dan batasan
- Analisis keluhan hanya berjalan ketika pengguna menekan tombol `Jalankan Analisis Keluhan`.
- Maksimal 8.000 dokumen negatif dipakai untuk fitting BERTopic pada satu eksekusi. Jika lebih banyak, sampel deterministik digunakan untuk clustering dan dokumen sisanya dipetakan dengan `transform`.
- Embedding menggunakan TF-IDF + TruncatedSVD agar tidak memerlukan model sentence-transformer besar.
- UMAP dan HDBSCAN tetap digunakan sebagai komponen BERTopic.
- BERTopic dapat menandai dokumen sebagai outlier (`Topic -1`). Dokumen tersebut tetap diperiksa dengan fallback keyword pada teks aslinya.
- Frekuensi menunjukkan jumlah ulasan yang dipetakan ke kategori, bukan tingkat keparahan. Satu ulasan dapat masuk ke lebih dari satu kategori.
- Topik dan kategori perlu divalidasi secara manual. Jangan menyimpulkan penyebab masalah hanya dari frekuensi.

## Pengujian sebelum digunakan untuk penelitian
1. Jalankan aplikasi dengan dataset kecil yang memiliki variasi keluhan FnB.
2. Periksa kata kunci c-TF-IDF dan topic ID.
3. Bandingkan kategori otomatis dengan kategori manual pada sampel ulasan.
4. Catat jumlah ulasan yang teridentifikasi, outlier, dan `Perlu ditinjau`.
5. Uji dataset besar dan dua periode, serta pastikan kategori yang dibandingkan tetap sama.
