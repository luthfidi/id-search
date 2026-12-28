# id-search

[![ci](https://github.com/luthfidi/id-search/actions/workflows/ci.yml/badge.svg)](https://github.com/luthfidi/id-search/actions/workflows/ci.yml) [English](README.md) · [Halaman hasil](https://luthfidi.github.io/id-search/)

Saya pernah membuat chatbot arsip berita yang mencari artikelnya dengan keyword search. Dari situ saya ingin tahu apa saja yang tidak ketemu dengan cara itu, dan apakah semantic search lebih bagus untuk pertanyaan bahasa Indonesia.

Ternyata kalau dipakai sendiri, semantic search hasilnya kurang lebih sama dengan keyword. Yang jelas lebih bagus adalah gabungan keduanya, karena soal yang gagal di satu cara sering ketemu di cara yang lain.

Datanya dari [MIRACL](https://huggingface.co/datasets/miracl/miracl), dataset publik berisi pertanyaan yang jawabannya sudah ditandai orang di artikel Wikipedia. Saya memakai 960 soal bahasa Indonesianya dan 50.000 potongan artikel.

| Cara mencari | Ada jawaban di 5 teratas | nDCG@10 |
|---|---:|---:|
| Full-text search bawaan Postgres | 76,8% | 0,524 |
| Keyword (BM25) | 88,0% | 0,681 |
| Semantic, model umum | 68,9% | 0,457 |
| Semantic, model umum yang saya latih lagi | 76,0% | 0,518 |
| Semantic, model khusus pencarian ([multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)) | 88,5% | 0,667 |
| **Gabungan BM25 dan e5** | **93,2%** | **0,747** |

nDCG@10 ikut menghitung posisi. Nilainya 1 kalau semua jawaban ada di urutan paling atas, dan makin kecil kalau jawabannya makin ke bawah. Angka lengkapnya ada di [results/scores.json](results/scores.json).

Gabungan unggul 5,2 poin dari keyword (rentang 95%: 3,4 sampai 7,1). Semantic sendirian hanya unggul 0,5 poin (-1,9 sampai 2,9), jadi belum bisa dibilang lebih bagus. Ada 68 soal yang hanya ketemu lewat keyword dan 73 yang hanya ketemu lewat semantic. Semuanya bisa dilihat di [halaman hasil](https://luthfidi.github.io/id-search/).

## Cara kerja

```mermaid
flowchart LR
  Q["Pertanyaan"] --> K["BM25<br>kata yang jarang muncul<br>nilainya lebih besar"]
  Q --> E["e5<br>teks jadi 384 angka"]
  E --> V["pgvector<br>cari yang paling dekat"]
  K --> F["Gabungkan dua daftar<br>menurut posisi"]
  V --> F
  F --> T["5 teratas"]
```

Skor BM25 dan e5 skalanya beda, jadi tidak bisa langsung dijumlahkan. Yang dipakai hanya posisinya. Setiap potongan dapat nilai 1 / (60 + posisi) dari tiap daftar, lalu nilainya dijumlahkan. Potongan yang ada di dua daftar jadi naik urutannya.

![Halaman pencarian: satu pertanyaan, dengan hasil dari keyword, semantic, dan gabungan](docs/search.png)

## Mana yang saya pakai

Untuk chatbot berbahasa Indonesia, saya akan memakai gabungan. Tambahannya 30 sampai 40 ms per pertanyaan di dua core CPU dan satu model berukuran 470 MB. Kalau itu terlalu berat, BM25 saja sudah cukup bagus. Hasilnya jauh di atas full-text search bawaan Postgres, yang tidak memperhitungkan seberapa jarang sebuah kata muncul.

Model embedding umum tidak akan saya pakai untuk ini. Hasilnya paling rendah, dan setelah saya latih pun masih kalah dari BM25.

## 65 soal yang gagal

Untuk 65 soal, tidak ada potongan bertanda benar di 5 teratas gabungan. Saya baca hasilnya satu per satu.

| Yang saya temukan | Jumlah soal |
|---|---:|
| Topiknya benar, tetapi jawabannya tidak ada | 35 |
| Jawabannya ada, tetapi tidak ditandai di dataset | 27 |
| Pertanyaannya sendiri tidak jelas | 2 |
| Hasilnya membahas hal lain | 1 |

Contoh yang tidak ditandai: "Siapa pendiri hotel Hyatt Regency?". Artikel tentang pendiri jaringan Hyatt sudah masuk 5 teratas, tetapi tetap dihitung salah. Karena yang membaca hanya saya sendiri ([catatannya di sini](results/misses.tsv)), angka di tabel pertama tidak saya ubah.

## Kalau diketik seperti chat

Soal di MIRACL bahasanya formal, jadi 50 soal saya ketik ulang seperti kalau saya bertanya ke teman ([daftarnya](results/chat.tsv)).

| Ada jawaban di 5 teratas | Formal | Chat |
|---|---:|---:|
| Keyword (BM25) | 94% | 90% |
| Semantic (e5) | 88% | 88% |
| Gabungan | 96% | 94% |

Selisih terbesarnya hanya dua soal, jadi 50 soal ini belum membuktikan apa-apa. Saya lebih banyak belajar dari soal yang gagal.

"ngo dinh diem" tanpa aksen Vietnam tadinya tidak ketemu lewat keyword, karena "Ngô" dan "ngo" dianggap dua kata yang berbeda. Ini sudah saya betulkan dengan mengabaikan aksen, dan hasil keyword untuk gaya chat naik dari 88% ke 90%. Di 960 soal formal tidak ada persentase yang berubah.

Dua yang lain belum beres. "kapan india merdeka?" gagal lewat keyword, padahal versi formalnya yang memakai "hari kemerdekaan" ketemu. Singkatan "gamki" (Gerakan Angkatan Muda Kristen Indonesia) gagal di semantic dan di gabungan.

Waktu mengetik ulang, ada dua soal yang artinya ikut berubah: satu salah ketik, satu lagi kurang satu kata. Tanpa dua soal itu, hasil gaya chat menjadi 92%, 88%, dan 94%.

## Yang sudah saya cek

- BM25 di sini tidak memakai library pencarian, jadi hasilnya saya bandingkan dengan yang sudah terbit. Di koleksi penuh (1,4 juta potongan) nilainya 0,445, sedangkan di paper MIRACL 0,449.
- Soal uji sempat bocor ke data latihan. Ada 42 soal latihan yang sama dengan soal uji, dan 196 soal lain yang tidak punya jawaban lagi setelah potongan jawaban dari soal uji saya keluarkan. Semuanya dibuang sebelum modelnya dilatih.
- e5 dilatih pembuatnya dengan soal latihan MIRACL, dan separuh soal uji punya jawaban yang sama dengan soal latihan itu. Jadi 471 soal yang tidak beririsan saya hitung terpisah. Gabungan tetap unggul, 90,7% lawan 86,0%.
- Angka di tabel pertama didapat dengan membandingkan pertanyaan ke semua vektor. Service-nya memakai index supaya lebih cepat, dan index kadang melewatkan potongan. Hasil gabungan di service jadi 92,8%.

## Batasannya

- Mencari di 50.000 potongan lebih mudah daripada di 1,4 juta, jadi jangan bandingkan angka ini dengan hasil terbitan lain.
- Potongan yang belum pernah dinilai orang dihitung salah. Yang lebih rugi semantic search: dari 10 teratasnya baru 53% yang pernah dinilai, sedangkan keyword 64%.
- e5 hanya membaca 128 token pertama, dan 39% potongan lebih panjang dari itu. BM25 membaca semuanya.

## Menjalankan di komputer sendiri

Yang diperlukan: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker, RAM 3 GB, dan disk 3 GB di luar image Docker.

```sh
uv sync
uv run python -m idsearch.download    # soal, potongan artikel, dan dua model, 1,1 GB
uv run python -m idsearch.data        # buang yang bocor, pilih 50.000 potongan
uv run python -m idsearch.encode e5   # hitung vektornya, sekitar satu jam di dua core CPU
docker compose up                     # http://localhost:8000
```

Kalau tidak mau menunggu satu jam, ganti baris ketiga dan keempat dengan mengunduh hasil jadinya:

```sh
curl -L --output-dir data --remote-name-all https://github.com/luthfidi/id-search/releases/download/data-v1/{passages.jsonl,e5.npy}
```

API-nya `GET /search?q=siapa penemu telepon&method=combined&top=5`, dan jawabannya JSON. `method` bisa diisi `keyword`, `meaning`, atau `combined`.

Cara mengulang pengujian, isi tiap file, dan lisensi datanya ada di [README bahasa Inggris](README.md#run-it).
