# id-search

[![ci](https://github.com/luthfidi/id-search/actions/workflows/ci.yml/badge.svg)](https://github.com/luthfidi/id-search/actions/workflows/ci.yml) [English](README.md) · [Halaman hasil](https://luthfidi.github.io/id-search/)

Untuk pertanyaan berbahasa Indonesia, apakah pencarian makna lebih baik daripada pencarian kata kunci?

**Sendirian, tidak. Digabung, ya.** Soal yang meleset di keduanya berbeda.

Aku pernah membuat chatbot arsip berita yang mencari dengan kata kunci, dan aku ingin tahu apa saja yang terlewat. Jadi pilihannya kubandingkan dengan [MIRACL](https://huggingface.co/datasets/miracl/miracl), kumpulan soal publik berbahasa Indonesia. Di sana orang sudah menandai potongan Wikipedia mana yang menjawab tiap soal.

| 960 soal, 50.000 potongan teks | Ada teks yang benar di lima besar | nDCG@10 |
|---|---:|---:|
| Pencarian kata bawaan Postgres | 76,8% | 0,524 |
| Kata kunci (BM25) | 88,0% | 0,681 |
| Makna, model umum | 68,9% | 0,457 |
| Makna, model yang sama setelah kulatih | 76,0% | 0,518 |
| Makna, model khusus pencarian ([multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)) | 88,5% | 0,667 |
| **Kata kunci dan makna (e5) digabung** | **93,2%** | **0,747** |

nDCG@10 bernilai 1 kalau semua teks yang benar ada di urutan teratas, dan turun kalau letaknya makin ke bawah. Semua nilai beserta rentang 95%-nya ada di [results/scores.json](results/scores.json).

- Gabungan unggul 5,2 poin dari kata kunci (rentang 95%: 3,4 sampai 7,1).
- Makna saja tidak mengalahkan kata kunci. Selisihnya 0,5 poin dan bisa jadi kebetulan (-1,9 sampai 2,9).
- Ada 68 soal yang cuma ketemu lewat kata kunci, dan 73 yang cuma ketemu lewat makna. [Lihat soalnya](https://luthfidi.github.io/id-search/).

## Cara kerjanya

```mermaid
flowchart LR
  Q["Pertanyaan"] --> K["BM25<br>kata langka lebih bernilai"]
  Q --> E["e5<br>teks jadi 384 angka"]
  E --> V["pgvector<br>teks terdekat"]
  K --> F["Dua daftar digabung<br>menurut urutan"]
  V --> F
  F --> T["Lima besar"]
```

Skor kedua daftar memakai skala yang berbeda, jadi yang dihitung cuma urutannya. Tiap teks dapat nilai 1 / (60 + posisi) dari setiap daftar, sehingga teks yang muncul di dua daftar naik peringkatnya.

![Halaman pencarian: satu pertanyaan dengan hasil kata kunci, makna, dan gabungan](docs/search.png)

## Yang akan kupakai

Gabungan, untuk chatbot dengan teks berbahasa Indonesia. Tambahannya 30 sampai 40 ms per pertanyaan di dua inti CPU, dan satu model berukuran 470 MB. Kalau itu terlalu berat, mulai dari BM25 saja. Hasilnya jauh di atas pencarian kata bawaan Postgres, yang peringkatnya tidak tahu seberapa langka sebuah kata.

Model embedding umum tidak akan kupasang dengan harapan mengalahkan kata kunci. Di uji ini hasilnya paling bawah.

## 65 soal yang meleset, dibaca satu per satu

Di 65 soal, gabungan tidak punya teks bertanda benar di lima besarnya. Hasilnya kubaca sendiri.

| Yang kutemukan | Soal |
|---|---:|
| Topiknya benar, tetapi jawabannya tidak ada | 35 |
| Jawabannya ada, cuma tidak ditandai | 27 |
| Pertanyaannya tidak jelas | 2 |
| Hasilnya membahas hal lain | 1 |

Jadi sebagian yang meleset itu karena tandanya belum lengkap. Untuk "Siapa pendiri hotel Hyatt Regency?", lima besarnya memuat artikel tentang pendiri jaringan Hyatt. Ini bacaan satu orang ([catatanku](results/misses.tsv)), jadi nilainya tidak kuubah.

## Diketik seperti chat

Soal ujinya memakai bahasa formal. Aku mengetik ulang 50 di antaranya seperti mengirim pesan ke teman ([daftarnya](results/chat.tsv)).

| Ada teks yang benar di lima besar | Formal | Chat |
|---|---:|---:|
| Kata kunci (BM25) | 94% | 90% |
| Makna (e5) | 88% | 88% |
| Digabung | 96% | 94% |

Lima puluh soal terlalu sedikit untuk memastikan. Penurunan terbesarnya cuma dua soal, dan itu bisa kebetulan. Soal yang meleset lebih banyak memberi petunjuk:

- **Sudah dibetulkan:** "ngo dinh diem" tanpa aksen Vietnam kehilangan jawabannya di kata kunci, karena "Ngô" dan "ngo" dihitung sebagai dua kata. Sekarang aksen diabaikan. Sebelumnya kata kunci ada di 88% di sini. Di 960 soal, tidak ada persentase yang berubah, jadi aku cuma bisa bilang perbaikan ini tidak merugikan.
- **Belum:** "kapan india merdeka?" kehilangan jawabannya di kata kunci. Soal formalnya menanyakan "hari kemerdekaan".
- **Belum:** singkatan "gamki" (Gerakan Angkatan Muda Kristen Indonesia) kehilangan jawabannya di makna dan gabungan.

Dua soal tidak sengaja berubah arti, satu karena salah ketik dan satu karena ada kata yang hilang. Tanpa keduanya, hasil gaya chat menjadi 92%, 88%, dan 94%.

## Yang kuperiksa ulang

- **Apakah BM25 ini benar?** Di koleksi penuh berisi 1,4 juta teks nilainya 0,445. Hasil yang diterbitkan 0,449.
- **Apakah soal ujian bocor ke latihan?** Awalnya ya. Ada 42 soal latihan yang sama dengan soal ujian, dan 196 lagi habis jawabannya setelah teks jawaban ujian kukeluarkan. Semuanya dibuang sebelum latihan dimulai.
- **Apakah e5 sudah tahu jawabannya?** Pembuatnya melatih e5 dengan soal latihan MIRACL, dan separuh soal ujian berbagi teks jawaban dengan soal latihan itu. Di 471 soal yang tidak berbagi apa pun, gabungan tetap unggul: 90,7% lawan 86,0%.
- **Apakah layanannya sebaik tabel di atas?** Hampir. Tabel itu membandingkan pertanyaan dengan semua vektor. Layanannya memakai indeks, yang lebih cepat tetapi melewatkan sebagian teks: 92,8% untuk gabungan.

## Yang tidak dibuktikan angka ini

- Mencari di 50.000 teks lebih mudah daripada di 1,4 juta. Jangan bandingkan nilainya dengan hasil terbitan lain.
- Teks yang belum pernah dinilai orang dihitung salah. Ini lebih merugikan pencarian makna: baru 53% dari sepuluh besarnya yang pernah dinilai, sedangkan kata kunci 64%.
- Modelnya membaca 128 token pertama, dan 38% teks lebih panjang dari itu. BM25 membaca semuanya.

## Menjalankannya

Perlu Python 3.12, [uv](https://docs.astral.sh/uv/), Docker, memori 3 GB, dan ruang disk 3 GB di luar image Docker.

```sh
uv sync
uv run python -m idsearch.download    # soal, teks, dan dua model, 1,1 GB
uv run python -m idsearch.data        # buang kebocoran, pilih 50.000 teks
uv run python -m idsearch.encode e5   # satu vektor per teks, sekitar satu jam di dua inti CPU
docker compose up                     # http://localhost:8000
```

Supaya tidak menunggu satu jam, ganti baris ketiga dan keempat dengan berkas yang sudah jadi:

```sh
curl -L --output-dir data --remote-name-all https://github.com/luthfidi/id-search/releases/download/data-v1/{passages.jsonl,e5.npy}
```

`GET /search?q=siapa penemu telepon&method=combined&top=5` menjawab dalam JSON. Isi `method` bisa `keyword`, `meaning`, atau `combined`.

Cara mengulang ujinya, daftar isi tiap berkas, dan lisensi sumbernya ada di [README bahasa Inggris](README.md#run-it).
