# Video Caption Pipeline

Prototype pipeline untuk memahami isi video tanpa STT (Speech-to-Text) utama. Menggunakan ekstraksi keyframe berbasis interval + VLM (Vision-Language Model) captioning untuk menghasilkan timeline terstruktur.

## Arsitektur

1. **Keyframe Extraction** — Ambil frame setiap N detik (default 2 detik) dari video
2. **VLM Captioning** — Kirim keyframe ke VLM (Qwen2-VL / LLaVA-OneVision) untuk deskripsi visual detail
3. **Timeline Construction** — Gabungkan deskripsi dengan timestamp ke format JSON

## Struktur Output (JSON)

```json
[
  {
    "start": 0,
    "end": 2,
    "caption": "Seorang pria berbaju merah membuka pintu ruangan yang gelap."
  },
  {
    "start": 2,
    "end": 4,
    "caption": "Pria tersebut menyalakan saklar lampu, terlihat meja kerja berantakan dengan tiga monitor."
  }
]
```

## Instalasi

```bash
pip install -r requirements.txt
```

## Penggunaan

```bash
python pipeline.py video.mp4 output.json
```

## Catatan

- Versi ini menggunakan simulasi captioning (placeholder). Untuk production, ganti fungsi captioning dengan panggilan ke VLM yang sebenarnya (via Hugging Face transformers, Ollama, atau API).
- Scene detection berbasis perubahan adegan (PySceneDetect) bisa ditambahkan di masa depan untuk mengurangi frame yang redundan.

## Referensi

- Ide dari diskusi NotebookLM: "Memahami Video Tanpa STT" (2026-11-30)
- Pipeline: Keyframe extraction → Dense Video Captioning (VLM) → Temporal timeline → LLM reasoning