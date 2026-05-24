# ⚡ Interfaze-Edge: Perception Node & Traceability UI

A local-first, privacy-focused edge perception node inspired by the [Interfaze.ai](https://interfaze.ai/) architecture. Designed for enterprise compliance, this project extracts deterministic, highly accurate data from complex documents (PDFs, invoices, IDs) without sending sensitive raw data to a cloud API.

## 🚀 The Problem it Solves
Modern AI relies on massive LLMs that struggle with deterministic tasks and require data to be sent to external cloud APIs—a non-starter for enterprises with strict data residency requirements (Healthcare, Defense, Finance). Furthermore, standard AI pipelines lack **visual traceability**, making it impossible for human auditors to verify *where* the AI found specific data points.

## 🧠 Core Features

### 1. The Traceability UI (Pixel-to-JSON Auditing)
A Next.js frontend built for compliance teams. When a user hovers over a key-value pair in the generated JSON output, the UI instantly draws a green bounding box over the exact pixels on the original document where that text was extracted.

### 2. Adaptive Cascade Parser (Sub-3 Second Latency)
Solves the "dense PDF latency bottleneck." The API uses an intelligent triage algorithm:
- **Phase 1 (Native Bypass):** Uses `PyMuPDF` to instantly extract text from digital-native PDFs, bypassing the GPU entirely (0.1s latency).
- **Phase 2 (Fallback):** For scanned documents, it falls back to the heavy computer-vision OCR pipeline.

### 3. Dual-Pass OCR & Custom NMS Fusion
Instead of trusting a single model pass, the perception pipeline runs a dual-resolution ensemble (1.0x native and 1.5x upscaled) using PaddleOCR. A custom Intersection-over-Union (IoU) fusion algorithm merges the results, strictly preserving the highest confidence scores.

### 4. Edge-Optimized VRAM Management
Engineered to run efficiently on local hardware. The pipeline is strictly capped at **70% VRAM allocation on an 8GB NVIDIA RTX 3050**, ensuring it can run alongside other background processes without Out-Of-Memory (OOM) crashes. Pre-processing includes OpenCV-based adaptive contrast (CLAHE) and algorithmic deskewing.

---

## 🛠️ Tech Stack
**Backend (The Perception Node):**
* Python 3.11, FastAPI, Uvicorn
* PaddleOCR, OpenCV (cv2), PyMuPDF (fitz)
* PyTorch (CUDA 13.2 compatible)

**Frontend (The Audit UI):**
* Next.js, React, Tailwind CSS

---

## ⚙️ Getting Started

### 1. Start the FastAPI Backend
```bash
cd backend
python -m venv .venv
source .venv/Scripts/activate  # Windows
pip install -r requirements.txt
python main.py
uvicorn main:app --port 8000 --workers 1
---

### **2. Start the frontend**
```bash
cd interfazeai-ui
npm install
npm run dev
