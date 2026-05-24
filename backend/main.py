"""
Interfaze-Edge SDK — Edge Perception Node  (PaddleOCR Edition v0.5)
═══════════════════════════════════════════════════════════════════
Multi-stage accuracy pipeline:
  Stage 0 ─ Image pre-processing  (deskew, denoise, adaptive contrast)
  Stage 1 ─ Dual-pass OCR         (PaddleOCR det + rec, two DPI scales)
  Stage 2 ─ Result fusion         (NMS-style dedup + confidence merge)
  Stage 3 ─ Column-aware post-proc (FIXED v0.5: robust multi-column
                                    detection for magazines/newspapers,
                                    per-column top-to-bottom sort)

Adaptive Cascade Parser:
  Phase 1 ─ PyMuPDF native text extraction (fast, CPU-only, per-page)
  Phase 2 ─ Fallback to full GPU OCR pipeline if image-only PDF

KEY FIX v0.5: Robust column-aware reading order for dense publications.
  Previously column detection used a 8% valley threshold which failed for
  dense magazine/newspaper layouts (New Yorker, academic papers, etc.)
  where gutters are narrow and text blocks nearly touch column edges.

  New approach:
    1. Project x-centroids onto a fine 1-D histogram.
    2. Smooth with a wider Gaussian kernel (σ=2 bins).
    3. Use scipy.signal.find_peaks on the INVERTED histogram to find
       valleys — more robust than a fixed percentage threshold.
    4. Filter valleys by: minimum gap width (≥2.5% image width) AND
       valley depth (must be ≤20% of the surrounding peaks' average).
    5. Hard cap at MAX_COLUMNS=6 to prevent over-splitting.
    6. Assign blocks to columns, sort column_index ASC → y_top ASC.
    7. NEW: median-split fallback — if no valleys found but block x-range
       suggests multi-column layout, bisect at median centroid gap.

Hardware target: RTX 3050 4-8 GB (CUDA) or CPU fallback.
FastAPI + Uvicorn, zero raw-data egress.
"""

from __future__ import annotations

import io
import math
import time
import uuid
import logging
from typing import Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from paddleocr import PaddleOCR

# Optional scipy for robust valley detection
try:
    from scipy.signal import find_peaks, gaussian
    from scipy.ndimage import convolve1d
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("interfaze-edge")

# ── Constants ─────────────────────────────────────────────────────────────────
MAX_COLUMNS = 6
CONFIDENCE_THRESHOLD = 0.50
# Valley must be ≤ this fraction of the mean of its two flanking peaks
VALLEY_DEPTH_RATIO = 0.20
# Gap in pixel-space must be at least this fraction of image width
MIN_GAP_WIDTH_FRAC = 0.025


# ── Device selection ──────────────────────────────────────────────────────────
def _select_device() -> tuple[bool, str]:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / 1024 ** 3
        log.info("CUDA device: %s  (%.1f GB VRAM)", props.name, vram_gb)
        fraction = 0.70 if vram_gb >= 6 else 0.60
        torch.cuda.set_per_process_memory_fraction(fraction)
        return True, props.name
    log.warning("CUDA unavailable — CPU inference mode.")
    return False, "CPU"


USE_GPU, DEVICE_LABEL = _select_device()


# ── PaddleOCR reader ──────────────────────────────────────────────────────────
def _build_reader(lang: str = "en") -> PaddleOCR:
    return PaddleOCR(
        use_angle_cls=True,
        lang=lang,
        use_gpu=USE_GPU,
        det_db_thresh=0.30,
        det_db_box_thresh=0.45,
        det_db_unclip_ratio=1.7,
        det_limit_side_len=1920,
        rec_batch_num=16,
        drop_score=0.30,
        show_log=False,
        enable_mkldnn=not USE_GPU,
    )


log.info("Loading PaddleOCR (use_gpu=%s) …", USE_GPU)
_READER = _build_reader()
log.info("PaddleOCR ready.")


# ── Pydantic schemas ──────────────────────────────────────────────────────────
class BoundingBox(BaseModel):
    x: int
    y: int
    w: int
    h: int


class TextBlock(BaseModel):
    block_id: str
    text: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bounding_box: BoundingBox
    reading_order: int
    pipeline_stage: str
    column_index: int = Field(default=0, description="0-based column index (left→right)")
    page: int = Field(default=0, description="0-based page index for multi-page PDFs")


class PipelineDiagnostics(BaseModel):
    raw_detections_pass1: int
    raw_detections_pass2: int
    after_nms_fusion: int
    after_confidence_filter: int
    preprocessing_ms: float
    ocr_pass1_ms: float
    ocr_pass2_ms: float
    fusion_ms: float
    parser_type: str = "gpu_ocr"
    columns_detected: int = Field(default=1, description="Number of text columns detected")
    column_boundaries: list[int] = Field(default_factory=list, description="X pixel positions of column split lines")


class PerceptionPayload(BaseModel):
    trace_id: str
    model_id: str = "paddleocr-db-crnn-v4"
    device: str
    image_width: int
    image_height: int
    processing_time_ms: float
    data_left_device: bool = False
    total_blocks: int
    blocks: list[TextBlock]
    full_text: str
    pipeline: PipelineDiagnostics
    total_pages: int = Field(default=1, description="Total pages (PDFs only)")


# ── Stage 0 — Image Pre-processing ───────────────────────────────────────────
def _preprocess(img_np: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(img_np, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_den = cv2.fastNlMeansDenoising(y, h=8, templateWindowSize=7, searchWindowSize=21)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    y_enh = clahe.apply(y_den)
    result = cv2.cvtColor(cv2.merge([y_enh, cr, cb]), cv2.COLOR_YCrCb2RGB)

    gray = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                             minLineLength=80, maxLineGap=10)
    angle = 0.0
    if lines is not None:
        angles = [math.degrees(math.atan2(y2 - y1, x2 - x1))
                  for x1, y1, x2, y2 in lines[:, 0]
                  if abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) <= 5]
        if angles:
            angle = float(np.median(angles))

    if abs(angle) > 0.3:
        h, w = result.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        result = cv2.warpAffine(result, M, (w, h),
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        log.info("Deskewed %.2f°", -angle)
    return result


# ── Stage 1 — Dual-pass OCR ───────────────────────────────────────────────────
def _run_ocr(img_np: np.ndarray, scale: float = 1.0) -> list:
    if scale != 1.0:
        h, w = img_np.shape[:2]
        img_np = cv2.resize(img_np, (int(w * scale), int(h * scale)),
                            interpolation=cv2.INTER_LANCZOS4)
    results = _READER.ocr(img_np, cls=True)
    return results[0] if results and results[0] else []


# ── Stage 2 — NMS fusion ──────────────────────────────────────────────────────
def _quad_to_xywh(quad: list, scale: float = 1.0) -> tuple[int, int, int, int]:
    xs = [pt[0] / scale for pt in quad]
    ys = [pt[1] / scale for pt in quad]
    x, y = int(min(xs)), int(min(ys))
    return x, y, int(max(xs) - x), int(max(ys) - y)


def _iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0]+a[2], a[1]+a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0]+b[2], b[1]+b[3]
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = a[2]*a[3] + b[2]*b[3] - inter
    return inter / union if union > 0 else 0.0


def _fuse(pass1: list, pass2: list, iou_thr: float = 0.45) -> list:
    def _c(raw, scale=1.0, tag="pass1"):
        quad, (text, conf) = raw
        return {"bbox": _quad_to_xywh(quad, scale), "text": text,
                "conf": conf, "tag": tag}

    fused = [_c(r, 1.0, "pass1") for r in pass1]
    for c2 in [_c(r, 1.5, "pass2") for r in pass2]:
        matched = False
        for i, c1 in enumerate(fused):
            if _iou(c2["bbox"], c1["bbox"]) >= iou_thr:
                matched = True
                if c2["conf"] > c1["conf"]:
                    fused[i] = {**c2, "tag": "fused-p2"}
                else:
                    fused[i]["tag"] = "fused-p1"
                break
        if not matched:
            fused.append({**c2, "tag": "pass2-bonus"})
    return fused


# ═════════════════════════════════════════════════════════════════════════════
# Stage 3 — Robust Column-aware reading order  ← KEY FIX v0.5
# ═════════════════════════════════════════════════════════════════════════════

def _smooth_histogram(hist: np.ndarray, sigma_bins: float = 2.0) -> np.ndarray:
    """Gaussian-smooth a 1-D histogram. Uses scipy if available, else manual."""
    if SCIPY_AVAILABLE:
        kernel_size = max(3, int(sigma_bins * 4) | 1)  # odd length
        kernel = gaussian(kernel_size, sigma_bins)
        kernel /= kernel.sum()
        return convolve1d(hist.astype(float), kernel, mode="reflect")
    else:
        # Simple box smooth fallback
        k = max(1, int(sigma_bins))
        return np.convolve(hist.astype(float),
                           np.ones(2*k+1) / (2*k+1), mode="same")


def _detect_columns_robust(
    candidates: list,
    img_width: int,
    min_gap_frac: float = MIN_GAP_WIDTH_FRAC,
) -> list[int]:
    """
    Robust column boundary detection for dense publications
    (magazines, newspapers, academic papers).

    Algorithm:
      1. Build fine x-centroid histogram (1 bin per ~8px).
      2. Gaussian smooth (σ=2 bins) to reduce noise.
      3. Find valleys via inverted-peak detection (scipy) or manual scan.
      4. Filter: valley must be ≤ VALLEY_DEPTH_RATIO × mean of flanking peaks.
      5. Filter: gap width in pixels ≥ min_gap_frac × img_width.
      6. Cap at MAX_COLUMNS-1 splits.
      7. Median-gap fallback: if no valleys but x-spread >> single-column,
         attempt a bisection split at the widest centroid gap.

    Returns sorted list of x-pixel column split positions.
    """
    if not candidates or img_width <= 0:
        return []

    centroids = np.array([c["bbox"][0] + c["bbox"][2] // 2 for c in candidates])
    min_gap_px = img_width * min_gap_frac

    # Fine histogram: ~8px per bin
    n_bins = max(32, img_width // 8)
    hist, edges = np.histogram(centroids, bins=n_bins, range=(0, img_width))
    bin_width_px = img_width / n_bins

    smooth = _smooth_histogram(hist, sigma_bins=2.0)

    splits: list[int] = []

    if SCIPY_AVAILABLE:
        # --- scipy path: find valleys in smooth (= peaks in -smooth) ---
        inv = smooth.max() - smooth
        # Require each valley to be at least (VALLEY_DEPTH_RATIO * global_max) deep
        prominence_needed = smooth.max() * VALLEY_DEPTH_RATIO
        valley_bins, props = find_peaks(
            inv,
            prominence=prominence_needed,
            width=max(1, int(min_gap_px / bin_width_px)),
        )
        for vb in valley_bins:
            x_split = int((edges[vb] + edges[vb + 1]) / 2)
            # Flanking check: valley value ≤ VALLEY_DEPTH_RATIO * avg(left_peak, right_peak)
            left_peak  = smooth[:vb].max()  if vb > 0           else smooth.max()
            right_peak = smooth[vb+1:].max() if vb < n_bins - 1 else smooth.max()
            avg_flanks = (left_peak + right_peak) / 2
            if avg_flanks > 0 and smooth[vb] / avg_flanks <= VALLEY_DEPTH_RATIO:
                splits.append(x_split)
    else:
        # --- Manual valley scan (no scipy) ---
        in_gap = False
        gap_start_x = 0
        for i, v in enumerate(smooth):
            x_mid = int((edges[i] + edges[i + 1]) / 2)
            threshold = smooth.max() * VALLEY_DEPTH_RATIO
            if v <= threshold:
                if not in_gap:
                    in_gap = True
                    gap_start_x = x_mid
            else:
                if in_gap:
                    in_gap = False
                    gap_end_x = x_mid
                    if gap_end_x - gap_start_x >= min_gap_px:
                        splits.append((gap_start_x + gap_end_x) // 2)

    # ── Median-gap fallback ────────────────────────────────────────────────
    if not splits and len(centroids) >= 10:
        sorted_c = np.sort(centroids)
        gaps = np.diff(sorted_c)
        if len(gaps) > 0:
            max_gap_idx = int(np.argmax(gaps))
            max_gap_px  = gaps[max_gap_idx]
            # Only split if the widest gap is substantially larger than the median gap
            if max_gap_px > np.median(gaps) * 3 and max_gap_px >= min_gap_px:
                split_x = int((sorted_c[max_gap_idx] + sorted_c[max_gap_idx + 1]) / 2)
                splits.append(split_x)
                log.info("Column detection: median-gap fallback split at x=%d (gap=%.0fpx)",
                         split_x, max_gap_px)

    # Sort and cap
    splits = sorted(set(splits))
    if len(splits) >= MAX_COLUMNS:
        # Keep the MAX_COLUMNS-1 deepest valleys
        log.warning("Column detection: capping %d splits → %d", len(splits), MAX_COLUMNS - 1)
        splits = splits[:MAX_COLUMNS - 1]

    log.info("Column detection: %d split(s) at x=%s → %d columns",
             len(splits), splits, len(splits) + 1)
    return splits


def _assign_columns(candidates: list, splits: list[int]) -> list:
    """Assign a column_index (0-based, left→right) to each candidate."""
    for c in candidates:
        x_cen = c["bbox"][0] + c["bbox"][2] // 2
        col = 0
        for s in splits:
            if x_cen > s:
                col += 1
        c["column_index"] = col
    return candidates


def _postprocess(candidates: list, img_width: int = 0) -> tuple[list, int, list[int]]:
    """
    Filter low-confidence blocks, detect columns robustly, assign column indices,
    then sort: column_index ASC → y_top ASC → x_centroid ASC.

    Returns (sorted_candidates, n_columns, split_positions).
    """
    filtered = [c for c in candidates
                if c.get("conf", 0) >= CONFIDENCE_THRESHOLD and c["text"].strip()]

    splits = _detect_columns_robust(filtered, img_width)
    n_cols = len(splits) + 1 if filtered else 1
    filtered = _assign_columns(filtered, splits)

    def _sort_key(c):
        x, y, w, h = c["bbox"]
        return (c["column_index"], y, x + w // 2)

    return sorted(filtered, key=_sort_key), n_cols, splits


# ══════════════════════════════════════════════════════════════════════════════
# Adaptive Cascade Parser — Phase 1 (PyMuPDF native)
# ══════════════════════════════════════════════════════════════════════════════
_NATIVE_DENSITY_THRESHOLD = 50
def _merge_nearby_blocks(
    candidates: list[dict],
    page_height: int,
    merge_gap_px: int = 6,
) -> list[dict]:
    """
    Merge vertically adjacent blocks in the same column that are
    separated by less than merge_gap_px — catches paragraphs that
    PyMuPDF splits across block boundaries.
    """
    if not candidates:
        return candidates

    merged: list[dict] = []
    prev = dict(candidates[0])  # copy

    for cur in candidates[1:]:
        same_col  = cur["column_index"] == prev["column_index"]
        same_page = cur["page"] == prev["page"]
        px, py, pw, ph = prev["bbox"]
        cx, cy, cw, ch = cur["bbox"]
        gap = cy - (py + ph)

        if same_col and same_page and 0 <= gap <= merge_gap_px:
            # Merge: extend bounding box, join text
            new_x = min(px, cx)
            new_y = py
            new_w = max(px + pw, cx + cw) - new_x
            new_h = (cy + ch) - py
            prev["bbox"]  = (new_x, new_y, new_w, new_h)
            prev["text"]  = prev["text"] + " " + cur["text"]
        else:
            merged.append(prev)
            prev = dict(cur)

    merged.append(prev)
    return merged

# ✅ Fix: get actual page dimensions from PyMuPDF before closing doc
# Add this helper function above _adaptive_triage:

def _get_pdf_page_dimensions(raw_bytes: bytes) -> tuple[int, int]:
    """Returns (width_pts, height_pts) of page 0 in PDF points."""
    if not PYMUPDF_AVAILABLE:
        return 0, 0
    try:
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        page = doc[0]
        w, h = int(page.rect.width), int(page.rect.height)
        doc.close()
        return w, h
    except Exception:
        return 0, 0


def _adaptive_triage(
    raw_bytes: bytes,
    content_type: str,
) -> tuple[Optional[list[dict]], str, int, list[int]]:
    """
    Returns (candidates | None, parser_type, total_pages, column_splits).
    candidates is None → fall through to GPU OCR.

    KEY FIX: Extract at BLOCK level (not span level) so full paragraphs,
    headings, and sentences stay together as single text blocks.
    Lines within a block are joined with a space.
    """
    if not PYMUPDF_AVAILABLE or content_type != "application/pdf":
        return None, "gpu_ocr", 1, []

    try:
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        total_pages = len(doc)
        all_candidates: list[dict] = []
        all_splits: list[int] = []
        total_words = 0

        for pg_idx in range(total_pages):
            page = doc[pg_idx]
            pw = int(page.rect.width)
            ph = int(page.rect.height)

            page_candidates: list[dict] = []

            # ── Use block-level extraction ─────────────────────────────
            # get_text("blocks") returns:
            #   (x0, y0, x1, y1, text, block_no, block_type)
            # block_type 0 = text, 1 = image
            blocks_raw = page.get_text("blocks", sort=True)

            for blk in blocks_raw:
                x0, y0, x1, y1, raw_text, _blk_no, blk_type = blk

                # Skip image blocks
                if blk_type != 0:
                    continue

                # Clean and join lines within the block
                lines = [ln.strip() for ln in raw_text.split("\n") if ln.strip()]
                if not lines:
                    continue

                text = " ".join(lines)
                total_words += len(text.split())

                page_candidates.append({
                    "bbox": (
                        int(x0),
                        int(y0),
                        max(1, int(x1 - x0)),
                        max(1, int(y1 - y0)),
                    ),
                    "text": text,
                    "conf": 0.99,
                    "tag": "native_metadata",
                    "column_index": 0,
                    "page": pg_idx,
                })

            # Detect columns for this page and assign
            splits = _detect_columns_robust(page_candidates, pw)
            all_splits.extend(splits)
            page_candidates = _assign_columns(page_candidates, splits)
            page_candidates = _merge_nearby_blocks(page_candidates, ph)
            def _sk(c):
                x, y, w, h = c["bbox"]
                return (c["column_index"], y, x + w // 2)

            all_candidates.extend(sorted(page_candidates, key=_sk))

        doc.close()

        avg = total_words / max(total_pages, 1)
        log.info("Triage: avg_words_per_page=%.1f  threshold=%d", avg, _NATIVE_DENSITY_THRESHOLD)

        if avg >= _NATIVE_DENSITY_THRESHOLD and all_candidates:
            log.info("Triage → native_metadata fast-path (%d blocks).", len(all_candidates))
            return all_candidates, "native_metadata", total_pages, sorted(set(all_splits))
        else:
            log.info("Triage → gpu_ocr (low text density).")
            return None, "gpu_ocr", total_pages, []

    except Exception as exc:
        log.warning("Adaptive triage failed (%s) → gpu_ocr fallback.", exc)
        return None, "gpu_ocr", 1, []


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Interfaze-Edge Perception Node",
    description=(
        "On-premise Perception Layer — PaddleOCR dual-pass + "
        "robust column-aware reading order (v0.5) + Adaptive Cascade (PyMuPDF)."
    ),
    version="0.5.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["infra"])
async def health():
    return {
        "status": "ok",
        "device": DEVICE_LABEL,
        "cuda_available": USE_GPU,
        "model": "paddleocr-db-crnn-v4",
        "pymupdf_available": PYMUPDF_AVAILABLE,
        "scipy_available": SCIPY_AVAILABLE,
        "version": "0.5.0",
        "fixes": [
            "robust-column-detection-v0.5",
            "scipy-valley-detection",
            "median-gap-fallback",
            "4gb-vram-safe",
        ],
    }


@app.post("/perceive", response_model=PerceptionPayload, tags=["perception"])
async def perceive(
    file: UploadFile = File(...),
    use_adaptive_parser: bool = Form(default=True),
) -> PerceptionPayload:
    ALLOWED = {
        "image/jpeg", "image/png", "image/webp",
        "image/bmp", "image/tiff", "application/pdf",
    }
    if file.content_type not in ALLOWED:
        raise HTTPException(415, f"Unsupported: {file.content_type}")

    raw_bytes = await file.read()
    if len(raw_bytes) > 50 * 1024 * 1024:
        raise HTTPException(413, "File exceeds 50 MB.")

    t_total = time.perf_counter()
    total_pages = 1

    # ── Adaptive Cascade Phase 1 ──────────────────────────────────────────
    if use_adaptive_parser:
        native_cands, parser_type, total_pages, native_splits = _adaptive_triage(
            raw_bytes, file.content_type)

        if native_cands is not None:
            total_ms = (time.perf_counter() - t_total) * 1000
            max_col = max((c.get("column_index", 0) for c in native_cands), default=0)
            n_cols = max_col + 1

            pdf_w, pdf_h = _get_pdf_page_dimensions(raw_bytes)
            
            blocks: list[TextBlock] = []
            for order, c in enumerate(native_cands):
                x, y, w, h = c["bbox"]
                blocks.append(TextBlock(
                    block_id=f"blk_{order:04d}",
                    text=c["text"].strip(),
                    confidence=round(float(c["conf"]), 4),
                    bounding_box=BoundingBox(x=x, y=y, w=w, h=h),
                    reading_order=order,
                    pipeline_stage=c["tag"],
                    column_index=c.get("column_index", 0),
                    page=c.get("page", 0),
                ))

            return PerceptionPayload(
                trace_id=str(uuid.uuid4()),
                model_id="pymupdf-native-v1",
                device="CPU",
                image_width=pdf_w,
                image_height=pdf_h,
                processing_time_ms=round(total_ms, 2),
                data_left_device=False,
                total_blocks=len(blocks),
                blocks=blocks,
                full_text=" ".join(b.text for b in blocks),
                total_pages=total_pages,
                pipeline=PipelineDiagnostics(
                    raw_detections_pass1=len(native_cands),
                    raw_detections_pass2=0,
                    after_nms_fusion=len(native_cands),
                    after_confidence_filter=len(blocks),
                    preprocessing_ms=0.0,
                    ocr_pass1_ms=0.0,
                    ocr_pass2_ms=0.0,
                    fusion_ms=0.0,
                    parser_type="native_metadata",
                    columns_detected=n_cols,
                    column_boundaries=native_splits,
                ),
            )

    # ── Phase 2 / direct image — full GPU OCR pipeline ────────────────────
    if file.content_type == "application/pdf":
        if not PYMUPDF_AVAILABLE:
            raise HTTPException(422, "PyMuPDF not installed; cannot rasterise PDF.")
        try:
            doc = fitz.open(stream=raw_bytes, filetype="pdf")
            total_pages = len(doc)
            page = doc[0]
            mat = fitz.Matrix(150 / 72, 150 / 72)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            doc.close()
            pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        except Exception as exc:
            raise HTTPException(400, f"Could not rasterise PDF: {exc}") from exc
    else:
        try:
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except Exception as exc:
            raise HTTPException(400, f"Could not decode image: {exc}") from exc

    img_w, img_h = pil_img.size
    img_np = np.array(pil_img)

    # Stage 0
    t0 = time.perf_counter()
    img_proc = _preprocess(img_np)
    preproc_ms = (time.perf_counter() - t0) * 1000

    # Stage 1a
    t0 = time.perf_counter()
    raw1 = _run_ocr(img_proc, 1.0)
    pass1_ms = (time.perf_counter() - t0) * 1000
    log.info("OCR pass-1 (%d) %.0f ms", len(raw1), pass1_ms)

    # Stage 1b
    t0 = time.perf_counter()
    raw2 = _run_ocr(img_proc, 1.5)
    pass2_ms = (time.perf_counter() - t0) * 1000
    log.info("OCR pass-2 (%d) %.0f ms", len(raw2), pass2_ms)

    # Stage 2
    t0 = time.perf_counter()
    fused = _fuse(raw1, raw2)
    fusion_ms = (time.perf_counter() - t0) * 1000

    # Stage 3 — robust column-aware sort
    final, n_cols, col_splits = _postprocess(fused, img_width=img_w)
    log.info("Columns detected: %d  splits: %s", n_cols, col_splits)

    total_ms = (time.perf_counter() - t_total) * 1000

    blocks: list[TextBlock] = []
    for order, c in enumerate(final):
        x, y, w, h = c["bbox"]
        blocks.append(TextBlock(
            block_id=f"blk_{order:04d}",
            text=c["text"].strip(),
            confidence=round(float(c["conf"]), 4),
            bounding_box=BoundingBox(x=x, y=y, w=w, h=h),
            reading_order=order,
            pipeline_stage=c["tag"],
            column_index=c.get("column_index", 0),
            page=0,
        ))

    payload = PerceptionPayload(
        trace_id=str(uuid.uuid4()),
        model_id="paddleocr-db-crnn-v4",
        device=DEVICE_LABEL,
        image_width=img_w,
        image_height=img_h,
        processing_time_ms=round(total_ms, 2),
        data_left_device=False,
        total_blocks=len(blocks),
        blocks=blocks,
        full_text=" ".join(b.text for b in blocks),
        total_pages=total_pages,
        pipeline=PipelineDiagnostics(
            raw_detections_pass1=len(raw1),
            raw_detections_pass2=len(raw2),
            after_nms_fusion=len(fused),
            after_confidence_filter=len(final),
            preprocessing_ms=round(preproc_ms, 2),
            ocr_pass1_ms=round(pass1_ms, 2),
            ocr_pass2_ms=round(pass2_ms, 2),
            fusion_ms=round(fusion_ms, 2),
            parser_type="gpu_ocr",
            columns_detected=n_cols,
            column_boundaries=col_splits,
        ),
    )

    if USE_GPU:
        torch.cuda.empty_cache()

    log.info("trace=%s  parser=gpu_ocr  cols=%d  splits=%s  blocks=%d  %.0f ms",
             payload.trace_id, n_cols, col_splits, payload.total_blocks,
             payload.processing_time_ms)
    return payload


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False, workers=1)