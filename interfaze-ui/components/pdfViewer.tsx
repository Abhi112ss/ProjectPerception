"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import "react-pdf/dist/Page/AnnotationLayer.css";
import "react-pdf/dist/Page/TextLayer.css";

// ✅ Fix #2: correct worker URL for pdfjs v4+ / v5+
// The CDN path changed — use unpkg which mirrors the exact installed version
pdfjs.GlobalWorkerOptions.workerSrc = `https://unpkg.com/pdfjs-dist@${pdfjs.version}/build/pdf.worker.min.mjs`;

// ─── Types (copy from page.tsx or import from a shared types file) ─────────

interface BoundingBox { x: number; y: number; w: number; h: number }

interface TextBlock {
  block_id: string;
  text: string;
  confidence: number;
  bounding_box: BoundingBox;
  reading_order: number;
  pipeline_stage: string;
  column_index: number;
  page: number;
}

const STAGE_COLORS: Record<string, string> = {
  "pass1":           "#60a5fa",
  "pass2-bonus":     "#f472b6",
  "fused-p1":        "#34d399",
  "fused-p2":        "#a78bfa",
  "native_metadata": "#fb923c",
};

// ─── Canvas overlay (same drawOverlay function from your page.tsx) ──────────

function drawOverlay(
  canvas: HTMLCanvasElement,
  blocks: TextBlock[],
  activeId: string | null,
  pageIndex: number,
  scaleX: number,
  scaleY: number,
  columnBoundaries?: number[],
  imgWidth?: number,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const pageBlocks = blocks.filter(b => b.page === pageIndex);

  if (columnBoundaries && columnBoundaries.length > 0 && imgWidth && imgWidth > 0) {
    for (const boundary of columnBoundaries) {
      const bx = boundary * scaleX;
      ctx.save();
      ctx.strokeStyle = "rgba(250, 204, 21, 0.25)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 6]);
      ctx.beginPath();
      ctx.moveTo(bx, 0);
      ctx.lineTo(bx, canvas.height);
      ctx.stroke();
      ctx.restore();
    }
  }

  for (const blk of pageBlocks) {
    if (blk.block_id === activeId) continue;
    const { x, y, w, h } = blk.bounding_box;
    ctx.strokeStyle = (STAGE_COLORS[blk.pipeline_stage] ?? "#4ade80") + "35";
    ctx.lineWidth = 1;
    ctx.strokeRect(x * scaleX, y * scaleY, w * scaleX, h * scaleY);
  }

  if (activeId) {
    const blk = pageBlocks.find(b => b.block_id === activeId);
    if (blk) {
      const { x, y, w, h } = blk.bounding_box;
      const px = x * scaleX, py = y * scaleY, pw = w * scaleX, ph = h * scaleY;
      ctx.fillStyle = "rgba(0,0,0,0.50)";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.clearRect(px - 6, py - 6, pw + 12, ph + 12);
      ctx.fillStyle = "rgba(74,222,128,0.18)";
      ctx.fillRect(px, py, pw, ph);
      ctx.shadowColor = "#4ade80";
      ctx.shadowBlur = 18;
      ctx.strokeStyle = "#4ade80";
      ctx.lineWidth = 2;
      ctx.strokeRect(px, py, pw, ph);
      ctx.shadowBlur = 0;
      const T = 10;
      ctx.strokeStyle = "#86efac";
      ctx.lineWidth = 2.5;
      for (const [cx, cy, dx, dy] of [
        [px, py, 1, 1], [px + pw, py, -1, 1],
        [px, py + ph, 1, -1], [px + pw, py + ph, -1, -1],
      ] as [number, number, number, number][]) {
        ctx.beginPath();
        ctx.moveTo(cx + dx * T, cy);
        ctx.lineTo(cx, cy);
        ctx.lineTo(cx, cy + dy * T);
        ctx.stroke();
      }
      const label = `#${blk.reading_order + 1}  ${(blk.confidence * 100).toFixed(1)}%  C${blk.column_index}`;
      ctx.font = "bold 11px 'JetBrains Mono', monospace";
      const tw = ctx.measureText(label).width;
      const labelY = py > 20 ? py - 20 : py + ph + 4;
      ctx.fillStyle = "#4ade80";
      ctx.fillRect(px, labelY, tw + 12, 17);
      ctx.fillStyle = "#022c22";
      ctx.fillText(label, px + 6, labelY + 12);
    }
  }
}

// ─── PdfViewer component ───────────────────────────────────────────────────

interface PdfViewerProps {
  pdfData: string;
  currentPage: number;
  totalPages: number;
  blocks: TextBlock[];
  activeId: string | null;
  loading: boolean;
  columnBoundaries?: number[];
  imgHeight?:number;
  imgWidth?: number;
  onPageChange: (p: number) => void;
  onNumPages: (n: number) => void;
}

export default function PdfViewer({
  pdfData,
  currentPage,
  totalPages,
  blocks,
  activeId,
  loading,
  columnBoundaries,
  imgWidth,
  imgHeight,
  onPageChange,
  onNumPages,
}: PdfViewerProps) {
  const overlayRef   = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [pageSize, setPageSize] = useState<{ w: number; h: number } | null>(null);

  const handleRenderSuccess = useCallback(() => {
    const container = containerRef.current;
    if (!container) return;
    const pdfCanvas = container.querySelector("canvas");
    if (!pdfCanvas) return;
    setPageSize({ w: pdfCanvas.width, h: pdfCanvas.height });
  }, []);

  // ✅ Fix — scale from PDF point-space to rendered canvas pixels:
useEffect(() => {
  const ovl = overlayRef.current;
  const container = containerRef.current;
  if (!ovl || !container || !pageSize) return;

  const pdfCanvas = container.querySelector("canvas");
  if (!pdfCanvas) return;

  ovl.width  = pdfCanvas.width;
  ovl.height = pdfCanvas.height;
  ovl.style.width  = pdfCanvas.style.width  || `${pdfCanvas.width}px`;
  ovl.style.height = pdfCanvas.style.height || `${pdfCanvas.height}px`;

  // imgWidth/imgHeight are now PDF points (e.g. 612×792 for Letter)
  // pdfCanvas.width/height are the rendered pixel dimensions
  // We need to map PDF-point coords → canvas pixels
  const scaleX = imgWidth && imgWidth > 0
    ? pdfCanvas.width / imgWidth
    : 1;
  const scaleY = imgHeight && imgHeight > 0        // ✅ use actual height, not derived
    ? pdfCanvas.height / imgHeight
    : scaleX;                                       // fallback: assume square pixels

  drawOverlay(
    ovl, blocks, activeId, currentPage - 1,
    scaleX, scaleY,
    columnBoundaries, imgWidth,
  );
}, [activeId, blocks, currentPage, pageSize, columnBoundaries, imgWidth, imgHeight]);

  return (
    <div className="relative w-full rounded-xl overflow-hidden bg-slate-950 ring-1 ring-slate-800 shadow-2xl">
      <div ref={containerRef} className="relative w-full">
        <Document
          file={pdfData}
          onLoadSuccess={({ numPages }) => onNumPages(numPages)}
          loading={
            <div className="flex items-center justify-center h-48 text-slate-600 text-xs tracking-widest">
              Loading PDF…
            </div>
          }
          error={
            <div className="flex items-center justify-center h-48 text-red-400 text-xs tracking-widest">
              Failed to load PDF
            </div>
          }
        >
          <Page
            pageNumber={currentPage}
            width={containerRef.current?.clientWidth ?? 700}
            onRenderSuccess={handleRenderSuccess}
            renderAnnotationLayer={false}
            renderTextLayer={false}
          />
        </Document>
        <canvas
          ref={overlayRef}
          className="absolute inset-0 pointer-events-none"
          style={{ top: 0, left: 0 }}
        />
      </div>

      {loading && (
        <div className="absolute bottom-0 inset-x-0 bg-slate-950/85 backdrop-blur px-4 py-3 flex items-center gap-3 border-t border-slate-800/60">
          <div className="relative w-4 h-4 flex-shrink-0">
            <div className="absolute inset-0 rounded-full border border-emerald-500/30 animate-ping" />
            <div className="absolute inset-0 rounded-full border border-t-emerald-400 animate-spin" />
          </div>
          <p className="text-[10px] text-emerald-400 tracking-[0.2em] uppercase animate-pulse">
            Running Perception Pipeline…
          </p>
        </div>
      )}

      {totalPages > 1 && (
        <div className="absolute bottom-3 left-1/2 -translate-x-1/2 flex items-center gap-0 bg-slate-950/95 backdrop-blur rounded-xl ring-1 ring-slate-700 overflow-hidden shadow-2xl">
          <button
            onClick={() => onPageChange(Math.max(1, currentPage - 1))}
            disabled={currentPage <= 1}
            className="px-3 py-2 text-slate-400 hover:text-white hover:bg-slate-800 disabled:opacity-30 disabled:cursor-not-allowed transition-all"
          >
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M15 19l-7-7 7-7"/>
            </svg>
          </button>
          <span className="text-[11px] font-mono text-slate-200 px-4 py-2 border-x border-slate-800 min-w-[72px] text-center">
            {currentPage} <span className="text-slate-600">/</span> {totalPages}
          </span>
          <button
            onClick={() => onPageChange(Math.min(totalPages, currentPage + 1))}
            disabled={currentPage >= totalPages}
            className="px-3 py-2 text-slate-400 hover:text-white hover:bg-slate-800 disabled:opacity-30 disabled:cursor-not-allowed transition-all"
          >
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M9 5l7 7-7 7"/>
            </svg>
          </button>
        </div>
      )}
    </div>
  );
}