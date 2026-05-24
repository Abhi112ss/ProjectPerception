"use client"
import React, {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import dynamic from "next/dynamic";

// ✅ SSR-safe: only loads in the browser, never on the server
const PdfViewer = dynamic(() => import("../components/pdfViewer"), {
  ssr: false,
  loading: () => (
    <div className="flex items-center justify-center h-48 text-slate-600 text-xs tracking-widest">
      Loading PDF viewer…
    </div>
  ),
});
// ─── Types ────────────────────────────────────────────────────────────────────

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

interface PipelineDiagnostics {
  raw_detections_pass1: number;
  raw_detections_pass2: number;
  after_nms_fusion: number;
  after_confidence_filter: number;
  preprocessing_ms: number;
  ocr_pass1_ms: number;
  ocr_pass2_ms: number;
  fusion_ms: number;
  parser_type: "native_metadata" | "gpu_ocr";
  columns_detected: number;
  column_boundaries?: number[];
}

interface PerceptionPayload {
  trace_id: string;
  model_id: string;
  device: string;
  image_width: number;
  image_height: number;
  processing_time_ms: number;
  data_left_device: boolean;
  total_blocks: number;
  blocks: TextBlock[];
  full_text: string;
  pipeline: PipelineDiagnostics;
  total_pages: number;
}

// ─── Constants ────────────────────────────────────────────────────────────────

const API_BASE =
  (typeof process !== "undefined" && process.env?.NEXT_PUBLIC_EDGE_API_URL) ||
  "http://localhost:8000";

const STAGE_COLORS: Record<string, string> = {
  "pass1":           "#60a5fa",
  "pass2-bonus":     "#f472b6",
  "fused-p1":        "#34d399",
  "fused-p2":        "#a78bfa",
  "native_metadata": "#fb923c",
};

const COL_COLORS = ["#4ade80","#38bdf8","#f9a8d4","#fbbf24","#a78bfa","#f87171"];

// ─── Utilities ────────────────────────────────────────────────────────────────

function confColor(c: number) {
  if (c >= 0.85) return "#4ade80";
  if (c >= 0.65) return "#facc15";
  return "#f87171";
}

function stageLabel(tag: string) {
  return ({
    "pass1":"P1",
    "pass2-bonus":"P2+",
    "fused-p1":"F1",
    "fused-p2":"F2",
    "native_metadata":"PDF"
  } as Record<string, string>)[tag] ?? tag;
}

// ─── Canvas overlay renderer ──────────────────────────────────────────────────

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

  // Draw column guide lines if we have boundaries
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

  // Idle boxes
  for (const blk of pageBlocks) {
    if (blk.block_id === activeId) continue;
    const { x, y, w, h } = blk.bounding_box;
    ctx.strokeStyle = (STAGE_COLORS[blk.pipeline_stage] ?? "#4ade80") + "35";
    ctx.lineWidth = 1;
    ctx.strokeRect(x * scaleX, y * scaleY, w * scaleX, h * scaleY);
  }

  // Active box — full highlight treatment
  if (activeId) {
    const blk = pageBlocks.find(b => b.block_id === activeId);
    if (blk) {
      const { x, y, w, h } = blk.bounding_box;
      const px = x * scaleX, py = y * scaleY, pw = w * scaleX, ph = h * scaleY;

      // Dim vignette over everything else
      ctx.fillStyle = "rgba(0,0,0,0.50)";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.clearRect(px - 6, py - 6, pw + 12, ph + 12);

      // Tint fill
      ctx.fillStyle = "rgba(74,222,128,0.18)";
      ctx.fillRect(px, py, pw, ph);

      // Glow stroke
      ctx.shadowColor = "#4ade80";
      ctx.shadowBlur = 18;
      ctx.strokeStyle = "#4ade80";
      ctx.lineWidth = 2;
      ctx.strokeRect(px, py, pw, ph);
      ctx.shadowBlur = 0;

      // Corner ticks
      const T = 10;
      ctx.strokeStyle = "#86efac";
      ctx.lineWidth = 2.5;
      for (const [cx, cy, dx, dy] of [
        [px, py, 1, 1],
        [px + pw, py, -1, 1],
        [px, py + ph, 1, -1],
        [px + pw, py + ph, -1, -1],
      ] as [number, number, number, number][]) {
        ctx.beginPath();
        ctx.moveTo(cx + dx * T, cy);
        ctx.lineTo(cx, cy);
        ctx.lineTo(cx, cy + dy * T);
        ctx.stroke();
      }

      // Info label above box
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

// ─── Sub-components ───────────────────────────────────────────────────────────

function StatusDot({ ok }: { ok: boolean }) {
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[10px] font-bold tracking-widest uppercase ${ok ? "bg-emerald-950 text-emerald-300 ring-1 ring-emerald-500/40" : "bg-red-950 text-red-300 ring-1 ring-red-500/40"}`}>
      <span className={`h-1.5 w-1.5 rounded-full animate-pulse ${ok ? "bg-emerald-400" : "bg-red-400"}`} />
      {ok ? "On-Device" : "Egressed"}
    </span>
  );
}

function ParserBadge({ type }: { type: string }) {
  const native = type === "native_metadata";
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[10px] font-bold tracking-widest uppercase ${native ? "bg-orange-950 text-orange-300 ring-1 ring-orange-500/40" : "bg-blue-950 text-blue-300 ring-1 ring-blue-500/40"}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${native ? "bg-orange-400" : "bg-blue-400"}`} />
      {native ? "Native PDF" : "GPU OCR"}
    </span>
  );
}

function PipelineBar({ label, value, max, color, ms }: {
  label: string; value: number; max: number; color: string; ms?: number
}) {
  const pct = max > 0 ? Math.round((value / max) * 100) : 0;
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-[10px] font-mono">
        <span className="text-slate-500 tracking-widest uppercase">{label}</span>
        <span className="text-slate-300">{value}{ms !== undefined ? ` · ${ms}ms` : ""}</span>
      </div>
      <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
        <div className="h-full rounded-full transition-all duration-700"
          style={{ width: `${pct}%`, background: color }} />
      </div>
    </div>
  );
}

function ConfidenceHistogram({ blocks }: { blocks: TextBlock[] }) {
  const buckets = [0, 0, 0, 0, 0];
  for (const b of blocks) buckets[Math.min(Math.floor(b.confidence * 5), 4)]++;
  const max = Math.max(...buckets, 1);
  const colors = ["#f87171","#fb923c","#facc15","#a3e635","#4ade80"];
  return (
    <div className="rounded-xl bg-slate-900/60 ring-1 ring-slate-800 px-4 py-3">
      <p className="text-[9px] text-slate-600 tracking-widest uppercase mb-3">Confidence Distribution</p>
      <div className="flex items-end gap-1.5 h-10">
        {buckets.map((count, i) => (
          <div key={i} className="flex-1">
            <div className="w-full rounded-t" style={{
              height: `${(count / max) * 100}%`,
              background: colors[i],
              minHeight: count > 0 ? 4 : 0,
              transition: "height .5s"
            }} />
          </div>
        ))}
      </div>
      <div className="flex gap-1.5 mt-1">
        {["0–20","20–40","40–60","60–80","80–100"].map((l, i) => (
          <div key={i} className="flex-1 text-center text-[8px] text-slate-700">{l}</div>
        ))}
      </div>
    </div>
  );
}

function BlockRow({ block, isActive, onEnter, onLeave, searchTerm }: {
  block: TextBlock;
  isActive: boolean;
  onEnter: () => void;
  onLeave: () => void;
  searchTerm: string;
}) {
  const stageColor = STAGE_COLORS[block.pipeline_stage] ?? "#4ade80";
  const colColor   = COL_COLORS[block.column_index % COL_COLORS.length];
  let content: React.ReactNode = block.text;
  if (searchTerm && block.text.toLowerCase().includes(searchTerm.toLowerCase())) {
    const idx = block.text.toLowerCase().indexOf(searchTerm.toLowerCase());
    content = (
      <>
        {block.text.slice(0, idx)}
        <mark className="bg-yellow-400/30 text-yellow-200 rounded px-0.5">
          {block.text.slice(idx, idx + searchTerm.length)}
        </mark>
        {block.text.slice(idx + searchTerm.length)}
      </>
    );
  }
  return (
    <div
      onMouseEnter={onEnter}
      onMouseLeave={onLeave}
      className={`group relative flex items-start gap-2 px-3 py-2.5 transition-all duration-100 cursor-default select-none
        ${isActive
          ? "bg-emerald-950/60 ring-1 ring-inset ring-emerald-600/40 rounded-lg mx-1 my-0.5"
          : "hover:bg-slate-800/40 rounded-lg mx-1"
        }`}
    >
      {/* Reading order number */}
      <span className="mt-0.5 flex-shrink-0 text-[9px] font-mono text-slate-700 w-5 text-right">
        {block.reading_order + 1}
      </span>
      <span
        className="mt-0.5 flex-shrink-0 rounded px-1.5 py-0.5 text-[9px] font-bold"
        style={{ background: stageColor + "22", color: stageColor, border: `1px solid ${stageColor}44` }}
      >
        {stageLabel(block.pipeline_stage)}
      </span>
      <span
        className="mt-0.5 flex-shrink-0 rounded px-1.5 py-0.5 text-[9px] font-bold"
        style={{ background: colColor + "22", color: colColor, border: `1px solid ${colColor}44` }}
      >
        C{block.column_index}
      </span>
      <div className="flex-1 min-w-0">
        <p className={`text-sm font-medium leading-snug break-words font-sans ${isActive ? "text-emerald-100" : "text-slate-200"}`}>
          {content}
        </p>
        <div className="mt-1 flex flex-wrap items-center gap-2">
          <span className="text-[10px] font-mono text-slate-600">{block.block_id}</span>
          <span className="text-[10px] font-mono" style={{ color: confColor(block.confidence) }}>
            {(block.confidence * 100).toFixed(1)}%
          </span>
          <span className="text-[10px] font-mono text-slate-700">
            [{block.bounding_box.x},{block.bounding_box.y} {block.bounding_box.w}×{block.bounding_box.h}]
          </span>
        </div>
      </div>
      {isActive && (
        <span className="flex-shrink-0 flex items-center gap-1 text-[9px] font-bold text-emerald-400 tracking-widest mt-1">
          <svg className="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
            <circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/>
          </svg>
          Traced
        </span>
      )}
    </div>
  );
}

// ─── Mode Selector ────────────────────────────────────────────────────────────

function ModeSelector({ useAdaptive, onChange }: { useAdaptive: boolean; onChange: (v: boolean) => void }) {
  const opts = [
    {
      val: true,
      label: "Adaptive Cascade",
      desc: "PyMuPDF fast-path for dense PDFs · GPU OCR fallback for images",
      activeClass: "bg-orange-950/70 ring-1 ring-orange-600/50",
      textClass: "text-orange-300", descClass: "text-orange-400/70",
      dotClass: "bg-orange-400",
      icon: (
        <svg className="w-4 h-4 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
          <path fillRule="evenodd" d="M11.3 1.046A1 1 0 0112 2v5h4a1 1 0 01.82 1.573l-7 10A1 1 0 018 18v-5H4a1 1 0 01-.82-1.573l7-10a1 1 0 011.12-.38z" clipRule="evenodd"/>
        </svg>
      ),
    },
    {
      val: false,
      label: "GPU OCR Classic",
      desc: "Full dual-pass PaddleOCR · Best for photos, IDs, scanned images",
      activeClass: "bg-blue-950/70 ring-1 ring-blue-600/50",
      textClass: "text-blue-300", descClass: "text-blue-400/70",
      dotClass: "bg-blue-400",
      icon: (
        <svg className="w-4 h-4 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}>
          <rect x="4" y="4" width="16" height="16" rx="2"/>
          <rect x="9" y="9" width="6" height="6" rx="1"/>
          <path d="M9 2v2M15 2v2M9 20v2M15 20v2M2 9h2M2 15h2M20 9h2M20 15h2"/>
        </svg>
      ),
    },
  ];
  return (
    <div className="rounded-2xl bg-slate-900/80 ring-1 ring-slate-800 p-1 flex gap-1 w-full">
      {opts.map(opt => {
        const sel = useAdaptive === opt.val;
        return (
          <button
            key={String(opt.val)}
            onClick={() => onChange(opt.val)}
            className={`relative flex-1 flex flex-col items-start gap-1 rounded-xl px-4 py-3 text-left transition-all duration-200 ${sel ? opt.activeClass : "hover:bg-slate-800/50"}`}
          >
            {sel && (
              <span className="absolute top-2 right-2 flex h-2 w-2">
                <span className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-75 ${opt.dotClass}`} />
                <span className={`relative inline-flex rounded-full h-2 w-2 ${opt.dotClass}`} />
              </span>
            )}
            <div className="flex items-center gap-2">
              <span className={sel ? opt.textClass : "text-slate-600"}>{opt.icon}</span>
              <span className={`text-[11px] font-bold tracking-widest uppercase ${sel ? opt.textClass : "text-slate-500"}`}>
                {opt.label}
              </span>
            </div>
            <p className={`text-[9px] leading-relaxed tracking-wide ${sel ? opt.descClass : "text-slate-700"}`}>
              {opt.desc}
            </p>
          </button>
        );
      })}
    </div>
  );
}

// ─── PDF Viewer (react-pdf based) ─────────────────────────────────────────────



// ─── Image Viewer ─────────────────────────────────────────────────────────────

function ImageViewer({ src, blocks, activeId, loading, columnBoundaries, imgWidth }: {
  src: string;
  blocks: TextBlock[];
  activeId: string | null;
  loading: boolean;
  columnBoundaries?: number[];
  imgWidth?: number;
}) {
  const imgRef    = useRef<HTMLImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [natW, setNatW] = useState(0);
  const [natH, setNatH] = useState(0);
  const scanRef = useRef<number>(0);
  const scanY   = useRef(0);

  const sync = useCallback(() => {
    const c = canvasRef.current, img = imgRef.current;
    if (!c || !img) return;
    c.width  = img.clientWidth;
    c.height = img.clientHeight;
    drawOverlay(
      c, blocks, activeId, 0,
      img.clientWidth  / (natW || img.clientWidth),
      img.clientHeight / (natH || img.clientHeight),
      columnBoundaries, imgWidth,
    );
  }, [blocks, activeId, natW, natH, columnBoundaries, imgWidth]);

  useEffect(() => { sync(); }, [sync]);
  useEffect(() => {
    window.addEventListener("resize", sync);
    return () => window.removeEventListener("resize", sync);
  }, [sync]);

  useEffect(() => {
    if (!loading) { cancelAnimationFrame(scanRef.current); return; }
    const c = canvasRef.current, img = imgRef.current;
    if (!c || !img) return;
    c.width = img.clientWidth; c.height = img.clientHeight;
    const go = () => {
      const ctx = c.getContext("2d"); if (!ctx) return;
      ctx.clearRect(0, 0, c.width, c.height);
      scanY.current = (scanY.current + 2) % c.height;
      const g = ctx.createLinearGradient(0, scanY.current - 40, 0, scanY.current + 40);
      g.addColorStop(0, "rgba(74,222,128,0)");
      g.addColorStop(.5, "rgba(74,222,128,0.5)");
      g.addColorStop(1, "rgba(74,222,128,0)");
      ctx.fillStyle = g;
      ctx.fillRect(0, scanY.current - 40, c.width, 80);
      ctx.strokeStyle = "rgba(74,222,128,0.04)";
      ctx.lineWidth = 1;
      for (let x = 0; x < c.width; x += 24) {
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, c.height); ctx.stroke();
      }
      scanRef.current = requestAnimationFrame(go);
    };
    scanRef.current = requestAnimationFrame(go);
    return () => cancelAnimationFrame(scanRef.current);
  }, [loading]);

  return (
    <div className="relative rounded-xl overflow-hidden bg-slate-900/80 ring-1 ring-slate-800 shadow-2xl">
      <img
        ref={imgRef}
        src={src}
        alt="Uploaded document"
        className="w-full h-auto block"
        draggable={false}
        onLoad={() => {
          const img = imgRef.current!;
          setNatW(img.naturalWidth);
          setNatH(img.naturalHeight);
        }}
      />
      <canvas ref={canvasRef} className="absolute inset-0 w-full h-full pointer-events-none" />
    </div>
  );
}

// ─── Main Page ────────────────────────────────────────────────────────────────

export default function TraceabilityPage() {
  const [file,          setFile]          = useState<File | null>(null);
  const [imageUrl,      setImageUrl]      = useState<string | null>(null);
  const [pdfDataUrl,    setPdfDataUrl]    = useState<string | null>(null);
  const [isPdf,         setIsPdf]         = useState(false);
  const [pdfTotalPages, setPdfTotalPages] = useState(1);
  const [currentPage,   setCurrentPage]   = useState(1);
  const [payload,       setPayload]       = useState<PerceptionPayload | null>(null);
  const [loading,       setLoading]       = useState(false);
  const [error,         setError]         = useState<string | null>(null);
  const [activeId,      setActiveId]      = useState<string | null>(null);
  const [isDragging,    setIsDragging]    = useState(false);
  const [viewMode,      setViewMode]      = useState<"blocks" | "pipeline" | "json">("blocks");
  const [search,        setSearch]        = useState("");
  const [copied,        setCopied]        = useState(false);
  const [useAdaptive,   setUseAdaptive]   = useState(true);

  const processFile = useCallback((f: File) => {
    const isImg = f.type.startsWith("image/");
    const isPdfFile = f.type === "application/pdf";
    if (!isImg && !isPdfFile) {
      setError("Upload an image (JPEG/PNG/WebP) or a PDF.");
      return;
    }
    setFile(f);
    setIsPdf(isPdfFile);
    setPayload(null);
    setError(null);
    setActiveId(null);
    setSearch("");
    setViewMode("blocks");
    setCurrentPage(1);
    setPdfTotalPages(1);

    const reader = new FileReader();
    if (isImg) {
      reader.onload = e => setImageUrl(e.target?.result as string ?? null);
      reader.readAsDataURL(f);
      setPdfDataUrl(null);
    } else {
      reader.onload = e => setPdfDataUrl(e.target?.result as string ?? null);
      reader.readAsDataURL(f);
      setImageUrl(null);
    }
  }, []);

  const onFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files?.[0]) processFile(e.target.files[0]);
  };
  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files?.[0]) processFile(e.dataTransfer.files[0]);
  };

  const runPerception = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setPayload(null);
    setActiveId(null);
    const form = new FormData();
    form.append("file", file);
    form.append("use_adaptive_parser", useAdaptive ? "true" : "false");
    try {
      const res = await fetch(`${API_BASE}/perceive`, { method: "POST", body: form });
      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        throw new Error(d?.detail ?? `HTTP ${res.status}`);
      }
      const data: PerceptionPayload = await res.json();
      setPayload(data);
      setPdfTotalPages(data.total_pages ?? 1);
      setViewMode("blocks");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      setLoading(false);
    }
  };

  const copyJson = async () => {
    if (!payload) return;
    await navigator.clipboard.writeText(JSON.stringify(payload, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  // Blocks scoped to current viewer page
  const blocksForPage = payload
    ? payload.blocks.filter(b => b.page === currentPage - 1)
    : [];
  const filteredBlocks = search
    ? blocksForPage.filter(b => b.text.toLowerCase().includes(search.toLowerCase()))
    : blocksForPage;

  const totalColumns = payload?.pipeline.columns_detected ?? 0;
  const colBoundaries = payload?.pipeline.column_boundaries;
  const hasFile = !!imageUrl || !!pdfDataUrl;

  const handleBlockEnter = (blk: TextBlock) => {
    setActiveId(blk.block_id);
    if (isPdf && blk.page !== currentPage - 1) {
      setCurrentPage(blk.page + 1);
    }
  };

  // ─── render ──────────────────────────────────────────────────────────────────
  return (
    <div
      className="min-h-screen bg-[#070b12] text-slate-100"
      style={{ fontFamily: "'JetBrains Mono','Fira Code',monospace" }}
    >
      {/* ── Header ─────────────────────────────────────────────────────────── */}
      <header className="sticky top-0 z-40 border-b border-slate-800/60 bg-[#070b12]/95 backdrop-blur-md">
        <div className="max-w-[1700px] mx-auto px-6 h-14 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <svg width="28" height="28" viewBox="0 0 28 28" fill="none">
              <rect x="0" y="0" width="12" height="12" rx="2" fill="#4ade80"/>
              <rect x="14" y="0" width="12" height="12" rx="2" fill="#4ade80" opacity="0.5"/>
              <rect x="0" y="14" width="12" height="12" rx="2" fill="#4ade80" opacity="0.35"/>
              <rect x="14" y="14" width="12" height="12" rx="2" fill="#4ade80" opacity="0.15"/>
            </svg>
            <div>
              <p className="text-sm font-bold tracking-[0.12em] text-white leading-none">
                INTERFAZE<span className="text-emerald-400">·</span>EDGE
              </p>
              <p className="text-[9px] text-slate-600 tracking-widest leading-none mt-0.5">
                PERCEPTION NODE v0.5 · REACT-PDF · ROBUST COLUMN SORT
              </p>
            </div>
          </div>
          <div className="hidden lg:flex items-center gap-5 text-[9px] text-slate-600 tracking-widest uppercase">
            {[["S0","Preprocess"],["S1","Dual OCR"],["S2","NMS"],["S3","Col-Sort v0.5"],["⚡","Cascade"]].map(([s, l]) => (
              <div key={s} className="flex items-center gap-1">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-500/50"/>
                <span className="text-slate-600">{s}</span>
                <span className="text-slate-800">·</span>
                <span>{l}</span>
              </div>
            ))}
          </div>
          <div className="flex items-center gap-3">
            <a
              href={`${API_BASE}/docs`}
              target="_blank"
              rel="noreferrer"
              className="text-[11px] text-slate-600 hover:text-emerald-400 transition-colors tracking-widest"
            >
              API ↗
            </a>
            <span className="text-[10px] text-slate-700 tracking-widest hidden md:block">ZERO EGRESS</span>
          </div>
        </div>
      </header>

      <main className="max-w-[1700px] mx-auto px-4 sm:px-6 py-8">

        {/* ── Upload screen ───────────────────────────────────────────────── */}
        {!hasFile && (
          <div className="flex flex-col items-center justify-center min-h-[60vh] gap-8">
            <div className="text-center space-y-2">
              <h1 className="text-2xl font-bold tracking-wide text-white">
                Edge Perception Pipeline
              </h1>
              <p className="text-slate-500 text-sm max-w-md leading-relaxed">
                On-premise OCR with pixel-accurate traceability. Robust column-aware
                reading order for magazines, newspapers &amp; multi-column PDFs.
              </p>
            </div>
            <div className="w-full max-w-lg space-y-2">
              <p className="text-[9px] text-slate-600 tracking-widest uppercase text-center">Parsing mode</p>
              <ModeSelector useAdaptive={useAdaptive} onChange={setUseAdaptive} />
            </div>
            <div
              onDragOver={e => { e.preventDefault(); setIsDragging(true); }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={onDrop}
              className={`relative w-full max-w-lg rounded-2xl border-2 border-dashed p-14 text-center transition-all duration-200
                ${isDragging
                  ? "border-emerald-500 bg-emerald-950/30 scale-[1.01]"
                  : "border-slate-700 hover:border-slate-600 bg-slate-900/20"
                }`}
            >
              <div className="flex flex-col items-center gap-5">
                <div className="w-16 h-16 rounded-2xl bg-slate-800/80 ring-1 ring-slate-700 flex items-center justify-center">
                  <svg className="w-7 h-7 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 0 0-3.375-3.375h-1.5A1.125 1.125 0 0 1 13.5 7.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H8.25m6.75 12-3-3m0 0-3 3m3-3v6m-1.5-15H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 0 0-9-9Z"/>
                  </svg>
                </div>
                <div>
                  <p className="text-slate-300 text-sm font-semibold">Drop document or PDF here</p>
                  <p className="text-slate-600 text-xs mt-1">Invoice · Medical record · Magazine · Multi-page PDF</p>
                  <p className="text-slate-700 text-[10px] mt-0.5">JPEG · PNG · WebP · BMP · TIFF · PDF · max 50 MB</p>
                </div>
                <label className="cursor-pointer rounded-lg bg-emerald-700 hover:bg-emerald-600 active:scale-95 transition-all px-7 py-2.5 text-xs font-bold tracking-widest text-white uppercase">
                  Choose File
                  <input type="file" accept="image/*,application/pdf" onChange={onFileInput} className="sr-only" />
                </label>
              </div>
            </div>
          </div>
        )}

        {/* ── Workspace ────────────────────────────────────────────────────── */}
        {hasFile && (
          <div className="grid grid-cols-1 xl:grid-cols-[1fr_460px] gap-6">

            {/* LEFT: Document viewer */}
            <div className="flex flex-col gap-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-3">
                  <h2 className="text-[10px] font-bold tracking-[0.2em] text-slate-500 uppercase">
                    Source {isPdf ? "PDF" : "Image"}
                  </h2>
                  {isPdf && pdfTotalPages > 1 && (
                    <span className="text-[9px] px-2 py-0.5 rounded bg-orange-950/60 text-orange-400 ring-1 ring-orange-800/40 tracking-widest uppercase">
                      {pdfTotalPages} pages
                    </span>
                  )}
                  {payload && payload.image_width > 0 && (
                    <span className="text-[10px] font-mono text-slate-700">
                      {payload.image_width}×{payload.image_height}
                    </span>
                  )}
                  {payload && totalColumns > 1 && (
                    <span className="text-[9px] px-2 py-0.5 rounded bg-emerald-950/60 text-emerald-400 ring-1 ring-emerald-800/40 tracking-widest uppercase">
                      {totalColumns} cols
                    </span>
                  )}
                </div>
                <label className="cursor-pointer text-[10px] text-slate-600 hover:text-emerald-400 transition-colors tracking-widest">
                  ↑ CHANGE
                  <input type="file" accept="image/*,application/pdf" onChange={onFileInput} className="sr-only" />
                </label>
              </div>

              <ModeSelector useAdaptive={useAdaptive} onChange={setUseAdaptive} />

              {isPdf && pdfDataUrl ? (
                <PdfViewer
                  pdfData={pdfDataUrl}
                  currentPage={currentPage}
                  totalPages={pdfTotalPages}
                  blocks={payload?.blocks ?? []}
                  activeId={activeId}
                  loading={loading}
                  columnBoundaries={colBoundaries}
                  imgWidth={payload?.image_width || undefined}
                  imgHeight={payload?.image_height || undefined}
                  onPageChange={setCurrentPage}
                  onNumPages={n => setPdfTotalPages(n)}
                />
              ) : imageUrl ? (
                <ImageViewer
                  src={imageUrl}
                  blocks={payload?.blocks ?? []}
                  activeId={activeId}
                  loading={loading}
                  columnBoundaries={colBoundaries}
                  imgWidth={payload?.image_width || undefined}
                />
              ) : null}

              {/* Stage legend */}
              {payload && (
                <div className="flex flex-wrap items-center gap-3 px-1">
                  <span className="text-[9px] text-slate-700 tracking-widest uppercase">Stage</span>
                  {Object.entries(STAGE_COLORS).map(([tag, color]) => (
                    <span key={tag} className="flex items-center gap-1 text-[9px] text-slate-600">
                      <span className="w-2 h-2 rounded-sm" style={{ background: color }} />
                      {tag}
                    </span>
                  ))}
                  {totalColumns > 1 && (
                    <>
                      <span className="text-[9px] text-slate-700 tracking-widest uppercase ml-2">Col</span>
                      {Array.from({ length: Math.min(totalColumns, 6) }, (_, i) => (
                        <span key={i} className="flex items-center gap-1 text-[9px] text-slate-600">
                          <span className="w-2 h-2 rounded-full" style={{ background: COL_COLORS[i] }} />
                          {i}
                        </span>
                      ))}
                    </>
                  )}
                </div>
              )}

              <button
                onClick={runPerception}
                disabled={loading}
                className={`w-full rounded-xl py-3.5 text-xs font-bold tracking-[0.2em] uppercase transition-all duration-200 disabled:opacity-40 disabled:cursor-not-allowed active:scale-[0.99] text-white shadow-lg
                  ${useAdaptive
                    ? "bg-orange-700 hover:bg-orange-600 shadow-orange-900/30"
                    : "bg-emerald-700 hover:bg-emerald-600 shadow-emerald-900/30"
                  }`}
              >
                {loading
                  ? "Processing…"
                  : useAdaptive
                    ? "⚡  Run Adaptive Cascade"
                    : "▶  Run Edge Perception"
                }
              </button>

              {error && (
                <div className="rounded-lg bg-red-950/50 ring-1 ring-red-800/50 px-4 py-3 text-xs text-red-300">
                  <span className="font-bold">Error: </span>{error}
                </div>
              )}
            </div>

            {/* RIGHT: Results panel */}
            <div className="flex flex-col gap-4">
              <div className="flex items-center justify-between">
                <h2 className="text-[10px] font-bold tracking-[0.2em] text-slate-500 uppercase">Distilled State</h2>
                <div className="flex items-center gap-2">
                  {payload && <ParserBadge type={payload.pipeline.parser_type} />}
                  {payload && <StatusDot ok={!payload.data_left_device} />}
                </div>
              </div>

              {!payload && !loading && (
                <div className="flex-1 min-h-[400px] rounded-xl bg-slate-900/30 ring-1 ring-slate-800 flex flex-col items-center justify-center gap-3">
                  <div className="w-12 h-12 rounded-xl bg-slate-800/50 ring-1 ring-slate-700 flex items-center justify-center">
                    <svg className="w-6 h-6 text-slate-700" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M9 12h3.75M9 15h3.75M9 18h3.75m3 .75H18a2.25 2.25 0 0 0 2.25-2.25V6.108c0-1.135-.845-2.098-1.976-2.192a48.424 48.424 0 0 0-1.123-.08m-5.801 0c-.065.21-.1.433-.1.664 0 .414.336.75.75.75h4.5a.75.75 0 0 0 .75-.75 2.25 2.25 0 0 0-.1-.664m-5.8 0A2.251 2.251 0 0 1 13.5 2.25H15c1.012 0 1.867.668 2.15 1.586m-5.8 0c-.376.023-.75.05-1.124.08C9.095 4.01 8.25 4.973 8.25 6.108V8.25m0 0H4.875c-.621 0-1.125.504-1.125 1.125v11.25c0 .621.504 1.125 1.125 1.125h9.75c.621 0 1.125-.504 1.125-1.125V9.375c0-.621-.504-1.125-1.125-1.125H8.25Z"/>
                    </svg>
                  </div>
                  <p className="text-[10px] text-slate-700 tracking-widest uppercase">Awaiting pipeline run</p>
                </div>
              )}

              {payload && (
                <div className="flex flex-col gap-3">

                  {/* Metadata grid */}
                  <div className="rounded-xl bg-slate-900/60 ring-1 ring-slate-800 px-4 py-3 grid grid-cols-2 gap-x-4 gap-y-2">
                    {([
                      ["Trace ID", payload.trace_id.slice(0, 8) + "…"],
                      ["Model",    payload.model_id],
                      ["Device",   payload.device],
                      ["Time",     `${payload.processing_time_ms} ms`],
                      ["Blocks",   `${payload.total_blocks} regions`],
                      ["Columns",  `${payload.pipeline.columns_detected ?? 1} detected`],
                      ["Pages",    `${payload.total_pages}`],
                      ["Parser",   payload.pipeline.parser_type === "native_metadata" ? "Native PDF" : "GPU OCR"],
                    ] as [string, string][]).map(([label, val]) => (
                      <div key={label}>
                        <p className="text-[9px] text-slate-600 tracking-widest uppercase">{label}</p>
                        <p className={`text-[11px] font-mono truncate ${
                          label === "Parser" && payload.pipeline.parser_type === "native_metadata" ? "text-orange-400"
                          : label === "Parser" ? "text-blue-400"
                          : label === "Columns" && (payload.pipeline.columns_detected ?? 1) > 1 ? "text-emerald-400"
                          : "text-slate-300"
                        }`}>
                          {val}
                        </p>
                      </div>
                    ))}
                  </div>

                  {/* Page navigation in sidebar */}
                  {isPdf && pdfTotalPages > 1 && (
                    <div className="flex items-center gap-2 rounded-lg bg-slate-900 ring-1 ring-slate-800 px-3 py-2">
                      <span className="text-[9px] text-slate-600 tracking-widest uppercase flex-1">Page</span>
                      <button
                        onClick={() => setCurrentPage(p => Math.max(1, p - 1))}
                        disabled={currentPage <= 1}
                        className="text-slate-500 hover:text-white disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
                      >
                        <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                          <path strokeLinecap="round" strokeLinejoin="round" d="M15 19l-7-7 7-7"/>
                        </svg>
                      </button>
                      <span className="text-[11px] font-mono text-slate-300 min-w-[52px] text-center">
                        {currentPage} / {pdfTotalPages}
                      </span>
                      <button
                        onClick={() => setCurrentPage(p => Math.min(pdfTotalPages, p + 1))}
                        disabled={currentPage >= pdfTotalPages}
                        className="text-slate-500 hover:text-white disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
                      >
                        <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                          <path strokeLinecap="round" strokeLinejoin="round" d="M9 5l7 7-7 7"/>
                        </svg>
                      </button>
                      <span className="text-[9px] text-slate-700 font-mono ml-1">{blocksForPage.length} blks</span>
                    </div>
                  )}

                  {/* Tabs */}
                  <div className="flex rounded-lg bg-slate-900 ring-1 ring-slate-800 p-1 gap-1">
                    {(["blocks","pipeline","json"] as const).map(v => (
                      <button
                        key={v}
                        onClick={() => setViewMode(v)}
                        className={`flex-1 rounded-md py-1.5 text-[10px] font-bold tracking-widest uppercase transition-all
                          ${viewMode === v
                            ? "bg-emerald-800/60 text-emerald-300 ring-1 ring-emerald-700/40"
                            : "text-slate-600 hover:text-slate-400"
                          }`}
                      >
                        {v === "blocks"
                          ? `Blocks${isPdf && pdfTotalPages > 1 ? ` (p${currentPage})` : ""}`
                          : v === "pipeline" ? "Pipeline" : "JSON"
                        }
                      </button>
                    ))}
                  </div>

                  {/* ── Blocks view ──────────────────────────────────────── */}
                  {viewMode === "blocks" && (
                    <>
                      <div className="relative">
                        <svg className="absolute left-3 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-slate-600"
                          fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                          <path strokeLinecap="round" strokeLinejoin="round" d="m21 21-5.197-5.197m0 0A7.5 7.5 0 1 0 5.196 5.196a7.5 7.5 0 0 0 10.607 10.607Z"/>
                        </svg>
                        <input
                          type="text"
                          value={search}
                          onChange={e => setSearch(e.target.value)}
                          placeholder="Search extracted text…"
                          className="w-full pl-8 pr-4 py-2 rounded-lg bg-slate-900 ring-1 ring-slate-800 focus:ring-emerald-700/60 focus:outline-none text-xs text-slate-300 placeholder-slate-700 transition-all"
                        />
                        {search && (
                          <span className="absolute right-3 top-1/2 -translate-y-1/2 text-[10px] text-slate-600">
                            {filteredBlocks.length} match{filteredBlocks.length !== 1 ? "es" : ""}
                          </span>
                        )}
                      </div>
                      <ConfidenceHistogram blocks={blocksForPage} />
                      <div className="rounded-xl bg-slate-900/50 ring-1 ring-slate-800 overflow-y-auto max-h-[440px] divide-y divide-slate-800/30 py-1">
                        {filteredBlocks.length === 0 && search && (
                          <p className="text-center text-[11px] text-slate-700 py-8">
                            No matches for "{search}"
                          </p>
                        )}
                        {filteredBlocks.length === 0 && !search && (
                          <p className="text-center text-[11px] text-slate-700 py-8">
                            No blocks on page {currentPage}
                          </p>
                        )}
                        {filteredBlocks.map(blk => (
                          <BlockRow
                            key={blk.block_id}
                            block={blk}
                            isActive={activeId === blk.block_id}
                            onEnter={() => handleBlockEnter(blk)}
                            onLeave={() => setActiveId(null)}
                            searchTerm={search}
                          />
                        ))}
                      </div>
                      <p className="text-center text-[9px] text-slate-800 tracking-widest uppercase">
                        Hover a block → trace its pixel origin on the document
                      </p>
                    </>
                  )}

                  {/* ── Pipeline view ─────────────────────────────────────── */}
                  {viewMode === "pipeline" && (
                    <div className="rounded-xl bg-slate-900/60 ring-1 ring-slate-800 px-4 py-4 space-y-4 overflow-y-auto max-h-[520px]">
                      <div className={`rounded-lg px-3 py-2.5 ring-1 flex items-center gap-3
                        ${payload.pipeline.parser_type === "native_metadata"
                          ? "bg-orange-950/40 ring-orange-800/40"
                          : "bg-blue-950/30 ring-blue-900/30"
                        }`}>
                        <div>
                          <p className={`text-[10px] font-bold tracking-widest
                            ${payload.pipeline.parser_type === "native_metadata" ? "text-orange-300" : "text-blue-300"}`}>
                            {payload.pipeline.parser_type === "native_metadata"
                              ? "Native Metadata Fast-Path"
                              : "GPU OCR Pipeline"
                            }
                          </p>
                          <p className={`text-[9px]
                            ${payload.pipeline.parser_type === "native_metadata" ? "text-orange-600/70" : "text-blue-600/70"}`}>
                            {payload.pipeline.parser_type === "native_metadata"
                              ? `High text density — GPU skipped · ${payload.pipeline.columns_detected ?? 1} col(s) · Scipy valley detection`
                              : `Full OCR executed · ${payload.pipeline.columns_detected ?? 1} col(s) · Robust histogram split`
                            }
                          </p>
                        </div>
                      </div>

                      {/* Column layout visualization */}
                      <div className="rounded-lg bg-slate-900 ring-1 ring-slate-800 px-3 py-2.5">
                        <p className="text-[9px] text-slate-600 tracking-widest uppercase mb-2">
                          Column Layout (auto-detected)
                        </p>
                        <div className="flex items-center gap-2">
                          {Array.from({ length: Math.min(payload.pipeline.columns_detected ?? 1, 6) }, (_, i) => (
                            <div
                              key={i}
                              className="flex-1 rounded py-2 text-center text-[9px] font-bold tracking-widest"
                              style={{
                                background: COL_COLORS[i] + "22",
                                color: COL_COLORS[i],
                                border: `1px solid ${COL_COLORS[i]}44`,
                              }}
                            >
                              Col {i}
                            </div>
                          ))}
                        </div>
                        {colBoundaries && colBoundaries.length > 0 && (
                          <p className="text-[8px] text-slate-700 mt-2 tracking-widest">
                            Boundaries at x = {colBoundaries.join(", ")} px
                          </p>
                        )}
                        <p className="text-[8px] text-slate-700 mt-1 tracking-widest">
                          Sort: column-index ASC → y-top ASC → x-centroid ASC
                        </p>
                      </div>

                      <p className="text-[9px] text-slate-600 tracking-widest uppercase">Detection Funnel</p>
                      <PipelineBar label="Pass 1" value={payload.pipeline.raw_detections_pass1} max={Math.max(payload.pipeline.raw_detections_pass1, 1)} color="#60a5fa" ms={payload.pipeline.ocr_pass1_ms} />
                      <PipelineBar label="Pass 2" value={payload.pipeline.raw_detections_pass2} max={Math.max(payload.pipeline.raw_detections_pass1, 1)} color="#f472b6" ms={payload.pipeline.ocr_pass2_ms} />
                      <PipelineBar label="After NMS" value={payload.pipeline.after_nms_fusion} max={Math.max(payload.pipeline.raw_detections_pass1, 1)} color="#a78bfa" />
                      <PipelineBar label="Final (≥0.50)" value={payload.pipeline.after_confidence_filter} max={Math.max(payload.pipeline.raw_detections_pass1, 1)} color="#4ade80" />

                      <div className="border-t border-slate-800 pt-4 space-y-2">
                        <p className="text-[9px] text-slate-600 tracking-widest uppercase">Timing</p>
                        {payload.pipeline.parser_type === "native_metadata" ? (
                          <div className="flex justify-between text-[10px] font-mono">
                            <span className="text-orange-500/70">PyMuPDF native extraction</span>
                            <span className="text-orange-300">{payload.processing_time_ms} ms total</span>
                          </div>
                        ) : (
                          [
                            ["Preprocess (CLAHE+deskew)", payload.pipeline.preprocessing_ms],
                            ["OCR Pass 1 (1×)", payload.pipeline.ocr_pass1_ms],
                            ["OCR Pass 2 (1.5×)", payload.pipeline.ocr_pass2_ms],
                            ["NMS Fusion + robust col-sort", payload.pipeline.fusion_ms],
                          ].map(([l, v]) => (
                            <div key={l as string} className="flex justify-between text-[10px] font-mono">
                              <span className="text-slate-500">{l}</span>
                              <span className="text-slate-300">{v as number} ms</span>
                            </div>
                          ))
                        )}
                        <div className="flex justify-between text-[10px] font-mono font-bold border-t border-slate-800/60 pt-1">
                          <span className="text-slate-400">Total</span>
                          <span className="text-emerald-400">{payload.processing_time_ms} ms</span>
                        </div>
                      </div>
                    </div>
                  )}

                  {/* ── JSON view ─────────────────────────────────────────── */}
                  {viewMode === "json" && (
                    <div className="rounded-xl bg-slate-950 ring-1 ring-slate-800 overflow-auto max-h-[520px]">
                      <pre className="p-4 text-[10px] leading-relaxed text-slate-400 whitespace-pre-wrap break-all">
                        {JSON.stringify(payload, null, 2)}
                      </pre>
                    </div>
                  )}

                  <button
                    onClick={copyJson}
                    className={`w-full rounded-lg border py-2 text-[10px] font-bold tracking-widest uppercase transition-all
                      ${copied
                        ? "border-emerald-700 text-emerald-400 bg-emerald-950/30"
                        : "border-slate-800 text-slate-600 hover:border-slate-600 hover:text-slate-300"
                      }`}
                  >
                    {copied ? "✓ Copied!" : "Copy Full JSON Payload"}
                  </button>
                </div>
              )}
            </div>
          </div>
        )}
      </main>

      <footer className="mt-16 border-t border-slate-800/30 py-5">
        <div className="max-w-[1700px] mx-auto px-6 flex flex-wrap items-center justify-between gap-3 text-[9px] text-slate-800 tracking-widest uppercase">
          <span>Interfaze-Edge SDK · v0.5 · PaddleOCR + PyMuPDF + react-pdf · Robust Column-Aware Reading Order</span>
          <span>All inference runs locally · Zero raw data egress</span>
        </div>
      </footer>
    </div>
  );
}