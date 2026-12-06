"""Cross-platform OCR with structured line/word boxes.

Engine order:
  1. Windows.Media.Ocr  — native on Windows, zero install (see ``_win_ocr.ps1``)
  2. RapidOCR (ONNX)    — pip-only fallback used on macOS/Linux and when 1 is unavailable
Both return the same :class:`OcrResult`, so the verifier is engine-agnostic.
"""

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

_PS_SCRIPT = Path(__file__).with_name("_win_ocr.ps1")
_RAPID_ENGINE: Any = None
_RAPID_IMPORT_FAILED = False


@dataclass
class OcrLine:
    text: str
    x: float
    y: float
    w: float
    h: float


@dataclass
class OcrResult:
    full_text: str = ""
    lines: List[OcrLine] = field(default_factory=list)
    engine: str = "unknown"
    error: Optional[str] = None


def _prepare(image_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
    """Upscale small cards so fine print is crisp for the recogniser."""
    h, w = image_bgr.shape[:2]
    if w < 1200:
        return cv2.resize(image_bgr, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC), 1.5
    return image_bgr, 1.0


def _run_windows_ocr(proc_img: np.ndarray, scale: float) -> OcrResult:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = tf.name
        cv2.imwrite(tmp_path, proc_img)

        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(_PS_SCRIPT),
                "-ImagePath",
                tmp_path,
            ],
            capture_output=True,
            text=True,
            timeout=20,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            return OcrResult(engine="windows_ocr", error=proc.stderr.strip() or f"OCR exit {proc.returncode}")

        raw = proc.stdout.strip()
        if not raw:
            return OcrResult(engine="windows_ocr")

        data = json.loads(raw)
        raw_lines = data.get("lines") or []
        # PowerShell ConvertTo-Json turns 1-element arrays into a single dict unless wrapped
        if isinstance(raw_lines, dict):
            raw_lines = [raw_lines]

        lines = [
            OcrLine(
                text=str(item.get("text", "")),
                x=float(item.get("x", 0.0)) / scale,
                y=float(item.get("y", 0.0)) / scale,
                w=float(item.get("w", 0.0)) / scale,
                h=float(item.get("h", 0.0)) / scale,
            )
            for item in raw_lines
            if item.get("text")
        ]
        full_text = data.get("text") or "\n".join(ln.text for ln in lines)
        return OcrResult(full_text=full_text, lines=lines, engine="windows_ocr")
    except Exception as exc:
        return OcrResult(engine="windows_ocr", error=str(exc))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _get_rapid_engine() -> Any:
    global _RAPID_ENGINE, _RAPID_IMPORT_FAILED
    if _RAPID_ENGINE is None and not _RAPID_IMPORT_FAILED:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _RAPID_ENGINE = RapidOCR()
        except Exception:
            _RAPID_IMPORT_FAILED = True
            return None
    return _RAPID_ENGINE


def _run_rapid_ocr(proc_img: np.ndarray, scale: float) -> OcrResult:
    engine = _get_rapid_engine()
    if engine is None:
        return OcrResult(
            engine="rapidocr",
            error="RapidOCR not installed (pip install rapidocr-onnxruntime)",
        )
    try:
        raw_result, _elapsed = engine(proc_img)
    except Exception as exc:
        return OcrResult(engine="rapidocr", error=str(exc))

    lines: List[OcrLine] = []
    for item in raw_result or []:
        # RapidOCR yields [4-point box, text, confidence]
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        box, text = item[0], str(item[1])
        score = float(item[2]) if len(item) > 2 else 1.0
        if not text.strip() or score < 0.40:
            continue
        pts = np.array(box, dtype=float).reshape(-1, 2)
        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        lines.append(
            OcrLine(text=text, x=x1 / scale, y=y1 / scale, w=(x2 - x1) / scale, h=(y2 - y1) / scale)
        )

    full_text = "\n".join(ln.text for ln in lines)
    return OcrResult(full_text=full_text, lines=lines, engine="rapidocr")


def run_ocr(image_bgr: np.ndarray) -> OcrResult:
    """Run OCR on a BGR numpy image, falling back across engines as needed."""
    if image_bgr is None or image_bgr.size == 0:
        return OcrResult(engine="none", error="Empty image passed to OCR")

    proc_img, scale = _prepare(image_bgr)
    attempts: List[OcrResult] = []

    if os.name == "nt" and _PS_SCRIPT.exists():
        attempts.append(_run_windows_ocr(proc_img, scale))
        if attempts[-1].full_text.strip():
            return attempts[-1]

    attempts.append(_run_rapid_ocr(proc_img, scale))
    if attempts[-1].full_text.strip():
        return attempts[-1]

    # Everything came back empty: surface the most useful diagnostic.
    best = attempts[-1]
    errors = [a.error for a in attempts if a.error]
    if not best.full_text and errors:
        best = OcrResult(engine=best.engine, error="; ".join(errors))
    return best
