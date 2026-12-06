"""Multi-layer ID card verification engine combining forensics, OCR, QR cryptography, and template checks."""

import hashlib
import hmac
import json
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import (
    CANONICAL_HEIGHT,
    CANONICAL_WIDTH,
    GENUINE_MAX_RISK,
    QR_HMAC_SECRET,
    SUSPICIOUS_MAX_RISK,
    TEMPLATES,
    CardTemplate,
)
from .forensics import ForensicResult, encode_bgr_to_data_url, run_forensics
from .ocr_engine import OcrResult, run_ocr

# OpenCV ships the Haar cascade with every wheel, so portrait checks need no extra model download.
_FACE_CASCADE: Optional[cv2.CascadeClassifier] = None


def _get_face_cascade() -> Optional[cv2.CascadeClassifier]:
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(str(cascade_path))
        _FACE_CASCADE = None if cascade.empty() else cascade
    return _FACE_CASCADE


@dataclass
class CheckReason:
    severity: str  # "critical" | "warning" | "pass" | "info"
    category: str
    title: str
    detail: str


@dataclass
class VerificationReport:
    verdict: str  # "GENUINE" | "SUSPICIOUS" | "FAKE"
    risk_score: int  # 0..100
    confidence: int  # 0..100
    processing_ms: int
    template_used: str
    template_name: str
    reasons: List[CheckReason] = field(default_factory=list)
    extracted_data: Dict[str, Any] = field(default_factory=dict)
    visual_evidence: Dict[str, str] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "risk_score": self.risk_score,
            "confidence": self.confidence,
            "processing_ms": self.processing_ms,
            "template_used": self.template_used,
            "template_name": self.template_name,
            "reasons": [
                {
                    "severity": r.severity,
                    "category": r.category,
                    "title": r.title,
                    "detail": r.detail,
                }
                for r in self.reasons
            ],
            "extracted_data": self.extracted_data,
            "visual_evidence": self.visual_evidence,
            "metrics": self.metrics,
        }


def compute_qr_signature(payload: Dict[str, Any]) -> str:
    """Compute truncated HMAC-SHA256 signature for institutional QR payload."""
    msg = "|".join(
        [
            str(payload.get("id", "")).strip(),
            str(payload.get("name", "")).strip().upper(),
            str(payload.get("dept", "")).strip().upper(),
            str(payload.get("exp", "")).strip(),
            str(payload.get("tpl", "")).strip(),
        ]
    ).encode("utf-8")
    return hmac.new(QR_HMAC_SECRET, msg, hashlib.sha256).hexdigest()[:16]


def _box_px(box: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
    return (
        max(0, int(box[0] * CANONICAL_WIDTH)),
        max(0, int(box[1] * CANONICAL_HEIGHT)),
        min(CANONICAL_WIDTH, int(box[2] * CANONICAL_WIDTH)),
        min(CANONICAL_HEIGHT, int(box[3] * CANONICAL_HEIGHT)),
    )


def _decode_qr_robust(
    rectified_bgr: np.ndarray, qr_box: Tuple[float, float, float, float]
) -> Tuple[Optional[str], Optional[np.ndarray]]:
    """Try decoding QR code from full card and zoomed/enhanced QR ROI."""
    detector = cv2.QRCodeDetector()

    # 1. Try ROI first (faster and handles small dense QR codes cleanly)
    qx1, qy1, qx2, qy2 = _box_px(qr_box)
    pad = 25
    rx1, ry1 = max(0, qx1 - pad), max(0, qy1 - pad)
    rx2, ry2 = min(CANONICAL_WIDTH, qx2 + pad), min(CANONICAL_HEIGHT, qy2 + pad)
    roi = rectified_bgr[ry1:ry2, rx1:rx2]

    candidates = [roi, cv2.resize(roi, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_sharp = cv2.GaussianBlur(roi_gray, (0, 0), 1.5)
    roi_unsharp = cv2.addWeighted(roi_gray, 1.6, roi_sharp, -0.6, 0)
    _, roi_otsu = cv2.threshold(roi_unsharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidates.append(cv2.resize(roi_otsu, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST))
    candidates.append(rectified_bgr)

    for idx, cand in enumerate(candidates):
        try:
            data, pts, _ = detector.detectAndDecode(cand)
            if data:
                if idx < 3 and pts is not None:
                    scale = 2.0 if idx in (1, 2) else 1.0
                    pts_mapped = (pts[0] / scale) + np.array([rx1, ry1], dtype=np.float32)
                    return data, pts_mapped
                return data, (pts[0] if pts is not None else None)
        except Exception:
            continue
    return None, None


def _detect_template(ocr_res: OcrResult, rectified_bgr: np.ndarray, requested_key: str) -> Optional[CardTemplate]:
    """Resolve requested or auto-detected institutional template."""
    if requested_key and requested_key != "auto":
        return TEMPLATES.get(requested_key)

    text_upper = (ocr_res.full_text or "").upper()
    best_tpl: Optional[CardTemplate] = None
    best_hits = 0
    for tpl in TEMPLATES.values():
        hits = sum(1 for kw in tpl.keywords if kw in text_upper)
        if hits > best_hits:
            best_hits = hits
            best_tpl = tpl

    if best_hits >= 2 and best_tpl is not None:
        return best_tpl

    # Fallback: check header banner color chromaticity if OCR missed header
    header_patch = rectified_bgr[10:105, 80:920]
    med_bgr = np.median(header_patch.reshape(-1, 3), axis=0)
    med_rgb = np.array([med_bgr[2], med_bgr[1], med_bgr[0]], dtype=np.float32)
    for tpl in TEMPLATES.values():
        target = np.array(tpl.header_rgb, dtype=np.float32)
        if np.linalg.norm(med_rgb - target) < 42.0 and best_hits >= 1:
            return tpl
    return None


def _detect_faces_in_zone(
    rectified_bgr: np.ndarray, box_norm: Tuple[float, float, float, float]
) -> Tuple[List[Tuple[int, int, int, int]], float]:
    """Detect faces inside the portrait box with OpenCV's Haar cascade and compute sharpness."""
    px1, py1, px2, py2 = _box_px(box_norm)
    roi = rectified_bgr[py1:py2, px1:px2]
    if roi.size == 0:
        return [], 0.0

    roi_h, roi_w = roi.shape[:2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    cascade = _get_face_cascade()
    if cascade is None:
        return [], sharpness

    # Equalisation + a generous minimum window keeps small, flat or printed portraits detectable.
    equalized = cv2.equalizeHist(gray)
    min_side = max(24, int(min(roi_w, roi_h) * 0.30))
    boxes = cascade.detectMultiScale(
        equalized,
        scaleFactor=1.06,
        minNeighbors=3,
        minSize=(min_side, min_side),
    )
    # Collapse heavily overlapping windows of the same face into one detection.
    merged: List[Tuple[int, int, int, int]] = []
    for fx, fy, fw, fh in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        cx, cy = fx + fw / 2.0, fy + fh / 2.0
        if any(abs(cx - (mx + mw / 2.0)) < fw * 0.5 and abs(cy - (my + mh / 2.0)) < fh * 0.5
               for mx, my, mw, mh in merged):
            continue
        merged.append((int(fx), int(fy), int(fw), int(fh)))

    mapped: List[Tuple[int, int, int, int]] = [
        (
            int(px1 + fx),
            int(py1 + fy),
            int(min(px2, px1 + fx + fw)),
            int(min(py2, py1 + fy + fh)),
        )
        for fx, fy, fw, fh in merged
    ]
    return mapped, sharpness


def _normalize_alnum(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def _parse_date_safe(s: str) -> Optional[date]:
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _extract_dates_from_text(text: str) -> List[date]:
    found: List[date] = []
    for m in re.findall(r"\b(\d{4}[-/]\d{2}[-/]\d{2}|\d{2}[-/]\d{2}[-/]\d{4})\b", text):
        d = _parse_date_safe(m)
        if d is not None:
            found.append(d)
    return found


def verify_id_card(
    raw_bytes: bytes,
    orig_bgr: np.ndarray,
    template_key: str = "auto",
) -> VerificationReport:
    """Run complete multi-layer ID card verification pipeline."""
    t0 = time.perf_counter()

    # Layer 0: Perspective rectification & tampering forensics
    forensics: ForensicResult = run_forensics(raw_bytes, orig_bgr)
    rectified = forensics.rectified_bgr

    # Layer 1: OCR & Template Resolution
    ocr_res: OcrResult = run_ocr(rectified)
    template = _detect_template(ocr_res, rectified, template_key)
    tpl_used = template.key if template else "generic"
    tpl_name = template.name if template else "Generic / Universal ID Mode"

    reasons: List[CheckReason] = []
    risk = 0

    # --- Geometry & Perspective Check ---
    if not forensics.card_detected:
        risk += 24
        reasons.append(
            CheckReason(
                severity="warning",
                category="Geometry",
                title="Non-Standard Card Geometry",
                detail=(
                    f"Input aspect ratio ({forensics.card_aspect_ratio:.2f}) deviates from standard CR80 ID "
                    "proportions (1.59) and no clear rectangular card boundary was detected."
                ),
            )
        )
    else:
        warp_note = "Perspective tilt automatically corrected." if forensics.was_perspective_corrected else "Standard flat scan geometry."
        reasons.append(
            CheckReason(
                severity="pass",
                category="Geometry",
                title="Card Boundary & Aspect Verified",
                detail=f"Aspect ratio {forensics.card_aspect_ratio:.2f} aligns with ID-1 card spec. {warp_note}",
            )
        )

    # --- Metadata / Editing Software Footprint ---
    if forensics.software_flags:
        risk += 35
        tools = ", ".join(forensics.software_flags)
        reasons.append(
            CheckReason(
                severity="critical",
                category="Metadata",
                title="Image Editing Software Signature Detected",
                detail=f"File metadata contains editing tool traces ({tools}), indicating post-processing or digital fabrication.",
            )
        )

    # --- Tampering Forensics (ELA, Noise, Seam, Copy-Move) ---
    ela_flagged = False
    if forensics.ela_photo_ratio >= 2.25 and forensics.ela_body_baseline >= 0.0:
        # Guard against near-zero uniform PNGs where absolute ELA in photo is tiny (< 2.2)
        px1, py1, px2, py2 = _box_px((0.05, 0.24, 0.32, 0.77))
        # Check actual mean magnitude using ratio * baseline
        approx_photo_ela = forensics.ela_photo_ratio * max(forensics.ela_body_baseline, 0.55)
        if approx_photo_ela > 2.6:
            ela_flagged = True
            risk += 42
            reasons.append(
                CheckReason(
                    severity="critical",
                    category="Forensics",
                    title="Portrait Compression Anomaly (Photo-Swap Signal)",
                    detail=(
                        f"Portrait zone shows {forensics.ela_photo_ratio:.2f}x higher Error Level Analysis (ELA) variance "
                        "than the surrounding card body — strongly indicating a pasted or replaced headshot."
                    ),
                )
            )

    if forensics.ela_text_spike_ratio >= 2.35 and (
        forensics.ela_text_spike_ratio * max(forensics.ela_body_baseline, 0.55) > 2.8
    ):
        ela_flagged = True
        risk += 30
        reasons.append(
            CheckReason(
                severity="critical",
                category="Forensics",
                title="Localized Text-Zone Compression Spike",
                detail=(
                    f"A localized text patch exhibits {forensics.ela_text_spike_ratio:.2f}x higher ELA error than adjacent "
                    "text lines — consistent with altered name, ID number, or expiry date."
                ),
            )
        )

    if not ela_flagged:
        if forensics.ela_max_tile_ratio >= 2.8 and forensics.ela_global_mean > 1.8:
            risk += 20
            reasons.append(
                CheckReason(
                    severity="warning",
                    category="Forensics",
                    title="Moderate Regional ELA Variance",
                    detail=(
                        f"One card tile shows {forensics.ela_max_tile_ratio:.2f}x compression difference vs card median; "
                        "inspect the ELA Heatmap tab."
                    ),
                )
            )
        else:
            reasons.append(
                CheckReason(
                    severity="pass",
                    category="Forensics",
                    title="Uniform Compression Profile (ELA Clean)",
                    detail=(
                        f"Photo/body ELA ratio ({forensics.ela_photo_ratio:.2f}x) and text-zone consistency "
                        f"({forensics.ela_text_spike_ratio:.2f}x) show no localized recompression tampering."
                    ),
                )
            )

    # Noise residual, JPEG DCT blockiness & portrait inner seam
    if forensics.noise_photo_ratio < 0.30 or forensics.noise_photo_ratio > 2.8:
        risk += 24
        reasons.append(
            CheckReason(
                severity="warning",
                category="Forensics",
                title="Portrait Noise Profile Mismatch",
                detail=(
                    f"High-frequency sensor/print noise in the photo box ({forensics.noise_photo_ratio:.2f}x card substrate) "
                    "differs sharply from the rest of the card."
                ),
            )
        )

    if forensics.photo_blockiness_ratio >= 1.24:
        risk += 42
        reasons.append(
            CheckReason(
                severity="critical",
                category="Forensics",
                title="JPEG Compression Block Mismatch in Portrait (Photo-Swap)",
                detail=(
                    f"Portrait shows {forensics.photo_blockiness_ratio:.2f}x stronger 8x8 DCT blocking artifacts than the "
                    "surrounding card — strong evidence a lower-quality photo was pasted onto the ID."
                ),
            )
        )

    if forensics.photo_seam_score >= 3.2:
        risk += 22
        reasons.append(
            CheckReason(
                severity="warning",
                category="Forensics",
                title="Sharp Cut-Paste Portrait Inset Seam",
                detail=(
                    f"Inner boundary gradient ratio ({forensics.photo_seam_score:.2f}x) indicates an abrupt digital edge "
                    "inside the portrait frame."
                ),
            )
        )

    if forensics.clone_cluster_count >= 12:
        risk += 42
        reasons.append(
            CheckReason(
                severity="critical",
                category="Forensics",
                title="Copy-Move Clone Pattern Detected",
                detail=(
                    f"Found {forensics.clone_cluster_count} spatially shifted matching keypoints inside the card body — "
                    "background texture or stamps may have been cloned over original text."
                ),
            )
        )

    # --- Layer 3: Portrait / Face Integrity ---
    photo_box = template.photo_box if template else (0.04, 0.20, 0.36, 0.84)
    faces, photo_sharpness = _detect_faces_in_zone(rectified, photo_box)
    if len(faces) == 0:
        # In generic mode also check right side in case card layout has photo on right
        if template is None:
            faces_r, sharp_r = _detect_faces_in_zone(rectified, (0.64, 0.20, 0.96, 0.84))
            if faces_r:
                faces, photo_sharpness = faces_r, sharp_r
                photo_box = (0.64, 0.20, 0.96, 0.84)

    if len(faces) == 0:
        risk += 28
        reasons.append(
            CheckReason(
                severity="warning",
                category="Biometrics",
                title="No Clear Face Detected in Portrait Zone",
                detail="Frontal-face cascade could not confirm a readable portrait in the photo area.",
            )
        )
    elif len(faces) > 1:
        risk += 25
        reasons.append(
            CheckReason(
                severity="warning",
                category="Biometrics",
                title="Multiple Faces Detected in Portrait Box",
                detail=f"Detected {len(faces)} face candidates inside the single-holder ID photo frame.",
            )
        )
    else:
        if photo_sharpness < 38.0:
            risk += 18
            reasons.append(
                CheckReason(
                    severity="warning",
                    category="Biometrics",
                    title="Low-Resolution / Blurry Portrait",
                    detail=f"Portrait sharpness ({photo_sharpness:.1f}) is unusually soft, suggesting a low-res reprint or blur.",
                )
            )
        else:
            reasons.append(
                CheckReason(
                    severity="pass",
                    category="Biometrics",
                    title="Single Clear Portrait Verified",
                    detail=f"Detected 1 frontal face in photo frame with crisp focus (Laplacian var {photo_sharpness:.0f}).",
                )
            )

    # --- Layer 4: Template Visual Security Elements ---
    if template is not None:
        hx1, hy1, hx2, hy2 = _box_px(template.header_box)
        header_patch = rectified[hy1 + 12 : hy2 - 12, hx1 + 60 : hx2 - 60]
        med_bgr = np.median(header_patch.reshape(-1, 3), axis=0)
        med_rgb = np.array([med_bgr[2], med_bgr[1], med_bgr[0]], dtype=np.float32)
        target_rgb = np.array(template.header_rgb, dtype=np.float32)
        # Compare both Euclidean and normalized chromaticity (handles camera lighting shifts)
        cos_sim = float(
            np.dot(med_rgb, target_rgb)
            / max(np.linalg.norm(med_rgb) * np.linalg.norm(target_rgb), 1e-5)
        )
        rgb_dist = float(np.linalg.norm(med_rgb - target_rgb))
        if cos_sim < 0.91 and rgb_dist > 65.0:
            risk += 32
            reasons.append(
                CheckReason(
                    severity="critical",
                    category="Template",
                    title="Counterfeit Header Banner Color",
                    detail=(
                        f"Header RGB ({int(med_rgb[0])},{int(med_rgb[1])},{int(med_rgb[2])}) mismatches official "
                        f"{template.name} palette ({template.header_rgb})."
                    ),
                )
            )
        else:
            reasons.append(
                CheckReason(
                    severity="pass",
                    category="Template",
                    title=f"Matched {template.name} Header",
                    detail=f"Banner color signature matches official institutional template (similarity {cos_sim:.2f}).",
                )
            )

        # Official Seal Check
        sx1, sy1, sx2, sy2 = _box_px(template.seal_box)
        seal_roi = rectified[sy1:sy2, sx1:sx2]
        seal_gray = cv2.cvtColor(seal_roi, cv2.COLOR_BGR2GRAY)
        seal_edges = cv2.Canny(seal_gray, 50, 150)
        seal_edge_density = float(np.mean(seal_edges > 0))
        seal_hsv = cv2.cvtColor(seal_roi, cv2.COLOR_BGR2HSV)
        seal_sat_ratio = float(np.mean(seal_hsv[:, :, 1] > 55))
        if seal_edge_density < 0.04 or seal_sat_ratio < 0.08:
            risk += 24
            reasons.append(
                CheckReason(
                    severity="warning",
                    category="Security Element",
                    title="Missing or Faded Official Seal",
                    detail=(
                        f"Institutional crest zone lacks expected ink saturation/detail "
                        f"(edge density {seal_edge_density:.2%}, ink coverage {seal_sat_ratio:.1%})."
                    ),
                )
            )
        else:
            reasons.append(
                CheckReason(
                    severity="pass",
                    category="Security Element",
                    title="Official Institutional Seal Present",
                    detail=f"Crest zone verified ({seal_sat_ratio:.1%} pigment coverage, crisp micro-detail).",
                )
            )

        # Hologram Strip Check
        lx1, ly1, lx2, ly2 = _box_px(template.hologram_box)
        holo_roi = rectified[ly1:ly2, lx1:lx2]
        holo_hsv = cv2.cvtColor(holo_roi, cv2.COLOR_BGR2HSV)
        holo_sat = float(np.mean(holo_hsv[:, :, 1]))
        holo_hue_std = float(np.std(holo_hsv[:, :, 0]))
        if holo_sat < 28.0 or holo_hue_std < 12.0:
            risk += 18
            reasons.append(
                CheckReason(
                    severity="warning",
                    category="Security Element",
                    title="Security Hologram Strip Absent or Flat",
                    detail=(
                        f"Holographic foil zone lacks iridescent multi-hue dispersion "
                        f"(sat {holo_sat:.1f}, hue spread {holo_hue_std:.1f})."
                    ),
                )
            )
        else:
            reasons.append(
                CheckReason(
                    severity="pass",
                    category="Security Element",
                    title="Holographic Security Foil Detected",
                    detail=f"Iridescent strip confirmed (hue dispersion {holo_hue_std:.1f}, sat {holo_sat:.1f}).",
                )
            )

    # --- Layer 5: Cryptographic QR & OCR Data Cross-Check ---
    qr_box = template.qr_box if template else (0.72, 0.42, 0.96, 0.85)
    qr_raw, qr_pts = _decode_qr_robust(rectified, qr_box)
    qr_parsed: Optional[Dict[str, Any]] = None
    ocr_upper = (ocr_res.full_text or "").upper()
    ocr_alnum = _normalize_alnum(ocr_upper)
    today = date.today()

    if qr_raw:
        try:
            maybe_json = json.loads(qr_raw)
            if isinstance(maybe_json, dict):
                qr_parsed = maybe_json
        except Exception:
            qr_parsed = None

        if qr_parsed and "sig" in qr_parsed and "id" in qr_parsed:
            expected_sig = compute_qr_signature(qr_parsed)
            sig_ok = hmac.compare_digest(str(qr_parsed.get("sig", "")).lower(), expected_sig.lower())
            if not sig_ok:
                risk += 58
                reasons.append(
                    CheckReason(
                        severity="critical",
                        category="Cryptography",
                        title="Forged QR Cryptographic Signature",
                        detail=(
                            f"QR HMAC-SHA256 signature '{qr_parsed.get('sig')}' failed verification — "
                            "the embedded credential payload was forged or altered."
                        ),
                    )
                )
            else:
                reasons.append(
                    CheckReason(
                        severity="pass",
                        category="Cryptography",
                        title="QR Cryptographic Signature Valid",
                        detail=f"HMAC-SHA256 seal verified for credential ID '{qr_parsed.get('id')}'.",
                    )
                )

            # Cross-check QR fields against printed OCR text
            if ocr_alnum:
                qr_id = str(qr_parsed.get("id", ""))
                qr_id_norm = _normalize_alnum(qr_id)
                if qr_id_norm and qr_id_norm not in ocr_alnum:
                    risk += 52
                    reasons.append(
                        CheckReason(
                            severity="critical",
                            category="Data Consistency",
                            title="Printed ID Mismatches Signed QR Payload",
                            detail=(
                                f"Signed QR encodes ID '{qr_id}', which does not appear in printed card text — "
                                "strong evidence of printed text tampering or QR cloning."
                            ),
                        )
                    )
                elif qr_id_norm:
                    reasons.append(
                        CheckReason(
                            severity="pass",
                            category="Data Consistency",
                            title="Printed ID Matches Signed QR",
                            detail=f"Card text confirms ID '{qr_id}' matches the cryptographic QR payload.",
                        )
                    )

                qr_name = str(qr_parsed.get("name", "")).strip()
                name_tokens = [_normalize_alnum(t) for t in qr_name.split() if len(t) >= 3]
                matched_tokens = [t for t in name_tokens if t in ocr_alnum]
                if name_tokens and len(matched_tokens) == 0:
                    risk += 48
                    reasons.append(
                        CheckReason(
                            severity="critical",
                            category="Data Consistency",
                            title="Printed Name Mismatches Signed QR Payload",
                            detail=(
                                f"Signed QR holder '{qr_name}' does not match printed cardholder name — "
                                "card text was altered after issuance."
                            ),
                        )
                    )
                elif name_tokens:
                    reasons.append(
                        CheckReason(
                            severity="pass",
                            category="Data Consistency",
                            title="Holder Name Matches Signed QR",
                            detail=f"Printed holder name verified against QR record ('{qr_name}').",
                        )
                    )

            # Expiry check
            qr_exp_str = str(qr_parsed.get("exp", ""))
            qr_exp = _parse_date_safe(qr_exp_str)
            printed_dates = _extract_dates_from_text(ocr_res.full_text or "")
            if qr_exp and printed_dates and qr_exp not in printed_dates:
                risk += 45
                reasons.append(
                    CheckReason(
                        severity="critical",
                        category="Data Consistency",
                        title="Printed Expiry Date Altered vs QR",
                        detail=(
                            f"QR encodes expiry {qr_exp.isoformat()}, while printed card shows "
                            f"{', '.join(d.isoformat() for d in printed_dates)}."
                        ),
                    )
                )
            elif qr_exp and qr_exp < today:
                risk += 32
                reasons.append(
                    CheckReason(
                        severity="warning",
                        category="Validity",
                        title="Expired ID Credential",
                        detail=f"Credential expired on {qr_exp.isoformat()} (current date {today.isoformat()}).",
                    )
                )
            elif qr_exp:
                reasons.append(
                    CheckReason(
                        severity="pass",
                        category="Validity",
                        title="Credential Within Validity Window",
                        detail=f"Valid until {qr_exp.isoformat()}.",
                    )
                )
        else:
            # Generic QR decoded (not our HMAC schema)
            reasons.append(
                CheckReason(
                    severity="info",
                    category="QR / Barcode",
                    title="QR Code Decoded (External Issuer)",
                    detail=f"Decoded QR content ({len(qr_raw)} chars). No GateGuard HMAC signature key attached.",
                )
            )
            if template is not None:
                risk += 45
                reasons.append(
                    CheckReason(
                        severity="critical",
                        category="Cryptography",
                        title="Unverified QR Payload on Institutional Card",
                        detail="QR code lacks mandatory institutional cryptographic signature.",
                    )
                )
    else:
        if template is not None:
            risk += 34
            reasons.append(
                CheckReason(
                    severity="warning",
                    category="QR / Barcode",
                    title="QR Code Missing or Unreadable",
                    detail=(
                        f"{template.name} requires a scannable verification QR code; none could be decoded "
                        "(damaged, blurred, or omitted)."
                    ),
                )
            )
        else:
            # Check OCR dates even without QR
            printed_dates = _extract_dates_from_text(ocr_res.full_text or "")
            if printed_dates:
                latest_d = max(printed_dates)
                if latest_d < today:
                    risk += 30
                    reasons.append(
                        CheckReason(
                            severity="warning",
                            category="Validity",
                            title="Printed Expiry Date Has Passed",
                            detail=f"OCR detected date {latest_d.isoformat()}, which is earlier than {today.isoformat()}.",
                        )
                    )

    if ocr_res.error:
        reasons.append(
            CheckReason(
                severity="info",
                category="OCR",
                title="OCR Engine Notice",
                detail=f"OCR returned note: {ocr_res.error}",
            )
        )
    elif not ocr_res.full_text.strip():
        risk += 16
        reasons.append(
            CheckReason(
                severity="warning",
                category="OCR",
                title="No Readable Text Extracted",
                detail="Could not extract clear typography from the card surface (blur, glare, or non-ID image).",
            )
        )

    # Clamp score and determine verdict
    risk = max(0, min(100, int(round(risk))))
    has_critical = any(r.severity == "critical" for r in reasons)

    if has_critical or risk > SUSPICIOUS_MAX_RISK:
        verdict = "FAKE"
        if risk <= SUSPICIOUS_MAX_RISK:
            risk = max(risk, SUSPICIOUS_MAX_RISK + 8)
    elif risk > GENUINE_MAX_RISK:
        verdict = "SUSPICIOUS"
    else:
        verdict = "GENUINE"

    # Confidence calculation based on decisiveness of score
    if verdict == "GENUINE":
        confidence = max(72, min(99, 98 - risk))
    elif verdict == "FAKE":
        confidence = max(75, min(99, 55 + int(risk * 0.44)))
    else:
        confidence = max(62, min(88, 86 - abs(risk - 39)))

    # Build annotated visual overlay
    annotated = rectified.copy()
    # Draw photo zone
    px1, py1, px2, py2 = _box_px(photo_box)
    p_color = (60, 60, 240) if ela_flagged else (60, 210, 110)
    cv2.rectangle(annotated, (px1, py1), (px2, py2), p_color, 2)
    cv2.putText(annotated, "PHOTO ZONE", (px1, max(18, py1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, p_color, 2)

    for fx1, fy1, fx2, fy2 in faces:
        cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), (255, 200, 40), 2)
        cv2.putText(annotated, "FACE", (fx1, max(16, fy1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 40), 1)

    # Draw QR zone
    if qr_pts is not None and len(qr_pts) >= 4:
        pts_i = qr_pts.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(annotated, [pts_i], True, (240, 190, 50), 2)
        cv2.putText(
            annotated,
            "QR VERIFIED" if (qr_parsed and risk <= SUSPICIOUS_MAX_RISK) else "QR ZONE",
            (int(qr_pts[0][0]), max(18, int(qr_pts[0][1]) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (240, 190, 50),
            2,
        )
    elif template is not None:
        qx1, qy1, qx2, qy2 = _box_px(qr_box)
        cv2.rectangle(annotated, (qx1, qy1), (qx2, qy2), (0, 165, 255), 2)
        cv2.putText(annotated, "QR MISSING", (qx1, max(18, qy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

    if template is not None:
        sx1, sy1, sx2, sy2 = _box_px(template.seal_box)
        cv2.rectangle(annotated, (sx1, sy1), (sx2, sy2), (200, 180, 60), 2)
        cv2.putText(annotated, "SEAL", (sx1, max(18, sy1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 180, 60), 1)

        lx1, ly1, lx2, ly2 = _box_px(template.hologram_box)
        cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), (220, 130, 230), 2)
        cv2.putText(annotated, "HOLOGRAM", (lx1, min(CANONICAL_HEIGHT - 8, ly2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 130, 230), 1)

    for ax1, ay1, ax2, ay2, label in forensics.anomaly_boxes:
        cv2.rectangle(annotated, (ax1, ay1), (ax2, ay2), (30, 30, 255), 3)
        cv2.putText(annotated, f"! {label}", (ax1, min(CANONICAL_HEIGHT - 10, ay2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 30, 255), 2)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    # Sort reasons: critical first, warning second, pass/info after
    order_map = {"critical": 0, "warning": 1, "info": 2, "pass": 3}
    reasons.sort(key=lambda r: order_map.get(r.severity, 4))

    return VerificationReport(
        verdict=verdict,
        risk_score=risk,
        confidence=confidence,
        processing_ms=elapsed_ms,
        template_used=tpl_used,
        template_name=tpl_name,
        reasons=reasons,
        extracted_data={
            "ocr_text": ocr_res.full_text,
            "ocr_lines": [ln.text for ln in ocr_res.lines],
            "qr_raw": qr_raw,
            "qr_parsed": qr_parsed,
            "metadata": forensics.metadata_summary,
            "software_flags": forensics.software_flags,
        },
        visual_evidence={
            "annotated_card": encode_bgr_to_data_url(annotated, ".png"),
            "ela_heatmap": forensics.ela_heatmap_b64,
            "noise_map": forensics.noise_map_b64,
        },
        metrics={
            "ela_global_mean": forensics.ela_global_mean,
            "ela_body_baseline": forensics.ela_body_baseline,
            "ela_photo_ratio": forensics.ela_photo_ratio,
            "ela_text_spike_ratio": forensics.ela_text_spike_ratio,
            "ela_max_tile_ratio": forensics.ela_max_tile_ratio,
            "noise_photo_ratio": forensics.noise_photo_ratio,
            "photo_seam_score": forensics.photo_seam_score,
            "photo_blockiness_ratio": forensics.photo_blockiness_ratio,
            "clone_cluster_count": forensics.clone_cluster_count,
            "faces_detected": len(faces),
            "photo_sharpness": round(photo_sharpness, 1),
            "perspective_corrected": forensics.was_perspective_corrected,
            "ocr_engine": ocr_res.engine,
        },
    )
