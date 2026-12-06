"""Image forensics: perspective rectification, ELA, noise residual, seam check, copy-move, and metadata."""

import base64
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image

from .config import CANONICAL_HEIGHT, CANONICAL_WIDTH


EDITING_SIGNATURES = [
    "photoshop",
    "adobe",
    "gimp",
    "canva",
    "picsart",
    "pixlr",
    "snapseed",
    "photopea",
    "illustrator",
    "figma",
    "affinity",
    "paint.net",
    "corel",
    "lightroom",
    "fotor",
    "remini",
]


@dataclass
class ForensicResult:
    rectified_bgr: np.ndarray
    was_perspective_corrected: bool
    card_aspect_ratio: float
    card_detected: bool
    ela_heatmap_b64: str
    noise_map_b64: str
    ela_global_mean: float
    ela_body_baseline: float
    ela_photo_ratio: float
    ela_text_spike_ratio: float
    ela_max_tile_ratio: float
    noise_photo_ratio: float
    noise_max_tile_ratio: float
    photo_seam_score: float
    photo_blockiness_ratio: float
    clone_cluster_count: int
    clone_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    anomaly_boxes: List[Tuple[int, int, int, int, str]] = field(default_factory=list)
    software_flags: List[str] = field(default_factory=list)
    metadata_summary: Dict[str, Any] = field(default_factory=dict)


def encode_bgr_to_data_url(image_bgr: np.ndarray, ext: str = ".png") -> str:
    """Encode an OpenCV BGR image to a base64 data URL."""
    ok, buf = cv2.imencode(ext, image_bgr)
    if not ok:
        return ""
    mime = "image/png" if ext == ".png" else "image/jpeg"
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def localize_and_rectify_card(
    image_bgr: np.ndarray,
) -> Tuple[np.ndarray, bool, float, bool]:
    """Detect ID card boundaries in a photo and warp to canonical CR80 dimensions.

    Returns (rectified_bgr, was_perspective_corrected, detected_aspect_ratio, card_detected).
    """
    h, w = image_bgr.shape[:2]
    orig_ratio = w / max(h, 1)

    # Rotate portrait-oriented card scan if it's clearly a vertical full-card scan
    work_img = image_bgr
    if 0.55 <= orig_ratio <= 0.78:
        # Could be a rotated horizontal card or vertical card; try quad search first
        pass

    # Detect outer uniform margin vs full-frame scan
    gray = cv2.cvtColor(work_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    best_quad = None
    best_area = 0.0
    img_area = float(h * w)

    for low, high in [(30, 110), (50, 150), (20, 80)]:
        edges = cv2.Canny(blurred, low, high)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
            area = cv2.contourArea(cnt)
            if area < 0.18 * img_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
            if len(approx) == 4:
                pts = approx.reshape(4, 2).astype("float32")
                ordered = _order_quad_points(pts)
                w_top = np.linalg.norm(ordered[1] - ordered[0])
                w_bot = np.linalg.norm(ordered[2] - ordered[3])
                h_left = np.linalg.norm(ordered[3] - ordered[0])
                h_right = np.linalg.norm(ordered[2] - ordered[1])
                avg_w = (w_top + w_bot) / 2.0
                avg_h = (h_left + h_right) / 2.0
                if avg_h < 20 or avg_w < 20:
                    continue
                ratio = max(avg_w, avg_h) / min(avg_w, avg_h)
                if 1.25 <= ratio <= 1.95 and area > best_area:
                    best_area = area
                    best_quad = ordered
        if best_quad is not None:
            break

    # If a genuine perspective quad inside a photo was found (covering 18%..90% of frame)
    if best_quad is not None and best_area < 0.90 * img_area:
        w_top = np.linalg.norm(best_quad[1] - best_quad[0])
        h_left = np.linalg.norm(best_quad[3] - best_quad[0])
        is_portrait_quad = h_left > w_top * 1.15
        if is_portrait_quad:
            dst = np.array(
                [
                    [0, 0],
                    [CANONICAL_HEIGHT - 1, 0],
                    [CANONICAL_HEIGHT - 1, CANONICAL_WIDTH - 1],
                    [0, CANONICAL_WIDTH - 1],
                ],
                dtype="float32",
            )
            M = cv2.getPerspectiveTransform(best_quad, dst)
            warped = cv2.warpPerspective(work_img, M, (CANONICAL_HEIGHT, CANONICAL_WIDTH))
            warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
            ratio = h_left / max(w_top, 1.0)
        else:
            dst = np.array(
                [
                    [0, 0],
                    [CANONICAL_WIDTH - 1, 0],
                    [CANONICAL_WIDTH - 1, CANONICAL_HEIGHT - 1],
                    [0, CANONICAL_HEIGHT - 1],
                ],
                dtype="float32",
            )
            M = cv2.getPerspectiveTransform(best_quad, dst)
            warped = cv2.warpPerspective(work_img, M, (CANONICAL_WIDTH, CANONICAL_HEIGHT))
            ratio = w_top / max(h_left, 1.0)
        return warped, True, float(ratio), True

    # Already cropped scan or full-frame card
    if 0.55 <= orig_ratio <= 0.78:
        work_img = cv2.rotate(work_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        orig_ratio = work_img.shape[1] / max(work_img.shape[0], 1)

    rectified = cv2.resize(
        work_img, (CANONICAL_WIDTH, CANONICAL_HEIGHT), interpolation=cv2.INTER_AREA
    )
    card_detected = 1.25 <= orig_ratio <= 1.95 or best_quad is not None
    return rectified, False, float(orig_ratio), card_detected


def inspect_metadata(raw_bytes: bytes) -> Tuple[List[str], Dict[str, Any]]:
    """Inspect EXIF and PNG metadata for editing software footprints."""
    software_flags: List[str] = []
    summary: Dict[str, Any] = {}
    try:
        with Image.open(BytesIO(raw_bytes)) as pil_img:
            summary["format"] = pil_img.format or "UNKNOWN"
            summary["dimensions"] = f"{pil_img.width}x{pil_img.height}"

            info_strings: List[str] = []
            for k, v in (pil_img.info or {}).items():
                val_str = str(v)
                if len(val_str) > 300:
                    val_str = val_str[:300] + "..."
                if k.lower() not in ("icc_profile", "dpi"):
                    summary[f"meta_{k}"] = val_str
                info_strings.append(f"{k}:{v}")

            exif = pil_img.getexif()
            if exif:
                for tag_id, val in exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    val_str = str(val)
                    if tag_name in ("Software", "Make", "Model", "DateTime", "Artist", "ProcessingSoftware"):
                        summary[tag_name] = val_str[:160]
                    info_strings.append(f"{tag_name}:{val_str}")

            combined = " ".join(info_strings).lower()
            for sig in EDITING_SIGNATURES:
                if sig in combined:
                    software_flags.append(sig.title())
    except Exception as exc:
        summary["metadata_error"] = str(exc)

    return sorted(set(software_flags)), summary


def _box_to_pixels(box: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
    x1 = max(0, int(box[0] * CANONICAL_WIDTH))
    y1 = max(0, int(box[1] * CANONICAL_HEIGHT))
    x2 = min(CANONICAL_WIDTH, int(box[2] * CANONICAL_WIDTH))
    y2 = min(CANONICAL_HEIGHT, int(box[3] * CANONICAL_HEIGHT))
    return x1, y1, x2, y2


def run_forensics(
    raw_bytes: bytes,
    orig_bgr: np.ndarray,
    photo_box_norm: Tuple[float, float, float, float] = (0.05, 0.24, 0.32, 0.77),
    text_box_norm: Tuple[float, float, float, float] = (0.35, 0.24, 0.73, 0.80),
    qr_box_norm: Tuple[float, float, float, float] = (0.75, 0.45, 0.95, 0.82),
) -> ForensicResult:
    """Run full multi-method tampering forensics on an ID image."""
    rectified, was_warped, aspect_ratio, card_detected = localize_and_rectify_card(orig_bgr)
    software_flags, meta_summary = inspect_metadata(raw_bytes)

    # 1. Error Level Analysis (ELA)
    ok, jpg_buf = cv2.imencode(".jpg", rectified, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if ok:
        recomp = cv2.imdecode(jpg_buf, cv2.IMREAD_COLOR)
    else:
        recomp = rectified.copy()

    ela_diff = cv2.absdiff(rectified, recomp).astype(np.float32)
    ela_gray = np.mean(ela_diff, axis=2)

    # Build clean heatmap visualization
    scale_cap = max(12.0, float(np.percentile(ela_gray, 99.2)))
    ela_norm = np.clip((ela_gray / scale_cap) * 255.0, 0, 255).astype(np.uint8)
    ela_heatmap = cv2.applyColorMap(ela_norm, cv2.COLORMAP_INFERNO)
    ela_b64 = encode_bgr_to_data_url(ela_heatmap, ".png")

    px1, py1, px2, py2 = _box_to_pixels(photo_box_norm)
    tx1, ty1, tx2, ty2 = _box_to_pixels(text_box_norm)
    qx1, qy1, qx2, qy2 = _box_to_pixels(qr_box_norm)

    # Compute neutral body baseline outside photo, QR, and outer edge
    body_mask = np.ones((CANONICAL_HEIGHT, CANONICAL_WIDTH), dtype=bool)
    body_mask[:120, :] = False  # Exclude header banner
    body_mask[-30:, :] = False
    body_mask[:, :25] = False
    body_mask[:, -25:] = False
    body_mask[py1:py2, px1:px2] = False
    body_mask[qy1:qy2, qx1:qx2] = False

    body_vals = ela_gray[body_mask]
    ela_body_baseline = float(np.median(body_vals)) if body_vals.size > 0 else float(np.median(ela_gray))
    ela_global_mean = float(np.mean(ela_gray))

    # Inner portrait ELA (avoiding the 8px frame border)
    ipx1, ipy1, ipx2, ipy2 = px1 + 8, py1 + 8, px2 - 8, py2 - 8
    photo_patch = ela_gray[ipy1:ipy2, ipx1:ipx2]
    photo_ela_mean = float(np.mean(photo_patch)) if photo_patch.size > 0 else ela_body_baseline
    denom = max(ela_body_baseline, 0.55)
    ela_photo_ratio = photo_ela_mean / denom

    # Text-zone ELA spike (using 40x24 sliding block means inside text region to catch altered text!)
    text_patch = ela_gray[ty1:ty2, tx1:tx2]
    text_block_means: List[Tuple[float, int, int, int, int]] = []
    step_y, step_x = 24, 48
    for yy in range(ty1, max(ty1 + 1, ty2 - step_y), 16):
        for xx in range(tx1, max(tx1 + 1, tx2 - step_x), 24):
            blk = ela_gray[yy : yy + step_y, xx : xx + step_x]
            if blk.size > 0:
                text_block_means.append((float(np.mean(blk)), xx, yy, xx + step_x, yy + step_y))

    ela_text_spike_ratio = 1.0
    anomaly_boxes: List[Tuple[int, int, int, int, str]] = []
    if text_block_means:
        vals_only = [b[0] for b in text_block_means]
        text_med = max(float(np.median(vals_only)), denom)
        hottest_text = max(text_block_means, key=lambda b: b[0])
        ela_text_spike_ratio = hottest_text[0] / text_med
        if ela_text_spike_ratio >= 2.25 and hottest_text[0] > 3.2:
            anomaly_boxes.append(
                (hottest_text[1], hottest_text[2], hottest_text[3], hottest_text[4], "Text ELA Spike")
            )

    # 8x5 tile grid ELA check (excluding header & QR)
    tile_means: List[Tuple[float, int, int, int, int]] = []
    tw = CANONICAL_WIDTH // 8
    th = CANONICAL_HEIGHT // 5
    for r in range(1, 5):  # skip top header row
        for c in range(8):
            x_a, y_a = c * tw, r * th
            x_b, y_b = (c + 1) * tw, (r + 1) * th
            # skip QR tile overlap
            if x_a >= qx1 - 20 and y_a >= qy1 - 20:
                continue
            tile = ela_gray[y_a:y_b, x_a:x_b]
            tile_means.append((float(np.mean(tile)), x_a, y_a, x_b, y_b))

    ela_max_tile_ratio = 1.0
    if tile_means:
        t_vals = [t[0] for t in tile_means]
        t_med = max(float(np.median(t_vals)), denom)
        hottest_tile = max(tile_means, key=lambda t: t[0])
        ela_max_tile_ratio = hottest_tile[0] / t_med

    if ela_photo_ratio >= 2.3 and photo_ela_mean > 3.0:
        anomaly_boxes.append((px1, py1, px2, py2, f"Photo ELA {ela_photo_ratio:.1f}x"))

    # 2. High-pass noise residual, JPEG 8x8 blockiness & inner cut-paste seam check
    gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    lap_cap = max(18.0, float(np.percentile(lap, 99.0)))
    lap_norm = np.clip((lap / lap_cap) * 255.0, 0, 255).astype(np.uint8)
    noise_map = cv2.applyColorMap(lap_norm, cv2.COLORMAP_TURBO)
    noise_b64 = encode_bgr_to_data_url(noise_map, ".png")

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)

    # Compare high-frequency noise on smooth substrate regions (grad < 22) excluding text/QR/seal
    blur_gray = cv2.GaussianBlur(gray, (5, 5), 0)
    hf_noise = gray - blur_gray
    smooth_body_mask = body_mask.copy()
    smooth_body_mask[ty1:ty2, tx1:tx2] = False
    smooth_body_mask[120:280, 740:960] = False  # seal zone
    smooth_body_mask[490:590, 40:340] = False  # hologram zone
    smooth_body_mask &= grad_mag < 22.0

    smooth_photo_mask = np.zeros_like(body_mask)
    smooth_photo_mask[ipy1 + 4 : ipy2 - 4, ipx1 + 4 : ipx2 - 4] = True
    smooth_photo_mask &= grad_mag < 22.0

    body_noise_std = (
        float(np.std(hf_noise[smooth_body_mask]))
        if np.sum(smooth_body_mask) > 200
        else float(np.std(hf_noise[body_mask]))
    )
    photo_noise_std = (
        float(np.std(hf_noise[smooth_photo_mask]))
        if np.sum(smooth_photo_mask) > 150
        else float(np.std(hf_noise[ipy1:ipy2, ipx1:ipx2]))
    )
    noise_photo_ratio = photo_noise_std / max(body_noise_std, 0.55)

    # Tile-level noise ratio (detects smoothed-over / blurred-out patches)
    noise_tile_stds: List[float] = []
    for _, x_a, y_a, x_b, y_b in tile_means:
        patch_hf = hf_noise[y_a:y_b, x_a:x_b]
        patch_gm = grad_mag[y_a:y_b, x_a:x_b]
        sub = patch_hf[patch_gm < 22.0]
        if sub.size > 100:
            noise_tile_stds.append(float(np.std(sub)))
    noise_max_tile_ratio = 1.0
    if noise_tile_stds:
        med_n = max(float(np.median(noise_tile_stds)), 0.55)
        noise_max_tile_ratio = max(noise_tile_stds) / med_n

    # Inner cut-paste seam check: compare 5px..9px inset ring (strictly inside frame border)
    # vs interior portrait gradient. Pasted photos with a crop edge create a ridge inside the frame.
    ix1, iy1, ix2, iy2 = px1 + 5, py1 + 5, px2 - 5, py2 - 5
    top_edge = float(np.mean(grad_mag[iy1 : iy1 + 4, ix1:ix2]))
    bot_edge = float(np.mean(grad_mag[iy2 - 4 : iy2, ix1:ix2]))
    left_edge = float(np.mean(grad_mag[iy1:iy2, ix1 : ix1 + 4]))
    right_edge = float(np.mean(grad_mag[iy1:iy2, ix2 - 4 : ix2]))
    ring_grad = (top_edge + bot_edge + left_edge + right_edge) / 4.0
    inner_grad = float(np.mean(grad_mag[iy1 + 12 : iy2 - 12, ix1 + 12 : ix2 - 12]))
    photo_seam_score = ring_grad / max(inner_grad, 6.0)

    # 8x8 JPEG DCT blockiness ratio (catches low-Q JPEG headshots pasted onto clean/high-Q cards)
    def _blockiness(patch: np.ndarray) -> float:
        if patch.shape[0] < 24 or patch.shape[1] < 24:
            return 1.0
        dh = np.abs(np.diff(patch, axis=1))
        dv = np.abs(np.diff(patch, axis=0))
        bh = float(np.mean(dh[:, 7::8])) if dh.shape[1] > 8 else 1.0
        nb_mask_h = np.ones(dh.shape[1], dtype=bool)
        nb_mask_h[7::8] = False
        nbh = float(np.mean(dh[:, nb_mask_h])) if np.any(nb_mask_h) else 1.0
        bv = float(np.mean(dv[7::8, :])) if dv.shape[0] > 8 else 1.0
        nb_mask_v = np.ones(dv.shape[0], dtype=bool)
        nb_mask_v[7::8] = False
        nbv = float(np.mean(dv[nb_mask_v, :])) if np.any(nb_mask_v) else 1.0
        return ((bh / max(nbh, 0.25)) + (bv / max(nbv, 0.25))) / 2.0

    photo_block = _blockiness(gray[ipy1:ipy2, ipx1:ipx2])
    body_block = _blockiness(gray[360:560, 360:720])
    photo_blockiness_ratio = photo_block / max(body_block, 0.7)
    if photo_block > 1.28 and photo_blockiness_ratio >= 1.24:
        anomaly_boxes.append((px1, py1, px2, py2, "JPEG Block Mismatch"))

    # 3. Copy-Move / Clone Detection (ORB self-matching outside QR & border)
    clone_cluster_count = 0
    clone_boxes: List[Tuple[int, int, int, int]] = []
    try:
        mask_orb = np.full((CANONICAL_HEIGHT, CANONICAL_WIDTH), 255, dtype=np.uint8)
        mask_orb[:125, :] = 0  # exclude header text/logo
        mask_orb[qy1 - 15 : qy2 + 15, qx1 - 15 : qx2 + 15] = 0  # exclude QR modules
        mask_orb[:35, :] = 0
        mask_orb[-35:, :] = 0
        mask_orb[:, :35] = 0
        mask_orb[:, -35:] = 0

        orb = cv2.ORB_create(nfeatures=650)
        kps, des = orb.detectAndCompute(gray.astype(np.uint8), mask_orb)
        if des is not None and len(kps) >= 14:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING)
            matches = bf.knnMatch(des, des, k=4)
            shift_bins: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]] = {}
            for m_list in matches:
                for m in m_list:
                    if m.queryIdx == m.trainIdx or m.distance > 20:
                        continue
                    p1 = kps[m.queryIdx].pt
                    p2 = kps[m.trainIdx].pt
                    dist_px = np.hypot(p1[0] - p2[0], p1[1] - p2[1])
                    if dist_px < 60:
                        continue
                    dx = int(round((p2[0] - p1[0]) / 10.0)) * 10
                    dy = int(round((p2[1] - p1[1]) / 10.0)) * 10
                    key = (dx, dy)
                    shift_bins.setdefault(key, []).append(
                        (int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))
                    )
            if shift_bins:
                best_bin = max(shift_bins.values(), key=len)
                xs = [b[0] for b in best_bin]
                ys = [b[1] for b in best_bin]
                if len(best_bin) >= 12 and np.std(xs) > 10 and np.std(ys) > 10:
                    clone_cluster_count = len(best_bin)
                    p_x1, p_y1 = max(0, min(xs) - 20), max(0, min(ys) - 20)
                    p_x2, p_y2 = min(CANONICAL_WIDTH, max(xs) + 20), min(CANONICAL_HEIGHT, max(ys) + 20)
                    clone_boxes.append((p_x1, p_y1, p_x2, p_y2))
                    anomaly_boxes.append((p_x1, p_y1, p_x2, p_y2, "Cloned Region"))
    except Exception:
        pass

    return ForensicResult(
        rectified_bgr=rectified,
        was_perspective_corrected=was_warped,
        card_aspect_ratio=round(aspect_ratio, 3),
        card_detected=card_detected,
        ela_heatmap_b64=ela_b64,
        noise_map_b64=noise_b64,
        ela_global_mean=round(ela_global_mean, 3),
        ela_body_baseline=round(ela_body_baseline, 3),
        ela_photo_ratio=round(ela_photo_ratio, 2),
        ela_text_spike_ratio=round(ela_text_spike_ratio, 2),
        ela_max_tile_ratio=round(ela_max_tile_ratio, 2),
        noise_photo_ratio=round(noise_photo_ratio, 2),
        noise_max_tile_ratio=round(noise_max_tile_ratio, 2),
        photo_seam_score=round(photo_seam_score, 2),
        photo_blockiness_ratio=round(photo_blockiness_ratio, 2),
        clone_cluster_count=clone_cluster_count,
        clone_boxes=clone_boxes,
        anomaly_boxes=anomaly_boxes,
        software_flags=software_flags,
        metadata_summary=meta_summary,
    )
