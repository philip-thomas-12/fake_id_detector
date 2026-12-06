"""Generates realistic genuine, tampered (fake), and suspicious sample ID cards."""

import json
import os
import sys
from io import BytesIO
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFilter, ImageFont, PngImagePlugin

from backend.config import CANONICAL_HEIGHT, CANONICAL_WIDTH, TEMPLATES, CardTemplate
from backend.verifier import compute_qr_signature

SAMPLES_DIR = Path(__file__).parent / "samples"

SAMPLE_CATALOG = [
    {
        "filename": "01_genuine_campus_id.png",
        "label": "Genuine Campus ID (Clean Scan)",
        "expected": "GENUINE",
        "description": "Authentic Apex University ID with valid HMAC-signed QR, matching OCR text, intact seal & hologram.",
    },
    {
        "filename": "02_genuine_camera_photo.jpg",
        "label": "Genuine ID (Tilted Gate Photo)",
        "expected": "GENUINE",
        "description": "Perspective-tilted smartphone photo on a security desk; tests auto-rectification & lighting tolerance.",
    },
    {
        "filename": "03_fake_photo_swap.jpg",
        "label": "Fake ID (Photo-Swap Tampering)",
        "expected": "FAKE",
        "description": "Impostor headshot pasted over original portrait — mismatched compression (ELA), noise & seam edge.",
    },
    {
        "filename": "04_fake_text_altered.jpg",
        "label": "Fake ID (Name & ID Text Altered)",
        "expected": "FAKE",
        "description": "Printed ID number & holder name digitally overwritten; mismatches signed QR payload & shows ELA patch.",
    },
    {
        "filename": "05_fake_forged_qr_template.png",
        "label": "Fake ID (Forged QR + Counterfeit Colors)",
        "expected": "FAKE",
        "description": "Counterfeit National Exam Pass with forged QR signature, wrong banner palette, and missing hologram.",
    },
    {
        "filename": "06_suspicious_expired_degraded.jpg",
        "label": "Suspicious ID (Expired + Worn Seal)",
        "expected": "SUSPICIOUS",
        "description": "Expired TechSummit pass with degraded print/glare over seal — flagged for manual guard inspection.",
    },
]


_REGULAR_FONTS = {
    "nt": [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
    ],
    "darwin": [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ],
    "linux": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ],
}

_BOLD_FONTS = {
    "nt": [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
    ],
    "darwin": [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
    ],
    "linux": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ],
}


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Load a real TrueType face on Windows, macOS or Linux (falls back to Pillow's default only if none exist)."""
    platform_key = "nt" if os.name == "nt" else "darwin" if sys.platform == "darwin" else "linux"
    table = _BOLD_FONTS if bold else _REGULAR_FONTS
    candidates = table[platform_key] + table["nt"] + table["darwin"] + table["linux"]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _draw_synthetic_portrait(
    width: int,
    height: int,
    skin_rgb: Tuple[int, int, int] = (218, 178, 148),
    hair_rgb: Tuple[int, int, int] = (38, 28, 24),
    shirt_rgb: Tuple[int, int, int] = (34, 62, 108),
    bg_rgb: Tuple[int, int, int] = (224, 232, 244),
    variant: int = 0,
) -> np.ndarray:
    """Render a realistic shaded frontal portrait detectable by Haar cascades."""
    img = Image.new("RGB", (width, height), bg_rgb)
    draw = ImageDraw.Draw(img)

    cx = width // 2
    # Subtle studio backdrop gradient
    for y in range(height):
        shade = int(12 * (y / max(height, 1)))
        c = tuple(max(0, min(255, ch - shade)) for ch in bg_rgb)
        draw.line([(0, y), (width, y)], fill=c)

    # Shoulders & collar
    draw.ellipse(
        [cx - int(width * 0.44), int(height * 0.72), cx + int(width * 0.44), int(height * 1.25)],
        fill=shirt_rgb,
    )
    # Neck
    neck_w = int(width * 0.16)
    neck_rgb = tuple(max(0, c - 18) for c in skin_rgb)
    draw.rectangle([cx - neck_w, int(height * 0.56), cx + neck_w, int(height * 0.78)], fill=neck_rgb)

    # Hair back
    hy_top = int(height * 0.13)
    head_rx = int(width * 0.25)
    head_ry = int(height * 0.27)
    head_cy = int(height * 0.42)
    draw.ellipse(
        [cx - head_rx - 10, hy_top - 10, cx + head_rx + 10, head_cy + int(head_ry * 0.55)],
        fill=hair_rgb,
    )

    # Ears
    ear_r = int(width * 0.05)
    draw.ellipse([cx - head_rx - ear_r, head_cy - ear_r, cx - head_rx + ear_r, head_cy + ear_r + 6], fill=neck_rgb)
    draw.ellipse([cx + head_rx - ear_r, head_cy - ear_r, cx + head_rx + ear_r, head_cy + ear_r + 6], fill=neck_rgb)

    # Face oval
    draw.ellipse(
        [cx - head_rx, head_cy - head_ry, cx + head_rx, head_cy + head_ry],
        fill=skin_rgb,
    )

    # Hair fringe / top
    if variant % 2 == 0:
        draw.pieslice(
            [cx - head_rx - 4, head_cy - head_ry - 8, cx + head_rx + 4, head_cy - int(head_ry * 0.12)],
            start=180,
            end=360,
            fill=hair_rgb,
        )
    else:
        draw.chord(
            [cx - head_rx - 2, head_cy - head_ry - 6, cx + head_rx + 2, head_cy - int(head_ry * 0.22)],
            start=175,
            end=5,
            fill=hair_rgb,
        )

    # Facial features sized proportionally for clear Haar contrast
    eye_y = head_cy - int(head_ry * 0.14)
    eye_dx = int(head_rx * 0.42)
    eye_rx = max(7, int(width * 0.048))
    eye_ry = max(5, int(height * 0.022))

    # Subtle eye-socket shadow (key Haar feature)
    socket_rgb = tuple(max(0, c - 36) for c in skin_rgb)
    for sx in (-eye_dx, eye_dx):
        draw.ellipse(
            [cx + sx - eye_rx - 6, eye_y - eye_ry - 7, cx + sx + eye_rx + 6, eye_y + eye_ry + 6],
            fill=socket_rgb,
        )
        # Sclera
        draw.ellipse([cx + sx - eye_rx, eye_y - eye_ry, cx + sx + eye_rx, eye_y + eye_ry], fill=(246, 246, 246))
        # Iris + pupil
        ir = max(4, eye_ry)
        draw.ellipse([cx + sx - ir, eye_y - ir, cx + sx + ir, eye_y + ir], fill=(42, 34, 30))
        draw.ellipse([cx + sx - 2, eye_y - 2, cx + sx + 2, eye_y + 2], fill=(12, 12, 12))
        # Eyebrow
        brow_y = eye_y - eye_ry - 10
        draw.line(
            [(cx + sx - eye_rx - 4, brow_y + 2), (cx + sx, brow_y - 2), (cx + sx + eye_rx + 4, brow_y + 1)],
            fill=hair_rgb,
            width=4,
        )

    # Nose bridge + nostril shadow
    nose_top = eye_y + 4
    nose_bot = head_cy + int(head_ry * 0.30)
    nose_hi = tuple(min(255, c + 14) for c in skin_rgb)
    nose_sh = tuple(max(0, c - 34) for c in skin_rgb)
    draw.line([(cx, nose_top), (cx, nose_bot - 4)], fill=nose_hi, width=5)
    draw.ellipse([cx - 10, nose_bot - 5, cx + 10, nose_bot + 4], fill=nose_sh)

    # Mouth / lips
    mouth_y = head_cy + int(head_ry * 0.56)
    mouth_w = int(head_rx * 0.36)
    lip_rgb = (165, 92, 90)
    draw.ellipse([cx - mouth_w, mouth_y - 5, cx + mouth_w, mouth_y + 6], fill=lip_rgb)
    draw.line([(cx - mouth_w + 2, mouth_y), (cx + mouth_w - 2, mouth_y)], fill=(110, 52, 52), width=2)

    # Soften vector edges slightly + add realistic photo sensor micro-grain
    img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    rng = np.random.default_rng(100 + variant)
    noise = rng.normal(0, 2.5, arr.shape).astype(np.float32)
    arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return arr


def _make_qr_image(payload: Dict[str, str], size: int) -> Image.Image:
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(json.dumps(payload, separators=(",", ":")))
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    return img.resize((size, size), Image.NEAREST)


def _render_card(
    tpl: CardTemplate,
    card_data: Dict[str, str],
    portrait_variant: int = 0,
    header_override: Tuple[int, int, int] = None,
    include_seal: bool = True,
    include_hologram: bool = True,
    forged_sig: bool = False,
) -> Tuple[np.ndarray, Dict[str, str]]:
    """Render a crisp canonical 1000x630 institutional ID card."""
    W, H = CANONICAL_WIDTH, CANONICAL_HEIGHT
    card = Image.new("RGB", (W, H), (247, 249, 252))
    draw = ImageDraw.Draw(card)

    # Subtle security guilloche wave lines across card background
    for offset in range(-40, W + 40, 28):
        pts = [
            (x, int(H * 0.55 + 95 * np.sin((x + offset) * 0.015)))
            for x in range(0, W + 1, 20)
        ]
        draw.line(pts, fill=(233, 238, 247), width=1)

    # Outer card border
    draw.rectangle([2, 2, W - 3, H - 3], outline=(200, 210, 224), width=3)

    # Header banner
    hdr_col = header_override or tpl.header_rgb
    hx1, hy1, hx2, hy2 = [int(v * s) for v, s in zip(tpl.header_box, (W, H, W, H))]
    draw.rectangle([hx1, hy1, hx2, hy2], fill=hdr_col)
    draw.rectangle([hx1, hy2 - 7, hx2, hy2], fill=tpl.accent_rgb)

    f_title = _load_font(34, bold=True)
    f_sub = _load_font(18, bold=False)
    f_lbl = _load_font(16, bold=True)
    f_val = _load_font(26, bold=True)
    f_val_sm = _load_font(21, bold=False)

    draw.text((34, 22), tpl.institution, font=f_title, fill=(255, 255, 255))
    draw.text((36, 68), tpl.name.upper(), font=f_sub, fill=(228, 234, 245))

    # Portrait box
    px1, py1, px2, py2 = [int(v * s) for v, s in zip(tpl.photo_box, (W, H, W, H))]
    portrait_bgr = _draw_synthetic_portrait(px2 - px1, py2 - py1, variant=portrait_variant)
    portrait_rgb = Image.fromarray(cv2.cvtColor(portrait_bgr, cv2.COLOR_BGR2RGB))
    card.paste(portrait_rgb, (px1, py1))
    draw.rectangle([px1, py1, px2, py2], outline=hdr_col, width=3)

    # Text fields
    tx1 = int(tpl.text_box[0] * W)
    ty = int(tpl.text_box[1] * H) + 8
    fields = [
        ("CARDHOLDER NAME", card_data["name"], True),
        ("CREDENTIAL ID", card_data["id"], True),
        ("DEPARTMENT / ROLE", card_data["dept"], False),
        ("VALID UNTIL", card_data["exp"], False),
    ]
    for lbl, val, is_big in fields:
        draw.text((tx1, ty), lbl, font=f_lbl, fill=(105, 118, 138))
        ty += 22
        draw.text((tx1, ty), val, font=f_val if is_big else f_val_sm, fill=(22, 30, 46))
        ty += 52 if is_big else 46

    # Seal / Crest
    if include_seal:
        sx1, sy1, sx2, sy2 = [int(v * s) for v, s in zip(tpl.seal_box, (W, H, W, H))]
        scx, scy = (sx1 + sx2) // 2, (sy1 + sy2) // 2
        sr = min(sx2 - sx1, sy2 - sy1) // 2 - 4
        draw.ellipse([scx - sr, scy - sr, scx + sr, scy + sr], outline=tpl.accent_rgb, width=5)
        draw.ellipse([scx - sr + 10, scy - sr + 10, scx + sr - 10, scy + sr - 10], outline=hdr_col, width=3)
        draw.text((scx - 24, scy - 10), "VALID", font=_load_font(16, bold=True), fill=hdr_col)

    # Hologram iridescent strip
    if include_hologram:
        lx1, ly1, lx2, ly2 = [int(v * s) for v, s in zip(tpl.hologram_box, (W, H, W, H))]
        holo_w = lx2 - lx1
        for x in range(lx1, lx2):
            t = (x - lx1) / max(holo_w, 1)
            r = int(128 + 110 * np.sin(2 * np.pi * t))
            g = int(128 + 110 * np.sin(2 * np.pi * t + 2.1))
            b = int(128 + 110 * np.sin(2 * np.pi * t + 4.2))
            draw.line([(x, ly1), (x, ly2)], fill=(r, g, b))
        draw.text((lx1 + 14, ly1 + 18), "SECURITY FOIL • VERIFIED", font=_load_font(15, bold=True), fill=(25, 25, 35))
        draw.rectangle([lx1, ly1, lx2, ly2], outline=(160, 175, 195), width=2)

    # Signed QR payload
    qr_payload = {
        "id": card_data["id"],
        "name": card_data["name"],
        "dept": card_data["dept"],
        "exp": card_data["exp"],
        "tpl": tpl.key,
    }
    sig = compute_qr_signature(qr_payload)
    if forged_sig:
        sig = "deadbeef00112233"
    qr_payload["sig"] = sig

    qx1, qy1, qx2, qy2 = [int(v * s) for v, s in zip(tpl.qr_box, (W, H, W, H))]
    qr_size = min(qx2 - qx1, qy2 - qy1)
    qr_img = _make_qr_image(qr_payload, qr_size)
    card.paste(qr_img, (qx1, qy1))

    # Footer bar
    draw.text(
        (36, H - 36),
        f"ISSUED BY {tpl.institution} • DIGITAL GATE VERIFICATION ENABLED",
        font=_load_font(14, bold=False),
        fill=(120, 132, 150),
    )

    bgr = cv2.cvtColor(np.array(card), cv2.COLOR_RGB2BGR)
    return bgr, qr_payload


def generate_all_samples() -> Path:
    """Create all 6 sample ID cards in samples/."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Genuine Campus ID
    tpl_apex = TEMPLATES["apex_university"]
    g_bgr, _ = _render_card(
        tpl_apex,
        {
            "name": "ALICE CHEN",
            "id": "STU-2026-1042",
            "dept": "COMPUTER SCIENCE",
            "exp": "2028-06-30",
        },
        portrait_variant=0,
    )
    cv2.imwrite(str(SAMPLES_DIR / "01_genuine_campus_id.png"), g_bgr)

    # 2. Genuine Tilted Camera Photo (perspective warp on textured desk + natural grain)
    desk = np.full((860, 1280, 3), (68, 76, 88), dtype=np.uint8)
    rng = np.random.default_rng(42)
    desk_grain = rng.normal(0, 4, desk.shape).astype(np.int16)
    desk = np.clip(desk.astype(np.int16) + desk_grain, 0, 255).astype(np.uint8)

    g2_bgr, _ = _render_card(
        tpl_apex,
        {
            "name": "MARCUS PATEL",
            "id": "STU-2026-2089",
            "dept": "ROBOTICS ENG.",
            "exp": "2028-08-15",
        },
        portrait_variant=1,
    )
    src_pts = np.array([[0, 0], [CANONICAL_WIDTH, 0], [CANONICAL_WIDTH, CANONICAL_HEIGHT], [0, CANONICAL_HEIGHT]], dtype=np.float32)
    dst_pts = np.array([[155, 115], [1110, 95], [1165, 745], [120, 725]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_card = cv2.warpPerspective(g2_bgr, M, (1280, 860))
    mask = np.zeros((860, 1280), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)
    desk[mask > 0] = warped_card[mask > 0]
    # Add uniform camera sensor noise across entire photo
    cam_noise = rng.normal(0, 2.2, desk.shape).astype(np.float32)
    desk = np.clip(desk.astype(np.float32) + cam_noise, 0, 255).astype(np.uint8)
    cv2.imwrite(str(SAMPLES_DIR / "02_genuine_camera_photo.jpg"), desk, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # 3. Fake Photo-Swap Tampering (base card saved at Q=92, then low-quality Q=48 resized headshot pasted on top)
    base_swap, _ = _render_card(
        tpl_apex,
        {
            "name": "PRIYA NAIR",
            "id": "STU-2026-3310",
            "dept": "BIOENGINEERING",
            "exp": "2028-06-30",
        },
        portrait_variant=2,
    )
    ok, buf92 = cv2.imencode(".jpg", base_swap, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    swap_card = cv2.imdecode(buf92, cv2.IMREAD_COLOR)

    px1, py1, px2, py2 = [int(v * s) for v, s in zip(tpl_apex.photo_box, (CANONICAL_WIDTH, CANONICAL_HEIGHT, CANONICAL_WIDTH, CANONICAL_HEIGHT))]
    impostor = _draw_synthetic_portrait(
        px2 - px1,
        py2 - py1,
        skin_rgb=(176, 136, 108),
        hair_rgb=(20, 20, 22),
        shirt_rgb=(135, 35, 40),
        bg_rgb=(245, 228, 210),
        variant=5,
    )
    # Double-compress impostor at low quality and add crisp digital border to simulate pasted JPEG headshot
    _, imp_buf = cv2.imencode(".jpg", impostor, [int(cv2.IMWRITE_JPEG_QUALITY), 32])
    impostor_q32 = cv2.imdecode(imp_buf, cv2.IMREAD_COLOR)
    swap_card[py1 + 3 : py2 - 3, px1 + 3 : px2 - 3] = impostor_q32[3:-3, 3:-3]
    cv2.imwrite(str(SAMPLES_DIR / "03_fake_photo_swap.jpg"), swap_card, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    # 4. Fake Text Altered (signed QR is for DAVID KIM / STU-2026-4411, but printed text overwritten)
    base_txt, _ = _render_card(
        tpl_apex,
        {
            "name": "DAVID KIM",
            "id": "STU-2026-4411",
            "dept": "DATA SCIENCE",
            "exp": "2028-06-30",
        },
        portrait_variant=3,
    )
    _, buf_txt = cv2.imencode(".jpg", base_txt, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    txt_card = cv2.imdecode(buf_txt, cv2.IMREAD_COLOR)
    pil_txt = Image.fromarray(cv2.cvtColor(txt_card, cv2.COLOR_BGR2RGB))
    d_txt = ImageDraw.Draw(pil_txt)
    # Paint white rectangle over Name & ID and write forged identity
    d_txt.rectangle([345, 175, 725, 325], fill=(247, 249, 252))
    d_txt.text((350, 182), "ROHAN VERMA", font=_load_font(26, bold=True), fill=(15, 22, 35))
    d_txt.text((350, 234), "CREDENTIAL ID", font=_load_font(16, bold=True), fill=(105, 118, 138))
    d_txt.text((350, 256), "STU-2026-9999", font=_load_font(26, bold=True), fill=(15, 22, 35))
    # Add a Photoshop EXIF Software tag so the metadata layer also has a real signal to report
    exif = Image.Exif()
    exif[305] = "Adobe Photoshop 2025 (Windows)"
    pil_txt.save(str(SAMPLES_DIR / "04_fake_text_altered.jpg"), quality=96, exif=exif)

    # 5. Fake Forged QR + Counterfeit Template Colors + Missing Hologram
    tpl_exam = TEMPLATES["exam_hall"]
    forged_bgr, _ = _render_card(
        tpl_exam,
        {
            "name": "ELENA ROSTOVA",
            "id": "EXM-2026-7780",
            "dept": "MEDICAL ENTRANCE",
            "exp": "2027-05-20",
        },
        portrait_variant=4,
        header_override=(65, 130, 50),  # Wrong green header instead of official crimson
        include_seal=False,
        include_hologram=False,
        forged_sig=True,
    )
    forged_pil = Image.fromarray(cv2.cvtColor(forged_bgr, cv2.COLOR_BGR2RGB))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Software", "Canva Pro Editor")
    forged_pil.save(str(SAMPLES_DIR / "05_fake_forged_qr_template.png"), pnginfo=meta)

    # 6. Suspicious Expired & Degraded / Glare-Obscured Pass
    tpl_event = TEMPLATES["tech_summit"]
    susp_bgr, _ = _render_card(
        tpl_event,
        {
            "name": "SAMUEL OKONKWO",
            "id": "EVT-2025-0512",
            "dept": "SPEAKER ACCESS",
            "exp": "2025-11-30",  # Expired!
        },
        portrait_variant=1,
        include_hologram=False,  # Faded / washed-out hologram
    )
    # Slight print wear blur
    susp_bgr = cv2.GaussianBlur(susp_bgr, (3, 3), 0.7)
    cv2.imwrite(str(SAMPLES_DIR / "06_suspicious_expired_degraded.jpg"), susp_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])

    return SAMPLES_DIR


if __name__ == "__main__":
    out_dir = generate_all_samples()
    print(f"Generated samples in {out_dir}")

