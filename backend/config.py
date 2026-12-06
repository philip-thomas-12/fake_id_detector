"""Configuration, institutional card templates, and verification thresholds."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

# Canonical normalized card dimensions (CR80 standard 85.6mm x 53.98mm -> 1.586 ratio)
CANONICAL_WIDTH = 1000
CANONICAL_HEIGHT = 630

# Shared HMAC secret for demo institutional cryptographic QR verification
QR_HMAC_SECRET = b"GateGuard-Campus-Verify-2026-SecretKey!"

# Verdict thresholds on 0..100 risk score
GENUINE_MAX_RISK = 24
SUSPICIOUS_MAX_RISK = 54


@dataclass(frozen=True)
class CardTemplate:
    key: str
    name: str
    institution: str
    keywords: List[str]
    header_rgb: Tuple[int, int, int]
    accent_rgb: Tuple[int, int, int]
    id_prefix: str
    # Normalized bounding boxes: (x1, y1, x2, y2) in 0..1
    header_box: Tuple[float, float, float, float]
    photo_box: Tuple[float, float, float, float]
    text_box: Tuple[float, float, float, float]
    qr_box: Tuple[float, float, float, float]
    seal_box: Tuple[float, float, float, float]
    hologram_box: Tuple[float, float, float, float]


TEMPLATES: Dict[str, CardTemplate] = {
    "apex_university": CardTemplate(
        key="apex_university",
        name="Apex University Campus ID",
        institution="APEX UNIVERSITY",
        keywords=["APEX", "UNIVERSITY", "CAMPUS", "STUDENT", "FACULTY"],
        header_rgb=(18, 46, 94),
        accent_rgb=(212, 160, 36),
        id_prefix="STU",
        header_box=(0.0, 0.0, 1.0, 0.19),
        photo_box=(0.05, 0.24, 0.32, 0.77),
        text_box=(0.35, 0.24, 0.73, 0.80),
        qr_box=(0.75, 0.45, 0.95, 0.82),
        seal_box=(0.77, 0.22, 0.93, 0.42),
        hologram_box=(0.05, 0.81, 0.32, 0.91),
    ),
    "exam_hall": CardTemplate(
        key="exam_hall",
        name="National Exam Hall Pass",
        institution="NATIONAL EXAM BOARD",
        keywords=["EXAM", "BOARD", "CANDIDATE", "ADMIT", "HALL"],
        header_rgb=(122, 26, 36),
        accent_rgb=(220, 175, 55),
        id_prefix="EXM",
        header_box=(0.0, 0.0, 1.0, 0.19),
        photo_box=(0.05, 0.24, 0.32, 0.77),
        text_box=(0.35, 0.24, 0.73, 0.80),
        qr_box=(0.75, 0.45, 0.95, 0.82),
        seal_box=(0.77, 0.22, 0.93, 0.42),
        hologram_box=(0.05, 0.81, 0.32, 0.91),
    ),
    "tech_summit": CardTemplate(
        key="tech_summit",
        name="TechSummit Event Pass",
        institution="TECHSUMMIT 2026",
        keywords=["TECHSUMMIT", "EVENT", "DELEGATE", "SUMMIT", "PASS"],
        header_rgb=(13, 92, 84),
        accent_rgb=(56, 210, 180),
        id_prefix="EVT",
        header_box=(0.0, 0.0, 1.0, 0.19),
        photo_box=(0.05, 0.24, 0.32, 0.77),
        text_box=(0.35, 0.24, 0.73, 0.80),
        qr_box=(0.75, 0.45, 0.95, 0.82),
        seal_box=(0.77, 0.22, 0.93, 0.42),
        hologram_box=(0.05, 0.81, 0.32, 0.91),
    ),
}

