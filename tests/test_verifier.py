"""Automated calibration & verification test suite for GateGuard Fake ID Detector."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.verifier import verify_id_card
from sample_generator import SAMPLE_CATALOG, SAMPLES_DIR, generate_all_samples


class TestFakeIdVerifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        generate_all_samples()

    def test_sample_catalog_verdicts(self):
        for item in SAMPLE_CATALOG:
            path = SAMPLES_DIR / item["filename"]
            self.assertTrue(path.exists(), f"Missing sample {path}")
            raw_bytes = path.read_bytes()
            bgr = cv2.imread(str(path))
            report = verify_id_card(raw_bytes, bgr, template_key="auto")
            non_pass = [f"[{r.severity}] {r.title}" for r in report.reasons if r.severity != "pass"]
            print(
                f"\n[{item['filename']}]\n"
                f"  expected={item['expected']} got={report.verdict} risk={report.risk_score} "
                f"conf={report.confidence}% ms={report.processing_ms}\n"
                f"  metrics={report.metrics}\n"
                f"  flags={non_pass}"
            )
            self.assertEqual(
                report.verdict,
                item["expected"],
                f"{item['filename']} expected {item['expected']}, got {report.verdict} "
                f"(risk={report.risk_score}, flags={non_pass})",
            )

    def test_non_id_blank_image_flagged(self):
        blank = np.full((600, 600, 3), 240, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", blank)
        self.assertTrue(ok)
        report = verify_id_card(buf.tobytes(), blank, template_key="auto")
        self.assertIn(report.verdict, ("SUSPICIOUS", "FAKE"))
        self.assertGreater(report.risk_score, 24)


if __name__ == "__main__":
    unittest.main(verbosity=2)

