# GateGuard AI — Fake ID Card Detector

A working prototype for the **Hour Sprint Hackathon**: campus gates, exam halls and event check-ins
scan hundreds of ID cards each morning, and a quick glance at the photo lets forged or edited cards
through. GateGuard takes a **photo or scan of an ID card** and returns a gate decision —
**GENUINE**, **SUSPICIOUS** or **FAKE** — with an itemized list of *why*, plus visual tamper evidence
the guard can eyeball.

Everything runs locally on the machine at the gate. No cloud API, no card images leave the laptop.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:8000>, then drop in an ID photo/scan, use **Webcam Gate Scan**, or click any of
the six built-in test cards. First OCR call loads the recogniser model (a second or two); every scan
after that is roughly **0.5 s**.

```bash
python tests/test_verifier.py       # 6 sample cards + a blank-image sanity case
```

Works on macOS, Linux and Windows. PDFs are not decoded — pass an image (JPG, PNG, WEBP, BMP).

## What the verdict means at the gate

| Verdict | Risk score | Gate action | Meaning |
|---|---|---|---|
| **GENUINE** | 0–24 | Allow entry | All five layers agree; signed QR, printed text and portrait are consistent. |
| **SUSPICIOUS** | 25–54 | Hold for secondary check | Something is off but not conclusive — expired, worn, low quality, or a single tamper warning. Re-scan flat and compare the holder's face. |
| **FAKE** | 55–100 *or any critical finding* | Deny entry & escalate | At least one hard signal: forged/unsigned QR, printed data that disagrees with the signed QR, pasted portrait, editing-software metadata, counterfeit template. |

## The 5 verification layers

1. **Geometry & rectification** — finds the card quad in a tilted desk photo, warps it to CR80
   proportions (85.6 × 54 mm), and flags non-card inputs.
2. **Image forensics** — Error Level Analysis (ELA heatmap), per-tile ELA spikes over text lines,
   8×8 JPEG DCT blockiness mismatch, high-pass noise residual, cut-paste seam gradient and ORB
   copy-move detection. These catch a headshot swapped from another card or text painted over.
3. **Portrait integrity** — OpenCV Haar cascade confirms exactly one frontal face in the portrait
   window and measures sharpness (blurred or reprinted portraits are called out).
4. **Security-element checks** — header banner palette match, official seal ink/detail, iridescent
   hologram foil. Cheap to compute and very hard to fake without the real template.
5. **Cryptographic QR + OCR cross-check** — the QR carries an HMAC-SHA256 signature over
   `id | name | dept | exp | template`. The signature is verified, then every printed field read by
   OCR is compared against the signed payload. A tampered name, ID or expiry date shows up here even
   when the print itself looks perfect.

Metadata (EXIF/PNG `Software`) is inspected as a supporting signal, never as the sole reason for a
verdict.

## Measured results on the bundled samples

| Sample | Expected | Result | Risk | Time |
|---|---|---|---|---|
| `01_genuine_campus_id.png` | GENUINE | **GENUINE** | 0 | ~0.55 s |
| `02_genuine_camera_photo.jpg` (tilted desk photo) | GENUINE | **GENUINE** | 0 | ~0.51 s |
| `03_fake_photo_swap.jpg` | FAKE | **FAKE** | 62 | ~0.48 s |
| `04_fake_text_altered.jpg` | FAKE | **FAKE** | 100 | ~0.69 s |
| `05_fake_forged_qr_template.png` | FAKE | **FAKE** | 100 | ~0.66 s |
| `06_suspicious_expired_degraded.jpg` | SUSPICIOUS | **SUSPICIOUS** | 50 | ~0.67 s |

6 / 6 as expected, plus a blank non-ID image is correctly rejected as SUSPICIOUS/FAKE.
`python sample_generator.py` regenerates the whole set, so the demo never depends on committed files.

## Screenshots

**Verdict screen** — a photo-swap forgery at the gate: risk 62/100, decision **FAKE**, the guard
action, and the itemized reasons (one critical DCT blockiness mismatch in the portrait window).

<img src="docs/screenshots/verdict-fake.png" alt="GateGuard verdict screen: FAKE, 62/100 risk, DENY ENTRY and ESCALATE, with verification reasons" width="900">

**Tamper heatmap** — the same card's Error Level Analysis map. The brighter portrait rectangle is the
pasted headshot, whose compression history does not match the rest of the card.

<img src="docs/screenshots/tamper-ela-heatmap.png" alt="ELA tamper heatmap with the swapped portrait region glowing brighter than the card body" width="900">

Both captured from the running app on `samples/03_fake_photo_swap.jpg`; the other tabs show the
annotated evidence boxes, the noise residual, the decoded QR payload vs. OCR text, and raw metrics.

## Demo script for judges

- **01** — everything passes; watch the all-green reason list.
- **02** — a genuine card photographed at an angle on a desk: shows auto-rectification, and stays
  GENUINE instead of being flagged for perspective.
- **03** — portrait swapped: ELA heatmap lights up the photo box, DCT blockiness mismatch fires.
- **04** — name/ID overwritten: Photoshop EXIF, a text-zone ELA spike, **and** a mismatch between the
  printed values and the signed QR payload.
- **05** — wholly counterfeit: forged QR signature, wrong banner palette, missing seal and hologram.
- **06** — expired pass with a washed-out foil: warnings only, so a human decides.

## Layout

```
app.py                     FastAPI server + verification endpoints
backend/config.py          Card templates, security boxes, HMAC secret, risk thresholds
backend/forensics.py       Rectification, ELA, DCT blockiness, noise, seam, copy-move, metadata
backend/ocr_engine.py      OCR: Windows.Media.Ocr on Windows, RapidOCR (ONNX) elsewhere
backend/verifier.py        Scoring, face check, template checks, QR crypto, OCR cross-check
frontend/index.html        Single-file guard console (verdict, reasons, heatmaps, log)
sample_generator.py        Builds the 6 test cards with real signed QR codes
tests/test_verifier.py     Regression test over the sample catalog
```

API: `POST /api/verify` (multipart `file`, optional `template`), `POST /api/verify-sample/{name}`,
`GET /api/samples`, `GET /api/health`.

## Tuning

Thresholds live in `backend/config.py` (`GENUINE_MAX_RISK`, `SUSPICIOUS_MAX_RISK`) and as per-check
weights in `backend/verifier.py`. For a stricter gate, lower `GENUINE_MAX_RISK`; for fewer false
alarms at a busy door, raise the weights of ambiguous warnings. A new institution is one
`CardTemplate` entry: palette, keyword list, and the six normalized boxes for photo, text, QR, seal and
hologram.

## Honest limitations

- The sample cards and the QR key are **synthetic** — this verifies these templates, not every campus
  card in the world. Pointing it at real cards means one template entry plus the issuer's signing key.
- No liveness or face-match against the person standing at the gate; it checks that the portrait is
  intact and consistent, and prints a face box so the guard can compare.
- A 100 % clean digital recreation of a card by someone who has the signing key would pass. The
  defence is the secret key, so keep it server-side in any real deployment.
- OCR struggles on heavy glare, extreme blur or unusual fonts; it degrades to warnings rather than a
  confident pass.
- Not a legal identity document validator, and it stores nothing: each request is processed in memory.
