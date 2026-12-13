# Veritas — Deepfake Detection System

**Bonus Day 31** — added after the 30-day plan, picked as the tier-3/hardest idea from a user-supplied
list that wasn't already a duplicate of Days 1–30. Analyzes an image or frame sequence for forensic
signs of AI manipulation — frequency-domain artifacts, block-compression footprints, and temporal
consistency across frames — and reports a confidence score **with the specific signals that fired**,
not just a real/fake label. The adversarial complement to Hallmark (Day 12): Hallmark proves
authenticity via a voluntary signature; Veritas detects manipulation assuming no cooperating signature
at all — a harder, purely forensic problem.

Open: http://127.0.0.1:8400 · API docs: http://127.0.0.1:8400/docs

## What makes it different

| | A typical deepfake detector demo | Veritas |
|---|---|---|
| Verdict | A single opaque real/fake classifier | Three independent forensic signals, each with its own measured score, threshold, and plain-language explanation — the same "multiple independent checks, not one bit" philosophy as Hallmark's C2PA-lite verifier and Canary's AI-BOM grading |
| Test data | A bundled dataset of real (often scraped) photos | Entirely synthetic, procedurally generated — explicitly per the plan card: no bundled real deepfake dataset, and (a stricter bar this project holds itself to) no real photos of real people anywhere, ever |
| Thresholds | Picked by eye | Set from actually measuring both cases across many random seeds (see "What this project found") |
| "Face landmarks" | Assumed | Not attempted — this project doesn't do real face detection, specifically to avoid needing real face photos to demonstrate it; a generic optical-flow feature tracker stands in, honestly labeled as such |

## What you build (per the plan card)

- `veritas/signals/frequency.py` — FFT high-frequency energy ratio, catching GAN/diffusion upsampling
  checkerboard artifacts.
- `veritas/signals/compression.py` — block-DCT coefficient histogram periodicity, catching lossy
  block-compression quantization footprints.
- `veritas/signals/temporal.py` — Shi-Tomasi + Lucas-Kanade feature tracking, catching per-frame
  flicker in content generated independently frame to frame.
- `veritas/synthetic.py` — the built-in, procedurally-generated test data (no dataset, no real photos).
- `veritas/evaluate.py` — the sweep that actually measures each signal's accuracy across many seeds.

## Quickstart

```powershell
start.bat
```
or
```powershell
cd "Veritas-Deepfake-Detection-System"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py
```

## Run the tests

```powershell
python -m pytest -q
```
29 tests covering the synthetic data generators, each signal in isolation (fires on the artifact it's
built for, stays clear on a clean case, scales with artifact strength), the combined analyzer, the
accuracy sweep, and the API (including a real file upload end to end).

## What this project found, including the parts that were less clean than hoped

- **Every threshold was set by actually measuring both cases, not picked by eye** — and the first
  attempt at two of the three signals was wrong. The frequency artifact started with a checkerboard
  period of 4 pixels, which lands almost exactly at this signal's own cutoff frequency and barely
  separated from natural images at all; fixed by using a true single-pixel (Nyquist-frequency)
  checkerboard, which is also the more realistic artifact frequency for real upsampling layers.
- **The "double-JPEG ghost" effect from the forensics literature didn't reproduce reliably with a
  simple implementation** — real double-compression forensics is genuinely more subtle than "measure
  more periodicity," and a naive version of it actually scored *single* compression higher than double
  across every seed tried. Rather than ship a signal that quietly measures the wrong thing, the
  compression signal was honestly re-scoped to detect *whether lossy block compression happened at
  all* (single JPEG round-trip measures ~0.25-0.28 vs. ~0.05 uncompressed — a clean, robust,
  repeatable separation) instead of specifically single-vs-double, which this demo doesn't attempt.
- **The temporal signal needed a better metric, not just a bigger artifact.** The first version
  measured the variance of mean frame-to-frame displacement, which was inconsistent across random
  seeds (sometimes "smooth" scored higher than "jittery") because a single variance number over ~9
  transitions is a noisy estimate. Fixed by fitting each tracked point's own trajectory to a straight
  line over time and measuring the residual — smooth motion fits a line almost exactly; flicker
  doesn't — which separated cleanly (~0.02 vs. ~0.14) across every one of 5 test seeds with zero
  overlap.
- **Measured, not assumed: 100% accuracy (15/15) for all three signals** across independent random
  seeds in the sweep — not just the one example shown in the demo tab.

## Limitations

- **Entirely synthetic test data, including the manipulated cases.** A real GAN/diffusion-generated
  image or a real deepfake video would need to be tested against these signals to know how well they
  actually generalize; this project's measured accuracy is against its own synthetic artifacts, by
  design (no real deepfake dataset, no real photos of anyone).
- **No real face detection, by design** — see above. A production system would need real landmark
  tracking, which needs real face data to validate credibly.
- **Single-vs-double JPEG compression is explicitly not attempted** (see above) — only "was this
  lossily block-compressed at all."
- **Three signals, independently scored and never combined into a single trained classifier.**
  Confidence is a simple fired-fraction, not a calibrated probability — an honest choice given there's
  no labeled real-world data to calibrate against, not a shortcut.
