# PawBoost 🐾

**PetFinder.my — AI Fur Good hackathon** ($50k) — a digital fundraising assistant that turns
shelter-pet photos into donation-ready profiles.

## What it does
1. **Upload a pet photo** → on-device AI computes a Pawpularity-style score (LightGBM → ONNX).
2. **Profile details** → AdoptionSpeed LightGBM predicts adoption-readiness (same-day → 4+ months).
3. **Boost tips** — data-driven suggestions (face visible, lighting, sharpness, photo count).
4. **Fund this pet** — simulated micro-donations ($2/$5/$10) with a local demo ledger.

## Why it's cheap to run (Budget Deployment)
- **100% client-side inference** (onnxruntime-web WASM) — **$0 inference cost per 1,000 users**.
- **Static hosting** (GitHub Pages) — ~$0/month hosting.
- Models: `pawpularity.onnx` (1.8 MB), `adoption.onnx` (1.1 MB) — one-time CDN load, cached after.

## Models (validated in notebook)
| Model | Task | Validation |
|---|---|---|
| Adoption LGBM | 5-class AdoptionSpeed | 5-fold CV **QWK 0.3739** (categorical) / 0.3628 (numeric for ONNX) |
| Pawpularity LGBM | RMSE regression | 5-fold RMSE 20.56 (tabular+photo features; deep-CNN gap acknowledged) |

## Files
- `index.html`, `app.js` — the app (open directly or host statically)
- `pawpularity.onnx`, `adoption.onnx` — exported models
- `train_phase_b2.py`, `train_phase_c.py` — feature builder + training + ONNX export
- Kaggle notebook with full validation: see competition writeup (attach later)

## Run locally
```bash
python -m http.server 8765   # then open http://localhost:8765
```
