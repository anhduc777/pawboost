# PawBoost — Turn Pet Photos Into Donations

## The problem
Shelters and individual rescuers on PetFinder.my have little time and no budget for expensive AI tools,
yet profile quality is the single biggest driver of adoption speed and donation appeal. A lonely "Donate"
button rarely converts. PawBoost bridges both: it scores a pet's photo & profile **on the spot**, tells the
rescuer exactly how to boost it, and turns that improved profile into a fundraising page with micro-donations.

## What we built
A **web app** (works on mobile) that runs **100% in the browser**:

1. **Photo analysis** — rescuer uploads a pet photo; the app computes 9 image features on a canvas
   (brightness, contrast, saturation, sharpness, aspect, resolution, colorfulness, dark/bright ratios)
   and runs a LightGBM regressor (ONNX, 1.8 MB) to output a **Pawpularity-style score** with a meter.
2. **Adoption readiness** — profile attributes (type, age, vaccination, sterilization, health, fee)
   feed a 5-class LightGBM classifier (ONNX, 1.1 MB) predicting **AdoptionSpeed** (same-day → 4+ months)
   with per-class probabilities.
3. **Boost tips** — deterministic suggestions derived from model feature importances and photo stats
   ("face not visible → retake close-up", "photo too dark → increase lighting", "add 3–5 photos").
4. **Fund this pet** — simulated micro-donations ($2 kibble / $5 vaccines / $10 vet) recorded in a demo
   ledger. **Who pays**: pet lovers and the adopting family; **money flow**: payment hook (Stripe/PayPal in
   production) → shelter/rescuer payout via PetFinder.my — simulated in this demo for safety.

## Who pays & how money reaches shelters (production design)
- **Micro-donations** at the moment of maximum empathy (right after the "boost tips" are applied),
  with per-pet goal meters; donors see exactly what $2/$5/$10 buys.
- **"Boost my pet" premium** ($2): pins the improved profile to the top of shelter listings for 7 days.
- **Sponsor badges** for brands on high-traffic profiles.
- All hooks are simulated in the demo; production would use PetFinder.my's existing payment rails.

## Data science & validation (Kaggle notebook)
- Data: PetFinder.my official starter datasets (Adoption Prediction 2019 + Pawpularity 2021).
- **AdoptionSpeed model**: LightGBM, 24 features (profile attributes + Google Vision label scores +
  document sentiment), 5-fold stratified CV, **QWK 0.3739**; confusion analysis shows the model is
  conservative on extreme classes — consistent with literature on this dataset.
- **Pawpularity proxy**: LightGBM on 12 pawpularity attributes + 9 browser-computable photo features,
  5-fold RMSE **20.56** (baseline std 20.59). **Honest limitation**: full Pawpularity accuracy needs a
  deep CNN; in this zero-cost deployment we use the tabular model as a *profile-completeness proxy*,
  and its tips (face/eyes/lighting/sharpness) are the part that drives real behavior change.
- Both models exported with onnxmltools and verified with onnxruntime (browser WASM + Python parity).

## Operating cost (the rubric's margin math)
- **Hosting**: GitHub Pages static = **$0/month**.
- **Inference**: on-device WASM = **$0 per 1,000 users** — no API calls, photos never leave the device
  (also a privacy win for donors/rescuers).
- **Storage**: two ONNX files ≈ 2.9 MB total, cached by the browser after first load.
- **Expected funds**: shelter benchmarks suggest 1–3% of profile visitors donate $5 average; a shelter
  with 10,000 monthly profile views ≈ $500–1,500/month raised at **~$0 platform cost**.
- **Abuse safeguards**: rate-limited demo ledger, server-side payment validation + idempotency keys in
  production, donation caps per card per day.

## Demo
- Live app: https://anhduc777.github.io/pawboost/
- Walkthrough video (1:52, silent demo with real model outputs): https://raw.githubusercontent.com/anhduc777/pawboost/main/media/pawboost_demo.mp4
- Screenshots: media/shot1–shot3 in the repo (real on-device inference results)
- Code: https://github.com/anhduc777/pawboost
- Validation notebook: attached under Project Files.
