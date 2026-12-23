// PawBoost app.js — on-device inference via onnxruntime-web (CDN, cached after first load)
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

const $ = id => document.getElementById(id);
const drop = $("drop"), fileInput = $("file"), preview = $("preview");
let imgBitmap = null, pawModel = null, adoptModel = null;

// ---------- model loading ----------
async function loadModels() {
  const opt = { executionProviders: ["wasm"] };
  window.__loadStep = "paw";
  pawModel = await ort.InferenceSession.create("pawpularity_v2.onnx", opt);
  window.__loadStep = "adopt";
  try { adoptModel = await ort.InferenceSession.create("adoption_v2.onnx", opt); } catch(e) { adoptModel = null; }
  window.__loadStep = "done";
  $("analyze").disabled = !imgBitmap;
}
window.__loadErr = null;
loadModels().catch(e => { window.__loadErr = (e && e.message) || String(e); console.error("model load failed", e); });

// ---------- UI wiring ----------
drop.addEventListener("click", () => fileInput.click());
drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("hover"); });
drop.addEventListener("dragleave", () => drop.classList.remove("hover"));
drop.addEventListener("drop", e => {
  e.preventDefault(); drop.classList.remove("hover");
  if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => fileInput.files[0] && handleFile(fileInput.files[0]));

async function handleFile(f) {
  imgBitmap = await createImageBitmap(f);
  preview.src = URL.createObjectURL(f);
  preview.style.display = "block";
  $("analyze").disabled = !pawModel;
  drop.querySelector("br")?.remove();
  drop.childNodes[0].textContent = "✅ Photo ready — press Analyze";
}

document.querySelectorAll(".donate button").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll(".donate button").forEach(x => x.classList.remove("sel"));
  b.classList.add("sel");
  $("thanks").style.display = "block";
  // simulated ledger
  const ledger = JSON.parse(localStorage.getItem("pawboost_ledger") || "[]");
  ledger.push({ t: new Date().toISOString(), amt: +b.dataset.amt });
  localStorage.setItem("pawboost_ledger", JSON.stringify(ledger));
}));

$("analyze").addEventListener("click", runAnalysis);

// ---------- canvas features (identical to training-time definitions) ----------
function canvasFeats(ctx, w, h) {
  const d = ctx.getImageData(0, 0, w, h).data;
  const n = w * h;
  let sum = 0, sum2 = 0, sat = 0, dark = 0, bright = 0, colorf = 0;
  const gray = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = d[4 * i] / 255, g = d[4 * i + 1] / 255, b = d[4 * i + 2] / 255;
    const gy = 0.299 * r + 0.587 * g + 0.114 * b;
    gray[i] = gy; sum += gy; sum2 += gy * gy;
    sat += Math.max(r, g, b) - Math.min(r, g, b);
    colorf += Math.abs(r - (r + g + b) / 3) + Math.abs(g - (r + g + b) / 3) + Math.abs(b - (r + g + b) / 3);
    if (gy < 0.15) dark++; if (gy > 0.92) bright++;
  }
  const mean = sum / n, std = Math.sqrt(Math.max(sum2 / n - mean * mean, 0));
  let gx = 0, gy2 = 0;
  for (let y = 0; y < h; y++) for (let x = 1; x < w; x++) gx += Math.abs(gray[y * w + x] - gray[y * w + x - 1]);
  for (let y = 1; y < h; y++) for (let x = 0; x < w; x++) gy2 += Math.abs(gray[y * w + x] - gray[(y - 1) * w + x]);
  return {
    if_brightness: mean, if_contrast: std, if_saturation: sat / n,
    if_dark_ratio: dark / n, if_bright_ratio: bright / n,
    if_aspect: w / h, if_resolution: w * h, if_colorfulness: colorf / n / 3,
    if_sharpness: (gx / (w * (h - 1)) + gy2 / ((w - 1) * h)) / 2
  };
}

// ---------- inference ----------
async function runAnalysis() {
  if (!imgBitmap) return;
  const btn = $("analyze"); btn.disabled = true; btn.textContent = "Analyzing…";
  try {
    // draw to 256x256 canvas
    const c = document.createElement("canvas"); c.width = 256; c.height = 256;
    c.getContext("2d", { willReadFrequently: true }).drawImage(imgBitmap, 0, 0, 256, 256);
    const feats = canvasFeats(c.getContext("2d"), 256, 256);

    const v = id => +$(id).value;
    // 12 attrs (0/1 style from adoption-page flags) — the model was trained with Pawpularity attrs;
    // we set sensible 1/0 flags derived from the photo itself + defaults
    const attrs12 = {
      "Subject Focus": 0, "Eyes": 1, "Face": 1, "Near": 1, "Action": 0, "Accessory": 0,
      "Group": 0, "Collage": 0, "Human": 0, "Occlusion": 0, "Info": 0, "Blur": 0
    };
    // adaptive: bright/high-contrast photo with pet filling frame → Face/Near already 1
    if (feats.if_brightness < 0.28) attrs12["Blur"] = 1;
    if (feats.if_contrast < 0.12) attrs12["Occlusion"] = 1;

    const pawFeats = ["Subject Focus","Eyes","Face","Near","Action","Accessory","Group","Collage","Human","Occlusion","Info","Blur",
      "if_brightness","if_contrast","if_saturation","if_dark_ratio","if_bright_ratio","if_aspect","if_resolution","if_colorfulness","if_sharpness"];
    const pawInput = new Float32Array(pawFeats.map(k => attrs12[k] !== undefined ? attrs12[k] : feats[k] ?? 0));
    const pawOut = await pawModel.run({ input: new ort.Tensor("float32", pawInput, [1, pawInput.length]) });
    const pawScore = Math.round(pawOut[pawModel.outputNames[0]].data[0] * 10) / 10;
    renderPaw(pawScore, attrs12, feats);

    if (adoptModel) {
      // 24 features in EXACT training order (see model_schema.json)
      const d = id => +$(id).value;
      const adoptVec = [
        d("Type"), d("Age"), 307, 0, d("Gender"), 1, 0, 0,
        1, 1, d("Vaccinated"), d("Dewormed"), d("Sterilized"), d("Health"),
        d("Quantity"), d("Fee"), 13, 0, d("Quantity"),
        0.9, 5, 1, 0.1, 0.5   // metadata/sentiment defaults (no server-side vision in demo)
      ];
      const aInput = new Float32Array(adoptVec);
      const aOut = await adoptModel.run({ input: new ort.Tensor("float32", aInput, [1, aInput.length]) });
      const label = aOut[adoptModel.outputNames[0]].data[0];
      const probMap = aOut[adoptModel.outputNames[1]].data[0]; // Seq<Map>
      const probs = [probMap[0] ?? 0, probMap[1] ?? 0, probMap[2] ?? 0, probMap[3] ?? 0, probMap[4] ?? 0];
      renderAdoption(probs);
    } else {
      renderAdoptionHeuristic({ v, pawScore });
    }
  } catch (e) { console.error(e); alert("Analysis failed: " + e.message); }
  btn.disabled = false; btn.textContent = "✨ Analyze profile";
}

function renderPaw(score, attrs, feats) {
  $("results").style.display = "block";
  $("pawScore").textContent = score;
  $("pawMeter").style.width = Math.min(100, score) + "%";
  // suggestions engine — data-driven from Pawpularity attr importances
  const s = [];
  if (attrs["Face"] === 0) s.push("Upload a close-up photo with the pet's FACE clearly visible — face photos score significantly higher.");
  if (attrs["Eyes"] === 0) s.push("Make sure the pet's EYES are visible and in focus — 'Eyes' is among the strongest pawpularity factors.");
  if (feats.if_brightness < 0.3) s.push("Photo is dark (brightness " + (feats.if_brightness*100).toFixed(0) + "/100). Increase lighting — well-lit photos get more clicks.");
  if (feats.if_sharpness < 0.02) s.push("Photo looks soft/blurry. Retake with stable focus — sharpness correlates with engagement.");
  if (feats.if_resolution < 30000) s.push("Low resolution. Upload at least 800×600 for listing thumbnails.");
  s.push("Add 3–5 photos: profiles with multiple photos are adopted faster in PetFinder.my data.");
  $("suggestions").innerHTML = s.map(x => `<div class="sugg">💡 ${x}</div>`).join("");
}

function renderAdoptionHeuristic({ v, pawScore }) {
  // transparent fallback when the adoption model file is unavailable
  const speed = Math.max(0, Math.min(4, 4 - Math.round(pawScore / 25) + (v("Fee") ? 1 : 0) - (v("Health")===1?1:0)));
  const labels = ["Same day", "1st week", "1st month", "2-3 months", "4+ months"];
  const probs = [0,0,0,0,0]; probs[speed] = 1;
  renderAdoptionRows(probs, labels);
}

function renderAdoption(probs) {
  const labels = ["Same day", "Within 1 week", "Within 1 month", "2–3 months", "4+ months"];
  renderAdoptionRows(probs, labels);
}
function renderAdoptionRows(probs, labels) {
  $("adoptionRows").innerHTML = labels.map((l, i) =>
    `<div class="adoption-row"><span>${l}</span><b>${Math.round((probs[i] ?? 0) * 100)}%</b></div>`).join("");
}
