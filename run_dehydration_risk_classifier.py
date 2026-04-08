#!/usr/bin/env python3
# =========================================================
# Model   12: Dehydration Risk Classifier
# Domain : Health & Medicine
# File   : dehydration_risk_classifier.onnx
# Output : dehydration_score
# =========================================================
# Predicts dehydration risk from fluid intake, activity, and environmental heat exposure.
#
# Input features (shape [1, 5]):
#   [0] fluid_intake_inv               — 1 - litres_per_day/3
#   [1] activity_level                 — Physical activity intensity 0–1
#   [2] heat_exposure                  — Ambient temperature exposure 0–1
#   [3] sweat_rate                     — Estimated sweat rate 0–1
#   [4] age_elderly                    — 1 if age > 65
#
# Score < 0.5 → HYDRATED ✅
# Score ≥ 0.5 → DEHYDRATED 💧
#
# Run : py run_dehydration_risk_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dehydration_risk_classifier.onnx")

print(f"\nLoading dehydration_risk_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "DEHYDRATED 💧" if score >= 0.5 else "HYDRATED ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Dehydration Risk Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Active hiker in heat", "values": [0.7, 0.9, 0.9, 0.9, 0.0], "expected": "DEHYDRATED"},
    {"label": "Office worker well hydrated", "values": [0.1, 0.2, 0.2, 0.1, 0.0], "expected": "HYDRATED"},
    {"label": "Elderly sedentary", "values": [0.5, 0.1, 0.4, 0.2, 1.0], "expected": "DEHYDRATED"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: fluid_intake_inv, activity_level, heat_exposure, sweat_rate, age_elderly\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
