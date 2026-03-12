# ============================================================
# SATELLITE DISASTER ALERT PIPELINE
# YOLOv8 (99% mAP) + LLaMA3 via Ollama — 100% Offline
# ============================================================
# SETUP:
#   1. pip install ultralytics requests opencv-python pillow
#   2. ollama serve          (in one terminal)
#   3. python disaster_alert_pipeline.py   (in another terminal)
# ============================================================

import requests
import json
import os
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
from pathlib import Path

# ============================================================
# ✏️  EDIT THESE — match your laptop paths
# ============================================================
YOLO_MODEL_PATH = "disaster_model/weights/best.pt"
OLLAMA_URL      = "http://localhost:11434/api/generate"
OLLAMA_MODEL    = "llama3:latest"
CONFIDENCE      = 0.25
OUTPUT_FOLDER   = "alerts"
# ============================================================

CLASSES = ["Cyclone", "Earthquake", "Flood", "Wildfire"]

def get_severity(conf):
    if conf >= 0.85: return "CRITICAL"
    if conf >= 0.70: return "HIGH"
    if conf >= 0.50: return "MEDIUM"
    return "LOW"

# ============================================================
# STEP 1 — TEST OLLAMA CONNECTION
# ============================================================
def test_connection():
    print("\n🔌 Testing Ollama connection...")
    try:
        r = requests.post(
            OLLAMA_URL,
            json={
                "model"  : OLLAMA_MODEL,
                "prompt" : "reply with only the word: READY",
                "stream" : False,
                "options": {"num_predict": 5}
            },
            timeout=30
        )
        if r.status_code == 200:
            print(f"  ✅ Ollama connected!")
            print(f"  ✅ Model  : {OLLAMA_MODEL}")
            print(f"  ✅ URL    : {OLLAMA_URL}")
            return True
        else:
            print(f"  ❌ HTTP {r.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("  ❌ Ollama not running!")
        print("     Fix: open terminal and run: ollama serve")
        return False
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False

# ============================================================
# STEP 2 — YOLOV8 DETECTION
# ============================================================
def run_yolo(image_path, model):
    print(f"\n🛰️  YOLO detecting: {Path(image_path).name}")
    results    = model.predict(image_path, conf=CONFIDENCE, verbose=False)
    detections = []

    for result in results:
        img_h, img_w = result.orig_shape
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "disaster_type" : model.names[cls_id],
                "confidence"    : round(conf * 100, 1),
                "severity"      : get_severity(conf),
                "bbox"          : {"x1": round(x1), "y1": round(y1),
                                   "x2": round(x2), "y2": round(y2)},
                "center_x_pct"  : round(((x1+x2)/2) / img_w * 100, 1),
                "center_y_pct"  : round(((y1+y2)/2) / img_h * 100, 1),
                "area_pct"      : round(((x2-x1)*(y2-y1)) / (img_w*img_h) * 100, 1),
            })

    detections.sort(key=lambda x: x["confidence"], reverse=True)

    if detections:
        for d in detections:
            print(f"  → {d['disaster_type']:12s} | {d['confidence']}% | Severity: {d['severity']}")
    else:
        print("  → No disasters detected")

    return detections

# ============================================================
# STEP 3 — BUILD LLAMA PROMPT
# ============================================================
def build_prompt(detections, image_path):
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    name = Path(image_path).name

    if not detections:
        det_text = "  No disaster detected. Area appears clear."
    else:
        lines = []
        for i, d in enumerate(detections, 1):
            lines.append(
                f"  Detection {i}:\n"
                f"    Type       : {d['disaster_type']}\n"
                f"    Confidence : {d['confidence']}%\n"
                f"    Severity   : {d['severity']}\n"
                f"    Position   : {d['center_x_pct']}% from left, {d['center_y_pct']}% from top\n"
                f"    Area       : {d['area_pct']}% of visible satellite area"
            )
        det_text = "\n".join(lines)

    return f"""You are an AI disaster response analyst reviewing satellite imagery.
A YOLOv8 model (99% accuracy) has analyzed a satellite image and returned these results.

SATELLITE ANALYSIS REPORT
==========================
Timestamp  : {ts}
Image      : {name}
System     : On-Device AI — YOLOv8 + LLaMA3 (Fully Offline)

YOLOV8 DETECTIONS:
{det_text}

Write a structured emergency alert with these 5 sections.
Be direct, factual, and actionable.

1. SITUATION SUMMARY (2-3 sentences)
2. THREAT LEVEL (CRITICAL/HIGH/MEDIUM/LOW/CLEAR + 1 line reason)
3. IMMEDIATE ACTIONS (exactly 3 bullet points)
4. AFFECTED AREA (scale and scope)
5. NEXT MONITORING STEPS (next 6-24 hours)"""

# ============================================================
# STEP 4 — QUERY LLAMA 3
# ============================================================
def query_llama(prompt):
    print("\n🧠 Querying LLaMA3 (30-90 sec on CPU)...")
    try:
        r = requests.post(
            OLLAMA_URL,
            json={
                "model"  : OLLAMA_MODEL,
                "prompt" : prompt,
                "stream" : False,
                "options": {"temperature": 0.2, "num_predict": 500, "top_p": 0.9}
            },
            timeout=180
        )
        if r.status_code == 200:
            text = r.json().get("response", "").strip()
            print("  ✅ LLaMA3 response received")
            return text
        else:
            return f"LLaMA error: {r.status_code}"
    except requests.exceptions.ConnectionError:
        return "❌ Ollama disconnected. Run: ollama serve"
    except requests.exceptions.Timeout:
        return "❌ LLaMA timed out."

# ============================================================
# STEP 5 — SAVE ANNOTATED IMAGE
# ============================================================
def save_annotated_image(image_path, detections, alert_id):
    img = cv2.imread(image_path)
    if img is None:
        return None

    colors = {
        "Cyclone"    : (255, 165,   0),
        "Earthquake" : (128,   0, 128),
        "Flood"      : (255,   0,   0),
        "Wildfire"   : (  0,   0, 255),
    }

    for d in detections:
        b     = d["bbox"]
        color = colors.get(d["disaster_type"], (0, 255, 0))
        label = f"{d['disaster_type']} {d['confidence']}%"
        cv2.rectangle(img, (b["x1"], b["y1"]), (b["x2"], b["y2"]), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (b["x1"], b["y1"]-th-10), (b["x1"]+tw+6, b["y1"]), color, -1)
        cv2.putText(img, label, (b["x1"]+3, b["y1"]-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    os.makedirs("alerts/images", exist_ok=True)
    out_path = f"alerts/images/{alert_id}.jpg"
    cv2.imwrite(out_path, img)
    print(f"  💾 Annotated image saved: {out_path}")
    return out_path

# ============================================================
# MASTER PIPELINE
# ============================================================
def analyze(image_path):
    print("\n" + "="*60)
    print("  SATELLITE DISASTER DETECTION PIPELINE")
    print("  YOLOv8 (99% mAP) + LLaMA3 — Fully Offline")
    print("="*60)

    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return None
    if not os.path.exists(YOLO_MODEL_PATH):
        print(f"❌ Model not found: {YOLO_MODEL_PATH}")
        print(f"   Update YOLO_MODEL_PATH in the config section")
        return None

    print(f"\n📂 Loading YOLOv8 model...")
    model = YOLO(YOLO_MODEL_PATH)
    print(f"  ✅ Model loaded")

    detections  = run_yolo(image_path, model)
    prompt      = build_prompt(detections, image_path)
    llm_report  = query_llama(prompt)

    alert_id    = f"ALERT_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    alert_level = "CLEAR"
    if detections:
        top_conf    = max(d["confidence"] for d in detections) / 100
        alert_level = get_severity(top_conf)

    alert = {
        "alert_id"        : alert_id,
        "timestamp"       : datetime.now().isoformat(),
        "image_file"      : Path(image_path).name,
        "alert_level"     : alert_level,
        "total_detections": len(detections),
        "detections"      : detections,
        "llm_report"      : llm_report,
        "model_info"      : {
            "yolo_map50" : "99.06%",
            "llm"        : OLLAMA_MODEL,
            "offline"    : True
        }
    }

    ann_path = save_annotated_image(image_path, detections, alert_id)
    if ann_path:
        alert["annotated_image"] = ann_path

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    json_path = f"{OUTPUT_FOLDER}/{alert_id}.json"
    with open(json_path, "w") as f:
        json.dump(alert, f, indent=2)

    print("\n" + "="*60)
    print("  DISASTER ALERT REPORT")
    print("="*60)
    print(f"  Alert ID    : {alert_id}")
    print(f"  Alert Level : {alert_level}")
    print(f"  Detections  : {len(detections)}")
    print(f"  Saved to    : {json_path}")
    print(f"\n{'─'*60}")
    print("  LLaMA3 Analysis:")
    print(f"{'─'*60}")
    print(llm_report)
    print(f"\n{'─'*60}")
    print(f"  Pipeline complete!")
    print("="*60)

    return alert

# ============================================================
# BATCH MODE
# ============================================================
def analyze_batch(folder):
    images = (list(Path(folder).glob("*.jpg")) +
              list(Path(folder).glob("*.png")) +
              list(Path(folder).glob("*.jpeg")))

    if not images:
        print(f"❌ No images found in: {folder}")
        return []

    print(f"\n📁 Batch: {len(images)} images in {folder}")
    results = []
    for i, img in enumerate(images, 1):
        print(f"\n[{i}/{len(images)}]")
        alert = analyze(str(img))
        if alert:
            results.append(alert)

    print("\n" + "="*60)
    print("  BATCH SUMMARY")
    print("="*60)
    levels = [a["alert_level"] for a in results]
    for lv in ["CRITICAL", "HIGH", "MEDIUM", "LOW", "CLEAR"]:
        count = levels.count(lv)
        if count:
            print(f"  {lv:10s}: {'█' * count} ({count})")
    print(f"\n  Total: {len(results)} images processed")
    return results

# ============================================================
# RUN
# ============================================================
if __name__ == "__main__":

    print("="*60)
    print("  SATELLITE DISASTER PIPELINE — STARTUP")
    print("="*60)

    ok = test_connection()
    if not ok:
        print("\n❌ Fix Ollama connection first, then rerun.")
        exit(1)

    # ── Change to your satellite image path ──────────────────
    TEST_IMAGE = "test_satellite.jpg"

    if os.path.exists(TEST_IMAGE):
        alert = analyze(TEST_IMAGE)
    else:
        print(f"\n⚠️  '{TEST_IMAGE}' not found.")
        print("   Rename any satellite image to: test_satellite.jpg")
        print("   OR call: analyze('your_image_path.jpg')")
        print("   OR call: analyze_batch('folder_with_images/')")