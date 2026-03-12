On-Device AI System for Satellite Disaster Detection

Fully offline disaster detection pipeline using YOLOv8 + LLaMA3
No cloud. No internet. No API keys. Runs entirely on-device.

Project Overview
This system simulates an on-board satellite AI that detects
natural disasters from satellite imagery in real-time, generates
intelligent alert reports using a local LLM, and transmits only
compressed alerts instead of raw images — saving 99.9% bandwidth.

Model Performance
 Metric      Score    
 mAP50       99.06% 
 mAP50-95    98.77% 
 Precision   97.86% 
 Recall      95.82% 
 Model Size  6 MB  

Pipeline Architecture
Tech Stack
YOLOv8n — fine-tuned on 4,428 disaster satellite images
LLaMA3 (4.7GB) — running locally via Ollama
Python — OpenCV, PyTorch, Ultralytics
Dataset — Cyclone-Wildfire-Flood-Earthquake Database

 How to Run
```
# 1. Clone repo
git clone https://github.com/gowthambangaru/On-device-satellite-data-analytics-with-local-LLM.git
cd On-device-satellite-data-analytics-with-local-LLM

# 2. Install dependencies
pip install ultralytics requests opencv-python pillow

# 3. Start LLaMA3
ollama serve

# 4. Run pipeline
python disaster_alert_pipeline.py
```

 Training Results
![Training Results](disaster_model/results.png)

Relevance to Space Research
 Simulates **onboard satellite processing** constraints
 Addresses **bandwidth limitation** — key challenge in satellite ops
 Edge AI deployment** — runs on low-power hardware (Jetson Nano ready)
