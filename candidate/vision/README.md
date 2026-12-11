# PROJECT ATLAS — Level 3 Vision Pipeline

High-FPS plain-English object segmentation and localization pipeline (`candidate/vision/`).

## Setup
```bash
pip install -r candidate/vision/requirements.txt
cp candidate/vision/.env.example candidate/vision/.env
# Fill in VISION_API_URL, VISION_API_KEY, and VISION_MODEL (or set as env vars)