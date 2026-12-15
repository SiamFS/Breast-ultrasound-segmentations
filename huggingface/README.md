---
title: Breast Ultrasound Segmentation
emoji: 🩺
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12.12"
app_file: app.py
pinned: false
short_description: Outline and classify lesions in breast ultrasound images
models:
  - SiamFS/breast-ultrasound-segmentation
---

# Breast Ultrasound Segmentation

Upload one breast ultrasound image. The demo outlines the lesion and estimates if it looks normal, benign or malignant.

**This is a research project, not a medical device.** It can miss a malignant lesion. Do not use it for diagnosis, and do not upload images that identify a patient.

Code, results and limitations: [GitHub](https://github.com/SiamFS/Breast-ultrasound-segmentations)
