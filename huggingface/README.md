---
title: Breast Tumor Detection in Ultrasound
emoji: 🩺
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12.12"
app_file: app.py
pinned: false
short_description: Detect and classify breast tumors in ultrasound images
models:
  - SiamFS/breast-ultrasound-segmentation
---

# Breast Tumor Detection in Ultrasound Images

Upload an ultrasound image to detect a tumor. The model marks the tumor and classifies the image as normal, benign or malignant.

**This is a research project, not a medical device.** It can miss a malignant tumor. Do not use it for diagnosis, and do not upload images that identify a patient.

Code, results and limitations: [GitHub](https://github.com/SiamFS/Breast-ultrasound-segmentations)
