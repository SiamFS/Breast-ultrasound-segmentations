---
library_name: pytorch
pipeline_tag: image-segmentation
tags:
  - medical
  - ultrasound
  - breast
  - unet
  - multi-task
---

# Breast Tumor Detection in Ultrasound Images

A multi-task U-Net (31.7 million parameters) for grayscale breast ultrasound images of 256×256 pixels. It marks the tumor (lesion) and classifies the image as normal, benign or malignant.

**This is a research model, not a medical device.** It can miss a malignant tumor and must not be used for diagnosis.

## Results

Test set of 104 images from the BUSI dataset. Copies of the same scan are never in both training and test.

| Metric | Test set |
|---|---|
| Lesion Dice | 0.774 |
| Lesion IoU | 0.670 |
| Accuracy | 0.837 |
| Macro F1 | 0.826 |
| Malignant recall | 0.893 |
| Malignant AUC | 0.954 |

## How to use it

```bash
git clone https://github.com/SiamFS/Breast-ultrasound-segmentations.git
cd Breast-ultrasound-segmentations
pip install -r requirements.txt
python run.py predict --images my_scan.png
```

The model is downloaded automatically.

## Limitations

- Trained on one small dataset with 467 images. On scans from other ultrasound machines (BUS-BRA dataset) it still finds tumors (Dice 0.73), but separates benign and malignant much worse (AUC 0.70).
- It only works for breast ultrasound, not for mammograms, CT or MRI.

Code, training and all results: [GitHub](https://github.com/SiamFS/Breast-ultrasound-segmentations)

Data: Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. *Dataset of breast ultrasound images.* Data in Brief 28:104863 (2020).
