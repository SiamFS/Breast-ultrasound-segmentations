# Breast Tumor Detection in Ultrasound Images

[![Live demo](https://img.shields.io/badge/Live_demo-Hugging_Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/SiamFS/breast-ultrasound-segmentation)
[![Model](https://img.shields.io/badge/Model-Hugging_Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/SiamFS/breast-ultrasound-segmentation)
[![Test and deploy](https://github.com/SiamFS/Breast-ultrasound-segmentations/actions/workflows/deploy.yml/badge.svg?branch=main)](https://github.com/SiamFS/Breast-ultrasound-segmentations/actions/workflows/deploy.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-BUSI-14679a)

This project detects breast tumors in ultrasound images with a multi-task U-Net in PyTorch. One model does two tasks:

- **Segmentation:** marks the exact area of the tumor
- **Classification:** classifies the image as normal, benign (harmless) or malignant (suspicious)

**[Try the live demo](https://huggingface.co/spaces/SiamFS/breast-ultrasound-segmentation)** with the sample scans, no installation needed.

[![Gradio demo with a scan, the marked tumor and the class](assets/demo.png)](https://huggingface.co/spaces/SiamFS/breast-ultrasound-segmentation)

> **Research project, not a medical device.** The model was trained on one small public dataset and can miss a malignant tumor. Only a doctor and a biopsy can diagnose cancer.

**Highlights**

- **0.77 lesion Dice, 84% accuracy and 0.95 malignant AUC** on 104 test images
- **No copied scans between training and test.** BUSI contains many copies of the same scan. In the first version of this project, 29 of 78 test images had a copy in the training set. Now all copies stay in the same split.
- **Settings chosen with 5-fold cross-validation**, the test set was kept for the end
- **Wrong images are refused.** In a test, all photos, X-ray, CT, MRI and mammogram images got no result.

[Results](#results) | [Quick start](#quick-start) | [Model](#model) | [Data](#data) | [Unknown images](#unknown-images) | [Automatic tests](#automatic-tests-and-updates) | [Limitations](#limitations) | [Project structure](#project-structure)

## Results

A *lesion* is the medical word for the tumor area that the model marks.

| Metric | Test set | 95% CI | 5-fold cross-validation |
|---|---|---|---|
| Lesion Dice | **0.774** | 0.720 - 0.823 | 0.738 ± 0.020 |
| Lesion IoU | **0.670** | 0.612 - 0.723 | 0.648 ± 0.017 |
| Accuracy | **0.837** | 0.750 - 0.915 | 0.852 ± 0.039 |
| Macro F1 | **0.826** | 0.722 - 0.913 | 0.838 ± 0.047 |
| Malignant recall | **0.893** | 0.724 - 1.000 | 0.799 ± 0.046 |
| Malignant AUC | **0.954** | 0.896 - 0.994 | 0.932 ± 0.023 |

25 of the 28 malignant test images were found. The test set is small, so the confidence intervals are wide. In cross-validation about 1 of 5 malignant images was missed.

**Outlines.** Best, middle and worst result for benign (top) and malignant (bottom) lesions:

![Ground truth mask and predicted mask for six test images](results/test/examples.png)

**Classification.** Confusion matrix and ROC curves of the test set:

<p align="center">
  <img src="results/test/confusion_matrix.png" width="32%" alt="Confusion matrix of the test set">
  <img src="results/test/roc_curves.png" width="66%" alt="ROC and precision-recall curves of the test set">
</p>

<details>
<summary><b>How the metrics are calculated</b></summary>

- **Lesion Dice and IoU** are calculated for each image and only for images with a lesion. An empty mask on a normal image would count as a perfect score and make the average too high.
- **Malignant recall** is the share of malignant images that were found.
- **Training accuracy** is measured on augmented images during training, so it can be lower than the validation accuracy.

</details>

<details>
<summary><b>How the settings were chosen</b></summary>

The score is the mean of lesion Dice and macro F1. A change was only used if the average score was more than 0.01 better and at least 4 of 5 folds improved.

| Setting | Score | Better folds | Used |
|---|---|---|---|
| Normal augmentation, 60 epochs | 0.768 | - | |
| Strong augmentation, 60 epochs | 0.762 | 2 of 5 | No |
| Strong augmentation, 100 epochs | **0.788** | 5 of 5 | **Yes** |
| Random stretch, 60 epochs | 0.774 | 4 of 5 | No |

Normal augmentation was not tested with 100 epochs, so it is not known how much of the gain comes only from the longer training.

</details>

<details>
<summary><b>Training curves</b></summary>

![Training curves of the final model](results/test/training_curves.png)

</details>

## Quick start

**1. Install.** First install [PyTorch](https://pytorch.org/get-started/locally/) for your GPU, then:

```bash
git clone https://github.com/SiamFS/Breast-ultrasound-segmentations.git
cd Breast-ultrasound-segmentations
pip install -r requirements.txt
```

**2. Start the demo.** The trained model is downloaded automatically from [Hugging Face](https://huggingface.co/SiamFS/breast-ultrasound-segmentation).

```bash
python run.py app
```

A scan can be uploaded, pasted with Ctrl+V or loaded from an image link.

### Train the model

Download the [BUSI dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) and extract it into the project folder:

```
Dataset_BUSI_with_GT/
├── benign/
├── malignant/
└── normal/
```

Then create the split and train. This takes about 10 minutes on an RTX 4070. The demo uses the new model afterwards.

```bash
python run.py prepare
python run.py train
```

### All steps

`python run.py` without a name opens a menu with all steps.

| Command | What it does |
|---|---|
| `python run.py prepare` | Resizes the images and creates the split |
| `python run.py cross` | Trains 5 models to compare settings |
| `python run.py train` | Trains the final model |
| `python run.py val` | Evaluates on the validation set and saves all plots |
| `python run.py test` | Evaluates on the test set, creates the results above |
| `python run.py predict --images my_scan.png` | Predicts new images |
| `python run.py app` | Starts the Gradio demo |
| `python run.py check` | Runs the automatic tests |

All settings are simple variables in [`config.py`](config.py). They can also be changed for one run, for example `python run.py train --run_name test --epochs 20`. The Python files have `# %%` cells, so they also run step by step like a notebook in VS Code.

## Model

![U-Net with encoder, bottleneck, decoder and classification head](assets/model.png)

The U-Net has 31.7 million parameters. The decoder creates the mask, and the classification head uses the bottleneck features. Both are trained together.

| Part | Choice |
|---|---|
| Loss | BCE + Dice for the mask, cross-entropy with class weights for the class |
| Optimizer | AdamW with warmup and cosine learning rate |
| Weight averaging | A running average of the weights is validated and saved, because single epochs are noisy on a small dataset |
| Early stopping | Stops after 30 epochs without a better score, the best epoch is saved |
| Speed | bf16 mixed precision with the dataset in GPU memory, about 6 seconds for one epoch on an RTX 4070 |

## Data

BUSI has 780 images. 96 are not used, the other 684 are split like this:

| | Benign | Malignant | Normal | Total |
|---|---|---|---|---|
| Training | 277 | 123 | 67 | **467** |
| Validation | 64 | 32 | 17 | **113** |
| Test | 58 | 28 | 18 | **104** |

- **Duplicates:** many images show the same scan with a different crop, size or brightness. [`duplicates.py`](data/duplicates.py) finds these copies by comparing the images and also uses a published list.
- **Preprocessing:** images are converted to grayscale and resized to 256×256 with padding, so lesions keep their shape. Several masks of one image are combined.
- **Augmentation:** horizontal flip, rotation, zoom, shift, brightness, contrast, blur, low resolution and speckle noise. Images are never flipped vertically, because the skin is always at the top.

<details>
<summary><b>Why 96 images were removed</b></summary>

The lists come from Pawłowska et al. (2023):

- 70 images show the armpit, not the breast
- 7 images show a biopsy needle
- 19 images have a copy with a different class label

The model is weaker on armpit images, so scores on all 780 images would be lower.

</details>

## Unknown images

A classifier always gives one of its classes, also for a photo of a cat. So the demo and `predict.py` check every image first:

1. Broken, blank and very small images are refused. White borders around a scan are removed.
2. The image is compared with the training scans, using the middle layers of the U-Net. If it looks a bit different, only the marked area is shown. If it looks very different, there is no result.
3. If the model is not sure, or the class and the mask disagree, the result is "uncertain".

| Tested images | Refused | Uncertain | Got a class |
|---|---|---|---|
| Photos, text, noise, X-ray, CT, MRI, mammogram, skin | All | 0 | 0 |
| 64 ultrasound images of other organs | 34 | 21 | 9 |
| 113 validation scans | 0 | 45 | 68 (62 correct) |

## Automatic tests and updates

[GitHub Actions](.github/workflows/deploy.yml) runs the tests for every pull request. After a merge into `main`, it also updates the live demo, but only if all tests pass. Nothing is trained there. The tests check:

- **Code:** preprocessing, loss functions, metrics, training loop and demo, with small generated images
- **Data:** no scan is in two splits
- **Model:** the published model gives no wrong class on the sample scans and refuses an image that is not a scan
- **Results:** the numbers in this README belong to the published model, and the validation scores are not below a minimum

A new model is uploaded with `python huggingface/upload_model.py v2`. The demo uses it after `MODEL_VERSION` in `config.py` is changed and merged.

## Limitations

- **Other ultrasound machines:** on 1,875 scans from the BUS-BRA dataset (Brazil), the model still found the tumors (Dice 0.73), but was much worse at separating benign and malignant (AUC 0.70). The demo refuses about 41% of these scans.
- **Small dataset:** the model fits the training images better than new ones. In cross-validation the accuracy was 0.97 on training images and 0.85 on validation images.
- **Normal images:** a tumor was marked on 13 of the 18 normal test images, so a small marked area alone does not mean there is a tumor.
- **No patient IDs in BUSI:** copies of a scan are kept together, but different scans of one patient can still be in different splits.
- **Image size and shape** alone already say something about the class in BUSI. The model may use this instead of the tissue.
- **Masks:** some ground truth masks are incomplete or do not agree between copies of the same scan.

The results can not be compared with the first version (branch [`v1-original`](https://github.com/SiamFS/Breast-ultrasound-segmentations/tree/v1-original)), because its test set had copies of training images.

## Project structure

```
├── run.py                 Menu to start every step
├── config.py              All settings
├── prepare_data.py        Create the split
├── cross_validate.py      Compare settings
├── train.py               Train the final model
├── evaluate.py            Evaluate and save all plots
├── predict.py             Predict new images
├── app.py                 Gradio demo, with app.css and app.js
├── data/                  Preprocessing, duplicates, split, augmentation
├── models/                U-Net and loss functions
├── utils/                 Training loop, metrics, plots, image check
├── results/               Plots and numbers of the final model
├── logs/                  Log files of every run
├── test_images/           Sample images from the test set
├── huggingface/           Files for the live demo and the model upload
└── tests/                 Automatic tests
```

<details>
<summary><b>Files saved by each step</b></summary>

Each training saves its model, `log.csv` and `curves.png` in `runs/<run_name>/`. Each run also saves a short log and a `_verbose` log with all details in `logs/`. Cross-validation saves `folds.png` with the results of all folds.

The evaluation saves these files in `results/val/` or `results/test/`:

| File | What it shows |
|---|---|
| `confusion_matrix.png` | Which classes are mixed up |
| `roc_curves.png` | ROC and precision-recall curves of each class |
| `calibration.png` | If the confidence of the model can be trusted |
| `dice.png` | Dice of each lesion, by class and lesion size |
| `examples.png` | Best, middle and worst outlines |
| `missed_malignant.png` | All malignant lesions with a wrong class |
| `training_curves.png` | Training curves of the model |
| `metrics.json`, `predictions.csv` | All numbers and the result of each image |

</details>

## References

- Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. *Dataset of breast ultrasound images.* Data in Brief 28:104863 (2020).
- Pawłowska A et al. *Letter to the Editor. Re: "Dataset of breast ultrasound images by W. Al-Dhabyani, M. Gomaa, H. Khaled & A. Fahmy".* Data in Brief 48:109247 (2023).
- Gómez-Flores W, Gregorio-Calas MJ, Pereira WCA. *BUS-BRA: A breast ultrasound dataset for assessing computer-aided diagnosis systems.* Medical Physics 51:3110-3123 (2024).
- Ronneberger O, Fischer P, Brox T. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI (2015).
