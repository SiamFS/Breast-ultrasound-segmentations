# Data files

- `splits.csv`: train, validation and test split, created by `prepare_data.py`
- `published_duplicates.csv`: BUSI images that show the same scan, from Pawlowska et al.,
  *Data in Brief* 48:109247 (2023). The file comes from
  [this repository](https://github.com/C-loud-Nine/Uncertainty-Aware-Multi-Level-Decoder-Interaction)
  (MIT license, Copyright (c) 2026 Abdullah Al Shafi)
- `published_exclusions.csv`: armpit and biopsy needle images that are removed, from tables B3 and B4
  of the same letter. The letter numbers all 780 images together: 1-437 benign, 438-647 malignant,
  648-780 normal. Here they are converted to the file names.
