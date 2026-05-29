# Plant Disease CNN

> CNN-based plant disease classification achieving **76.84% test accuracy** on 64×64 leaf images across 38 disease classes.

## Overview

Trains a custom 3-block CNN on the downsampled PlantVillage dataset to classify plant leaf images into 38 healthy/diseased categories. Built with TensorFlow/Keras.

## Results

| Metric | Value |
|---|---|
| Test Accuracy | **76.84%** |
| Epochs | 1 |
| Batch Size | 64 |
| Image Size | 64×64 RGB |
| Classes | 38 |

## Model Architecture

```
Input (64×64×3)
→ Conv2D(32) → MaxPool
→ Conv2D(64) → MaxPool
→ Conv2D(128) → MaxPool
→ Dense(256) → Dropout(0.5)
→ Dense(38, softmax)
```

## Tech Stack

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://tensorflow.org)

`TensorFlow` · `Keras` · `NumPy` · `Matplotlib`

## Dataset

[Downsampled PlantVillage (64×64)](https://github.com/attaullah/downsampled-plant-disease-dataset) — download `plant64.npz` and place it in the project root.

```bash
wget -O plant64.npz https://github.com/attaullah/downsampled-plant-disease-dataset/releases/download/v1/plant64.npz
```

## Repository Structure

```
plant-disease-cnn/
├── plant_disease_cnn.py   # model + training + evaluation
├── requirements.txt
├── results/               # training curves saved here
└── README.md
```

## How to Run

```bash
git clone https://github.com/princehooda9/plant-disease-cnn
cd plant-disease-cnn
pip install -r requirements.txt
wget -O plant64.npz https://github.com/attaullah/downsampled-plant-disease-dataset/releases/download/v1/plant64.npz
python plant_disease_cnn.py
```

## Licence

© 2026 Prince. All rights reserved.  
Publicly visible for portfolio and academic review only.
