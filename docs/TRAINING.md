# AgroVision AI — Model Training & Evaluation Guide

## 1. Dataset Acquisition & Preparation
Download curated subsets from **PlantVillage** (CC0) and **PlantDoc** (field-condition leaf imagery):
```bash
python -m ml.dataset.download_dataset
```

Validate image integrity, remove corrupted files, cluster near-duplicates using 64-bit difference hashes (`dHash`), and generate leakage-free stratified **70% Train / 15% Validation / 15% Test** splits:
```bash
python -m ml.dataset.prepare_dataset --max-per-class 450 --max-hamming 4
```

Outputs:
- `ml/dataset/processed/splits_manifest.csv`
- `ml/dataset/processed/dataset_report.json`

---

## 2. Training Baseline & Transfer Learning Models

### A. Baseline CNN (Trained from Scratch)
```bash
python -m ml.training.train --arch baseline_cnn --epochs 8 --batch-size 32 --lr 1e-3
```

### B. Transfer Learning (`MobileNetV3-Large`)
Features progressive backbone unfreezing (`--unfreeze-epoch`), balanced inverse-frequency class weights with label smoothing (`0.05`), `AdamW`, `ReduceLROnPlateau` LR scheduler, gradient clipping, early stopping, and best-checkpoint saving:
```bash
python -m ml.training.train --arch mobilenet_v3_large --epochs 10 --batch-size 32 --lr 3e-4 --unfreeze-epoch 2
```

### C. Hyperparameter Tuning
Compare learning rate, dropout, and weight decay candidates:
```bash
python -m ml.training.tune --arch mobilenet_v3_large --epochs 4
```

---

## 3. Calibration & Evaluation
Evaluate checkpoints on the held-out `test` split, fit **Temperature Scaling** on the `val` split to reduce Expected Calibration Error (ECE), generate confusion matrix heatmaps, and publish `ml/saved_models/model_metadata.json`:
```bash
python -m ml.evaluation.evaluate --checkpoint ml/saved_models/best_baseline_cnn.pt
python -m ml.evaluation.evaluate --checkpoint ml/saved_models/best_mobilenet_v3_large.pt --write-metadata
```
