# AgroVision AI — Model Evaluation & Calibration Report

Evaluated on the held-out **Test Split (`553` images)** across 11 crop/disease classes (PlantVillage + PlantDoc), with **Temperature Scaling** fitted on the **Validation Split (`543` images)**.

---

## 1. Model Comparison Summary

| Metric | BaselineCNN (From Scratch) | MobileNetV3-Large (Transfer Learning) |
|---|---:|---:|
| **Test Accuracy** | `62.21%` (`0.6221`) | **`92.95%` (`0.9295`)** |
| **Macro Precision** | `0.6372` | **`0.9322`** |
| **Macro Recall** | `0.6415` | **`0.9331`** |
| **Macro F1-Score** | `0.6126` | **`0.9321`** |
| **Weighted F1-Score** | `0.6195` | **`0.9296`** |
| **Macro OvR ROC-AUC** | `0.9346` | **`0.9964`** |
| **Fitted Temperature (`T`)** | `0.8252` | `0.6298` |
| **ECE Before Calibration** | `0.0941` | `0.0792` |
| **ECE After Calibration** | `0.0417` | **`0.0264`** |

**Selection Decision**: `MobileNetV3-Large` (`best_mobilenet_v3_large.pt`) outperforms `BaselineCNN` by **+30.74 percentage points** in test accuracy and achieves `0.9964` macro ROC-AUC with `0.0264` calibrated ECE, making it the active production model.

---

## 2. Per-Class Performance (`MobileNetV3-Large`)

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `Tomato___Bacterial_spot` | `0.9434` | `0.9434` | `0.9434` | 53 |
| `Tomato___Early_blight` | `0.8679` | `0.8679` | `0.8679` | 53 |
| `Tomato___Late_blight` | `0.9231` | `0.9057` | `0.9143` | 53 |
| `Tomato___Leaf_Mold` | `0.9592` | `0.8868` | `0.9216` | 53 |
| `Tomato___Septoria_leaf_spot` | `0.8909` | `0.9245` | `0.9074` | 53 |
| `Tomato___healthy` | `0.9800` | `0.9245` | `0.9515` | 53 |
| `Potato___Early_blight` | `0.9608` | `0.9245` | `0.9423` | 53 |
| `Potato___Late_blight` | `0.9808` | `0.9623` | `0.9714` | 53 |
| `Potato___healthy` | `0.9583` | `1.0000` | `0.9787` | 23 |
| `Pepper_bell___Bacterial_spot` | `0.8947` | `0.9623` | `0.9273` | 53 |
| `Pepper_bell___healthy` | `0.8947` | `0.9623` | `0.9273` | 53 |

---

## 3. Confusion Matrix Artifacts
- MobileNetV3-Large heatmap: [confusion_matrix_mobilenet_v3_large.png](../ml/saved_models/confusion_matrix_mobilenet_v3_large.png)
- BaselineCNN heatmap: [confusion_matrix_baseline_cnn.png](../ml/saved_models/confusion_matrix_baseline_cnn.png)
- Full JSON metrics: [evaluation_mobilenet_v3_large.json](../ml/saved_models/evaluation_mobilenet_v3_large.json)

---

## 4. Two-Stage Out-of-Distribution (OOD) & Leaf Pre-Filter Guardrails
`ml/inference/predictor.py` applies a multi-stage rejection pipeline before returning a diagnosis:
1. **Visual Quality Gate**: Rejects blank/uniform (`std < 8`), severely dark (`mean < 18`), overexposed (`mean > 245`), or blurry (`Laplacian variance < 18`) frames.
2. **Stage-1 Leaf Pre-Filter** ([leaf_detector.py](../ml/inference/leaf_detector.py)): Extracts dominant botanical foliage contours (or runs trained `MobileNetV3-Small` binary detector when present), crops away distracting margin clutter, and rejects non-foliage inputs (`< 5%` coherent foliage).
3. **Stage-2 Feature-Space Energy + Mahalanobis OOD Gate** ([ood_detector.py](../ml/inference/ood_detector.py)): Fitted on the `2,556` training embeddings and calibrated on `543` validation embeddings against `240` OOD samples (`200` unseen Apple/Corn/Grape/Peach leaves + `40` synthetic non-leaf textures) in [ood_benchmark.json](../ml/saved_models/ood_benchmark.json):
   - **Energy Score AUROC**: `0.8869`
   - **Mahalanobis Distance AUROC**: `0.9329`
   - **Combined Z-Normalized OOD AUROC**: **`0.9546`** (`p95` combined threshold `1.6977` catches `67.92%` of OOD samples at `5.24%` ID FPR).
4. **Calibrated Confidence & Entropy Gate**: Rejects predictions with `max_prob < 0.55` or normalized Shannon entropy `> 0.65` (with 4-view Test-Time Augmentation enabled by default).

---

## 5. ONNX & TorchScript Export Parity
Exported via `ml/evaluation/export_onnx.py` from `best_mobilenet_v3_large.pt`:
- **TorchScript** (`best_mobilenet_v3_large.torchscript.pt`): max absolute diff `0.00e+00`
- **ONNX** (`best_mobilenet_v3_large.onnx`, verified with `onnxruntime`): max absolute diff `3.10e-06`
