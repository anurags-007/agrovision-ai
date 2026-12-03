# AgroVision AI — Dataset Documentation

## 1. Data Sources & Licensing
AgroVision AI combines two publicly available agricultural leaf datasets across **11 canonical classes** covering **Tomato**, **Potato**, and **Bell Pepper**:

1. **PlantVillage Dataset** (`spMohanty/PlantVillage-Dataset`, `raw/color/`)
   - **License**: Public Domain / CC0 (`1.0 Universal`).
   - **Characteristics**: High-clarity RGB leaf images captured on uniform neutral backgrounds under controlled lighting.
2. **PlantDoc Dataset** (`pratikkayal/PlantDoc-Dataset`)
   - **License**: Creative Commons Attribution 4.0 (CC BY 4.0) / academic research dataset (Singh et al., CODS-COMAD 2020).
   - **Characteristics**: Real-world web-curated field leaf photographs featuring natural backgrounds, varied lighting, occlusion, and multi-leaf context.

---

## 2. Dataset Preparation & Leakage Prevention
Implemented in `ml/dataset/prepare_dataset.py` and `ml/preprocessing/image_utils.py`:
1. **Integrity Verification**: Every image is verified with `PIL.Image.verify()`, EXIF-transposed, converted to RGB, and checked for minimum dimensions (`>= 64x64`).
2. **Near-Duplicate Grouping (Anti-Leakage)**: Computes a 64-bit difference hash (`dHash`) for every valid image and clusters near-duplicates (`Hamming distance <= 4`) within each class using Union-Find. Splits are assigned at the **duplicate-group level** so near-duplicate variants never appear across Train/Validation/Test splits.
   - Multi-image duplicate groups clustered together: **12**
   - Split overlap check: **Verified zero leakage** (`leakage_verified_zero_overlap: true`).
   - Corrupted images removed: **0**
3. **Stratified Splitting**: **2,556 Training (70.0%) / 543 Validation (14.9%) / 553 Testing (15.1%)** — **3,652 total curated images**.
4. **Preprocessing & Augmentation**:
   - Deterministic evaluation/inference: Resize to `224x224`, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
   - Training-only augmentation: `RandomResizedCrop(224, scale=(0.75, 1.0))`, horizontal & vertical flips, random rotation (`±25°`), and `ColorJitter` (brightness/contrast/saturation/hue).

---

## 3. Class & Source Distribution (`dataset_version: 1.0.0`)

| Canonical Class | Crop | Condition | PlantVillage | PlantDoc | Total | Train | Val | Test |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Tomato___Bacterial_spot` | Tomato | Bacterial Spot | 315 | 35 | 350 | 245 | 52 | 53 |
| `Tomato___Early_blight` | Tomato | Early Blight | 315 | 35 | 350 | 245 | 52 | 53 |
| `Tomato___Late_blight` | Tomato | Late Blight | 315 | 35 | 350 | 245 | 52 | 53 |
| `Tomato___Leaf_Mold` | Tomato | Leaf Mold | 315 | 35 | 350 | 245 | 52 | 53 |
| `Tomato___Septoria_leaf_spot` | Tomato | Septoria Leaf Spot | 315 | 35 | 350 | 245 | 52 | 53 |
| `Tomato___healthy` | Tomato | Healthy | 315 | 35 | 350 | 245 | 52 | 53 |
| `Potato___Early_blight` | Potato | Early Blight | 316 | 34 | 350 | 245 | 52 | 53 |
| `Potato___Late_blight` | Potato | Late Blight | 315 | 35 | 350 | 245 | 52 | 53 |
| `Potato___healthy` | Potato | Healthy | 152 | 0 | 152 | 106 | 23 | 23 |
| `Pepper_bell___Bacterial_spot` | Bell Pepper | Bacterial Spot | 316 | 34 | 350 | 245 | 52 | 53 |
| `Pepper_bell___healthy` | Bell Pepper | Healthy | 316 | 34 | 350 | 245 | 52 | 53 |
| **Total** | — | — | **3,309** | **343** | **3,652** | **2,556** | **543** | **553** |

---

## 4. Known Limitations
- **Lab-to-Field Domain Ratio**: Approximately 90.6% of samples originate from PlantVillage (uniform backgrounds) and 9.4% from PlantDoc (uncontrolled field conditions). Severe field clutter, multiple overlapping leaves, or extreme glare can lower confidence and trigger the unknown-image rejection gate.
- **Minority Class (`Potato___healthy`)**: Contains 152 total available samples in PlantVillage and no separate healthy potato folder in PlantDoc; mitigated during training via inverse-frequency class weights in `CrossEntropyLoss`.
- **Single-Label Classification**: Assumes one primary visible disease per leaf image; mixed co-infections are surfaced via top-3 probability distribution rather than multi-label outputs.
