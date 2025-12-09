# UrbanSound-DeepLearningClassifier

Project for the course **Machine Learning 2** @ University of Porto (BSc in Artificial Intelligence and Data Science).

The goal of this project is to build and compare deep learning models for **urban sound classification** on the **UrbanSound8K** dataset, exploring both fully-connected neural networks (MLP) and convolutional neural networks (CNN) over different audio representations.

---

## 1. Project intent

- Classify short audio clips (\~4 s) from the **UrbanSound8K** dataset into **10 everyday urban sound classes** (e.g. air conditioner, dog bark, siren, street music).
- Study how different **feature representations** (log-mel spectrograms, MFCC-based features, fixed-length statistical vectors) and **architectures** (MLP vs. CNN, single-branch vs. dual-branch) impact performance.
- Evaluate the models with **stratified 10-fold cross-validation**, focusing on metrics that are robust to class imbalance: **accuracy**, **F1-macro** and **balanced accuracy**.

The work is implemented mainly in the notebooks `CNN.ipynb` and `MLP.ipynb`.

---

## 2. Dataset: UrbanSound8K

- 8,732 audio clips (\~4 seconds each), mono, 44.1 kHz originally.
- 10 classes of urban sounds: `air_conditioner`, `car_horn`, `children_playing`, `dog_bark`, `drilling`, `engine_idling`, `gun_shot`, `jackhammer`, `siren`, `street_music`.
- Already organized into **10 folds**, which are used to build stratified train/validation/test splits.

In the notebooks, all clips are resampled and padded/trimmed to **mono, 22.05 kHz, 4 seconds**, to ensure a fixed-length input for the neural networks.

---

## 3. Approaches

### 3.1 Feature extraction

Two main families of features are used:

1. **Time–frequency matrices** (for CNNs)
   - **Log-mel spectrograms** (`128 × T`).
   - **MFCC + Δ + ΔΔ** (`120 × T`, 40 MFCC + 40 deltas + 40 deltadeltas).
   - Stored as `.npy` arrays to be used directly by 2D CNNs.

2. **Fixed-length statistical vectors** (for MLPs)
   - Derived from the MFCC sequences (120 coefficients over time).
   - For each coefficient, compute **mean** and **standard deviation** → `120 × 2 = 240` dimensions.
   - Add 4 global descriptors (spectral centroid, bandwidth, rolloff, zero-crossing rate).
   - Final vector: **244-D per audio clip**, standardized with `StandardScaler` before feeding MLPs.

### 3.2 Models

#### MLP family (`MLP.ipynb`)

- Input: 244-D fixed vector per clip.
- Several versions were explored (v1, v2, v3, v4, v2 + oversampling), varying:
  - Hidden layer sizes (e.g. 512 → 128),
  - Batch Normalization and Dropout (regularization),
  - L2 weight decay,
  - Class balancing via oversampling.
- Training with **Adam**, early stopping and learning-rate scheduling, evaluated with **10-fold cross-validation**.

#### CNN family (`CNN.ipynb`)

- Inputs:
  - Log-mel spectrograms (baseline: `cnn_logmel_v1`).
  - MFCC-based spectrograms (baseline: `cnn_mfcc_v1`).
  - Dual-branch models combining both inputs.
- Architectures:
  - 2D convolutions + pooling over time/frequency.
  - Flatten/GAP (Global Average Pooling) and dense layers.
  - Regularization via dropout and batch normalization.
- Several dual-branch configurations were tested; the best one is named **`dual_gap_high`**, which uses global average pooling in each branch and relatively strong dropout.

---

## 4. Results (summary)

All results below are **averaged over the 10 official folds** (when applicable) and evaluated on held-out test splits.

### 4.1 MLP models (fixed 244-D features)

Key variants and their mean performance:

| Model                          | Accuracy Test | F1-macro | Balanced Accuracy |
| ------------------------------ | ------------- | -------- | ----------------- |
| `mlp_v1`                       | 0.5463 ± 0.0199 | –      | –                 |
| `mlp_v2`                       | **0.5871 ± 0.0264** | **0.5873 ± 0.0202** | **0.5932 ± 0.0210** |
| `mlp_v3`                       | 0.5790 ± 0.0242 | 0.5785 ± 0.0246 | 0.5908 ± 0.0244 |
| `mlp_v4`                       | 0.5811 ± 0.0258 | 0.5813 ± 0.0209 | 0.5850 ± 0.0201 |
| `mlp_v2_oversampling`          | 0.5853 ± 0.0246 | 0.5853 ± 0.0241 | **0.5978 ± 0.0233** |

- **Best overall MLP** in terms of accuracy and F1-macro is **`mlp_v2`** (≈ 58.7% accuracy, F1-macro ≈ 0.59).
- The **oversampled version** (`mlp_v2_oversampling`) achieves slightly higher **balanced accuracy**, indicating better treatment of minority classes at a very similar overall accuracy.

### 4.2 CNN models (time–frequency inputs)

Single-branch baselines:

| Model             | Test Accuracy | F1-macro | Balanced Accuracy |
| ----------------- | ------------- | -------- | ----------------- |
| `cnn_logmel_v1`   | 0.4555        | 0.3834   | 0.4286            |
| `cnn_mfcc_v1`     | 0.5602        | 0.5219   | 0.5258            |

Naive dual-branch baseline (early fusion of log-mel + MFCC):

| Model             | Test Accuracy | F1-macro | Balanced Accuracy |
| ----------------- | ------------- | -------- | ----------------- |
| `cnn_multi_v1`    | 0.0792        | 0.0535   | 0.0693            |

Improved dual-branch architecture (`dual_gap_high`):

| Model           | Test Accuracy | F1-macro | Balanced Accuracy |
| --------------- | ------------- | -------- | ----------------- |
| `dual_gap_high` | **0.7937**    | **0.8081** | **0.8098**      |

This final dual-branch CNN substantially outperforms all MLP and single-branch CNN baselines, showing the benefit of combining complementary representations (log-mel + MFCC) with an appropriate architecture and regularization.

---

## 5. How to run locally

### 5.1. Requirements

- Python 3.11 (or compatible 3.10+)
- `conda` / Miniconda **or** another virtual environment manager
- UrbanSound8K dataset downloaded from the official source

### 5.2. Clone the repository

```bash
git clone https://github.com/GuilhermeKotchergenko/UrbanSound-DeepLearningClassifier.git
cd UrbanSound-DeepLearningClassifier
```

### 5.3. Create and activate the environment (example with conda)

```bash
conda create -n mlwin python=3.11
conda activate mlwin
pip install -r requirements.txt
```

If you prefer another name for the environment, just replace `mlwin`.

### 5.4. Prepare the dataset

1. Download **UrbanSound8K**.
2. Place the extracted folder so that the structure is:

```text
UrbanSound-DeepLearningClassifier/
  dataset/
    UrbanSound8K/
      audio/
      metadata/
      ...
```

The notebooks assume the dataset path `dataset/UrbanSound8K/`.

### 5.5. Run the notebooks

You can run the experiments directly from `CNN.ipynb` and `MLP.ipynb` using Jupyter, VS Code, or another notebook environment:

```bash
jupyter notebook
```

Then open `CNN.ipynb` or `MLP.ipynb` in the browser and execute the cells in order.
