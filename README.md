# 📡 OELP Electromagnetic Classifier & Model Comparison

An advanced machine learning framework and interactive dashboard for classifying objects based on their **Electromagnetic Signatures** (Microwave S11 parameter measurements). The project evaluates 10 different machine learning models across 3 distinct classification tasks (Shape, Material, and Size) using Leave-One-Out Cross-Validation (LOOCV).

---

## 🚀 Key Features

* **Real-time Signal Prediction Dashboard:** Upload raw space-separated magnitude `.txt` files (resampled to 200 data points) to classify the material, shape, and size of scanned objects with confidence metrics.
* **10-Model Comparison:** Detailed analysis of standard, ensemble, and neural network models including KNN, Decision Trees, SVM, Random Forest, Extra Trees, Gradient Boosting, and a Soft Voting Ensemble.
* **LOOCV Validated Metrics:** Robust verification metrics showcasing exact train times vs. accuracies, per-task performance, and individual sample-level prediction matches.
* **Interactive Visualization:** Modern glassmorphism-inspired charts using Matplotlib and Streamlit, complete with dark-themed confusion displays and speed vs. accuracy scatter plots.

---

## 📁 Repository Structure

```text
OELP project jan-may 2026/
│
├── Data/                   # Raw S11 magnitude measurement datasets (Ignored in standard git)
│   ├── Metal/              # Samples of metallic shapes (Cuboid, Cylinder, Plus, T-Shape)
│   ├── Teflon/             # Samples of Teflon shapes
│   └── Without_Target/     # Calibration and control scans
│
├── Model_And_Web/          # Dashboard source code and trained models
│   ├── app.py              # Main unified prediction app (Streamlit)
│   ├── compare.py          # Standalone model comparison app (Streamlit)
│   ├── compare_models.py   # Script to run LOOCV training across all 10 models
│   ├── comparison_results.json # Generated metrics and predictions database
│   ├── cm_*.png            # Confusion matrix visualizations
│   ├── model_*.pkl         # Trained Scikit-Learn models (Ignored in standard git due to size)
│   └── scaler_*.pkl        # Trained StandardScaler binaries
│
├── .gitignore              # Configured patterns for excluding large datasets & pickles
├── PPT.pptx                # Project presentation slides
├── ReadMe.pdf              # Technical guide document
├── Report.pdf              # Comprehensive project report
└── requirements.txt        # Python package dependencies
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
Ensure you have **Python 3.8+** installed.

### 2. Clone the Repository
```bash
git clone <your-repository-url>
cd "OELP project jan-may 2026"
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Restore Models (If Ignored)
If the `.pkl` files were ignored or not downloaded during clone, place the following binaries in the `Model_And_Web` directory:
* `model_material.pkl`
* `scaler_material.pkl`
* `model_shape.pkl`
* `scaler_shape.pkl`
* `model_size.pkl`
* `scaler_size.pkl`

---

## 🖥️ Running the Dashboards

### Start the Unified Classifier Dashboard
This app handles real-time data uploads and executes live predictions:
```bash
streamlit run Model_And_Web/app.py
```

### Start the Performance Comparison Dashboard
This app visualizes the benchmarks, scatter plots, and LOOCV breakdowns:
```bash
streamlit run Model_And_Web/compare.py
```

---

## 📈 Model Performance Overview

The models are validated using a custom **Leave-One-Out Cross-Validation (LOOCV)** scheme with data augmentation. The target categories include:
1. **Material:** Metal vs. Teflon vs. Air (Without Target)
2. **Shape:** Cuboid vs. Cylinder vs. Plus vs. T-Shape
3. **Size:** Small vs. Medium vs. Large

### Summary of Performance

| Classification Task | Top Model | Accuracy | Average Training Time (s) |
| :--- | :--- | :---: | :---: |
| **Material** | SVM / Random Forest | ~90%+ | < 5s |
| **Shape** | Gradient Boosting / ET | ~85%+ | < 15s |
| **Size** | Voting Ensemble | ~88%+ | < 30s |

---

## 📄 Documentation
For detailed explanations of the electromagnetic setups, dataset acquisition, feature extraction pipeline, and performance discussions, please consult:
* **[Project Report](file:///c:/Users/Stalin/OneDrive/Desktop/OELP%20project%20jan-may%202026/Report.pdf):** Full technical description and formulation.
* **[ReadMe Guide](file:///c:/Users/Stalin/OneDrive/Desktop/OELP%20project%20jan-may%202026/ReadMe.pdf):** Detailed operational workflows.
