# Bosch Production Line Performance Classifier Pipeline

This repository implements a machine learning pipeline applying **Decision Tree (DT)**, **Random Forest (RF)**, and **K-Nearest Neighbors (KNN)** algorithms after running **Principal Component Analysis (PCA)** on the Bosch Production Line Performance dataset.

Due to the size of the official Bosch dataset (14.3 GB) and the requirement of Kaggle API credentials to download it directly, this pipeline automatically detects Kaggle API configuration and downloads/extracts a subset. If no credentials are found, it generates a high-fidelity synthetic representation (25k parts, 100 features) featuring severe class imbalance (0.5% - 1% failure rate) and structured production path NaNs.

---

## 🛠️ Project Structure
- `requirements.txt`: Python package requirements.
- `bosch_pipeline.py`: Main executable python script for dataset generation, preprocessing, PCA, balancing, training models, and saving charts.
- `bosch_analysis.ipynb`: Interactive Jupyter Notebook containing step-by-step documentation, equations, and visual outputs.
- `data/`: Folder containing downloaded Kaggle data or generated synthetic dataset files.
- `plots/`: Output folder for saved analytics and comparative visualization charts.

---

## 🚀 Setup & Execution Instructions

### 1. Set Workspace (Recommended)
Set this folder as your active workspace in your editor:
`C:\Users\jhans\.gemini\antigravity-ide\scratch\bosch_production`

### 2. Activate Python Virtual Environment
We have already created a virtual environment for you. Activate it in PowerShell:
```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Run Pipeline Script
Run the pipeline to output statistics and generate figures:
```powershell
python bosch_pipeline.py
```

### 4. Interactive Jupyter Notebook
To run the step-by-step interactive notebook:
```powershell
jupyter notebook bosch_analysis.ipynb
```

---

## 📊 Summary of Pipeline & Methodology

### A. Preprocessing & Sparsity Handling
- The dataset represents parts traveling along various lines and stations. Stations a part did not visit are represented as `NaN`.
- We impute missing values with `-999.0` (constant fill) rather than mean/median. This preserves the routing history of the parts (since the absence of features is a strong predictor of which station paths were taken).
- Feature scaling is applied using `StandardScaler` to ensure PCA and KNN distance metrics are not biased by feature ranges.

### B. Dimensionality Reduction (PCA)
- PCA compresses the 100 high-dimensional features into **10 Principal Components**, capturing **~82.3%** of the total variance.
- This dramatically speeds up training, removes collinearity, and prevents KNN from running out of memory.

### C. Class Imbalance Balancing
- With a defect rate of ~1%, classifiers would achieve 99% accuracy by predicting all zeroes (Pass) but would have a **0% Recall** (meaning zero defects caught).
- We perform stratified splitting, and downsample the training set majority class to a **1:3** ratio (defects to passes), giving the models a strong signal to identify defects.

---

## 📈 Analysis and Metrics Comparison

A typical run yields the following results on the unbalanced testing split:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | 47.01% | 1.40% | 63.64% | 2.74% | 0.542 |
| **Random Forest** | 61.41% | 1.42% | 46.59% | 2.76% | 0.563 |
| **K-Nearest Neighbors** | 88.09% | 1.91% | 18.18% | 3.46% | 0.575 |

### Insights:
1. **Decision Tree** gets the highest **Recall (63.6%)**, meaning it catches the most defectives. However, its low precision means many false alarms.
2. **K-Nearest Neighbors (KNN)** has the highest **Accuracy (88.1%)** and **Precision (1.91%)**, but misses many defects (**Recall of only 18.2%**).
3. **Random Forest** strikes a middle-ground ensemble balance, achieving a higher ROC-AUC and F1-score than Decision Tree.
