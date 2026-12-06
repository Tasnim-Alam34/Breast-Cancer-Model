# Breast Cancer Classification Using Machine Learning

> **Disclaimer:** This project is strictly an educational machine learning exercise for **CSE303 – Statistics for Data Science**. It is **not** intended for clinical or medical diagnosis.

## Overview

This repository contains a reproducible, leakage-free machine learning workflow for binary classification of breast tumors (**Benign (`B`)** vs. **Malignant (`M`)**) using tabular numerical measurements. The project benchmarks six standard `scikit-learn` classifiers and two hyperparameter-tuned tree models against a simple majority-class baseline (`DummyClassifier`).

## Dataset

* **File:** `breast_cancer.csv`

* **Records:** 569 samples (0 missing values, 0 duplicate rows)

* **Target (`diagnosis`):**

  * **Benign (`B`):** 357 samples (62.7%)

  * **Malignant (`M`):** 212 samples (37.3%) — treated as the **positive class**

* **Input Features (`8` numerical mean measurements):**

  * `radius_mean`, `texture_mean`, `perimeter_mean`, `area_mean`, `smoothness_mean`, `compactness_mean`, `concavity_mean`, `concave points_mean`

* **Excluded Columns:** `id` (record identifier) and any temporary EDA encoding columns.

## Methodology & Leakage Prevention

1. **Exploratory Data Analysis (EDA):** Inspected class balance, feature correlations (computed on a separate DataFrame copy to avoid target leakage), and group separation via boxplots.

2. **Stratified Train/Test Split:** Split the dataset into **80% training (455 samples)** and **20% held-out testing (114 samples)** using `random_state=42` and stratification to preserve class proportions.

3. **Pipeline Preprocessing:** Wrapped `StandardScaler()` inside `scikit-learn` `Pipeline` objects for scale-sensitive models (**Logistic Regression**, **KNN**, **SVM**) so scaling parameters are fitted strictly on training data.

4. **Train-Only Hyperparameter Tuning:** Used 5-fold `StratifiedKFold` `GridSearchCV` (scoring: `roc_auc`) on the training set only to tune **Decision Tree** and **Random Forest**.

5. **Clinical-Style Evaluation:** Evaluated all models once on the held-out test set using **Accuracy**, **Malignant Precision**, **Malignant Recall**, **Malignant F1**, **Specificity**, **ROC-AUC**, and **False Negative / False Positive** counts.

## Held-Out Test Set Results

| Model | Accuracy | Malignant Precision | Malignant Recall | Malignant F1 | Specificity | ROC-AUC | False Positives | False Negatives | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| Majority Class Baseline | 0.632 | 0.000 | 0.000 | 0.000 | 1.000 | 0.500 | 0 | 42 | 
| Logistic Regression | 0.939 | 0.907 | 0.929 | 0.918 | 0.944 | 0.984 | 4 | 3 | 
| KNN (`k=5`) | 0.939 | 0.927 | 0.905 | 0.916 | 0.958 | 0.982 | 3 | 4 | 
| Decision Tree | 0.904 | 0.860 | 0.881 | 0.871 | 0.917 | 0.899 | 6 | 5 | 
| Random Forest | 0.912 | 0.900 | 0.857 | 0.878 | 0.944 | 0.985 | 4 | 6 | 
| Gaussian Naive Bayes | 0.895 | 0.895 | 0.810 | 0.850 | 0.944 | 0.982 | 4 | 8 | 
| **SVM (Best Overall)** | **0.965** | **0.952** | **0.952** | **0.952** | **0.972** | **0.987** | **2** | **2** | 
| Tuned Decision Tree | 0.895 | 0.875 | 0.833 | 0.854 | 0.931 | 0.882 | 5 | 7 | 
| Tuned Random Forest | 0.921 | 0.902 | 0.881 | 0.892 | 0.944 | 0.986 | 4 | 5 | 

### Key Takeaways

* **Baseline vs. ML Models:** The majority-class baseline achieves 63.2% accuracy while missing 100% of malignant cases (`42` False Negatives), demonstrating why accuracy alone is misleading. Every classifier substantially outperforms the baseline.

* **Best Performing Model:** **SVM** achieved the strongest overall performance across every metric (**96.5% Accuracy**, **95.2% Malignant Recall**, **97.2% Specificity**, **0.987 ROC-AUC**) with the fewest False Negatives (`2`).

* **Top Predictive Features:** Both EDA correlations (`|r| = 0.777`) and Tuned Random Forest feature importance (`0.230`) identified `concave points_mean` as the most influential predictor, followed by `perimeter_mean` and `area_mean`.

## Repository Structure

```
├── project_Breast_Cancer_Group_9.ipynb    # Main Jupyter / Google Colab notebook
├── breast_cancer.csv                      # Dataset (569 rows, 8 numerical features)
├── readme.md                              # Project documentation
└── output/                               # Exported 300-DPI PNG charts (generated on run)
    ├── class_distribution.png
    ├── correlation_heatmap.png
    ├── concave_mean_boxplot.png
    ├── model_comparison.png
    ├── confusion_matrices.png
    ├── feature_importance_tuned_decision_tree.png
    └── feature_importance_tuned_random_forest.png

```

## How to Run

### Option 1: Google Colab (Recommended)

1. Open `project_Breast_Cancer_Group_9.ipynb` in [Google Colab](https://colab.research.google.com/).

2. Click **Runtime → Run all**.

3. When prompted in Section 2, upload `breast_cancer.csv`.

### Option 2: Local Environment

1. Clone this repository and navigate to the project folder:

   ```
   git clone https://github.com/Tasnim-Alam34/Breast-Cancer-Model/tree/main
   
   ```

2. Install the required libraries:

   ```
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   
   ```

3. Ensure `breast_cancer.csv` is in the same directory as the notebook, then launch Jupyter:

   ```
   jupyter notebook project_Breast_Cancer_Group_9.ipynb
   
   ```

## Limitations

* **Small Sample Size:** 569 records limits statistical power for detecting small performance differences between top models.

* **Reduced Feature Set:** Uses 8 mean-level measurements rather than the full 30-feature Wisconsin Diagnostic dataset.

* **Educational Scope:** Results are benchmarked on a single static dataset without external clinical validation.

## Team & Course Information

* **Course:** CSE303 – Statistics for Data Science
* **Instructor:** Rafi Hassan Chowdhury
* **East West University**

* **Team Number:** 09

* **Members:**

  * Zebu Chowdhury – 2024-3-60-258

  * Syed Juhayer Shams – 2024-3-60-259

  * Tasnim Alam – 2024-3-60-261
