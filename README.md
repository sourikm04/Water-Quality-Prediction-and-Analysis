# 💧 Water Quality Prediction and Analysis

## 📌 Introduction
This project applies Exploratory Data Analysis (EDA) and supervised Machine Learning to a critical real-world challenge in public health and environmental monitoring. The primary objective is to analyze physicochemical water measurement patterns to identify the key factors that influence drinking water potability. By uncovering these patterns and building predictive classification models, this workflow supports rapid, data-driven water quality screening alongside traditional laboratory testing.

## ❗ Problem Statement
Water treatment facilities and environmental agencies face challenges in quickly assessing drinking water safety because potability depends on complex, non-linear interactions across multiple chemical and physical parameters, compounded by missing sensor readings (`Sulfate`, `pH`, and `Trihalomethanes`) and class imbalance (`60.99%` Non-Potable vs. `39.01%` Potable). This project involves cleaning and preprocessing raw water quality data, handling missing values without data leakage, training multiple classification algorithms, and evaluating model performance to detect potable versus non-potable water samples.

## 📊 Dataset Overview
The dataset (`water_potability.csv`) contains **3,276 water samples** across **9 physicochemical features** and **1 binary target variable**:
* **Features:** `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`
* **Target (`Potability`):** `0` = Non-Potable (Unsafe), `1` = Potable (Safe for drinking)

## ⚙️ Methodology & Workflow
1. **Data Inspection & Cleaning:** Checked shape, data types, duplicate rows (`0`), missing values (`Sulfate`: 23.84%, `ph`: 14.99%, `Trihalomethanes`: 4.95%), and class distribution.
2. **Exploratory Data Analysis (EDA):** Visualized class balance, feature distributions (KDE histograms), outliers (boxplots), and linear correlations (heatmap).
3. **Leakage-Free Preprocessing:** Performed a stratified 80/20 train-test split (`stratify=y`) prior to fitting `scikit-learn` `Pipeline` transformers (`SimpleImputer(strategy='median')` and `StandardScaler`).
4. **Feature Engineering:** Created domain-specific features including `pH_dev_from_neutral`, `Solids_Hardness_Ratio`, and `Disinfection_Byproduct_Risk`.
5. **Model Training & Tuning:** Compared **Logistic Regression**, **Decision Tree**, **Random Forest**, and a **Hyperparameter-Tuned Balanced Random Forest** (`RandomizedSearchCV` with 5-fold Stratified Cross-Validation).
6. **Evaluation & Serialization:** Evaluated models using Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices, inspected feature importances, tested sample water readings, and exported the final pipeline (`water_potability_rf_model.pkl`).

## 📈 Key Results & Observations
* **Top Predictive Features:** `ph` (and deviation from neutral pH 7.0), `Sulfate`, `Hardness`, `Solids`, and `Chloramines` showed the strongest influence in tree-based models.
* **Model Performance:** Tree-based ensemble models significantly outperformed linear models due to non-linear thresholds in water chemistry. Applying `class_weight='balanced'` and hyperparameter tuning improved minority-class (`Potable`) F1-Score and Recall.
* **Limitations & Real-World Disclaimer:** While machine learning provides fast preliminary screening, predictions **cannot replace certified laboratory testing**. Real-world potability requires microbiological assays (*E. coli*, coliform bacteria) and heavy metal screening (lead, arsenic) not captured in physicochemical parameters alone.

## 🗂️ Repository Structure
```text
├── Water_Quality_Prediction.ipynb     # Complete executed Google Colab / Jupyter Notebook
├── water_potability.csv               # Dataset provided for the project
├── water_potability_rf_model.pkl      # Saved trained Random Forest classification pipeline
├── requirements.txt                   # Python dependencies
└── README.md                          # Project documentation
└── Water_Quality_Prediction.ppt       # Project presentation
```

## 🚀 How to Run
1. Clone this repository:
   ```bash
   git clone https://github.com/<your-username>/VOIS-AICTE-Water-Potability-Prediction.git
   cd VOIS-AICTE-Water-Potability-Prediction
   ```
2. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `Water_Quality_Prediction.ipynb` in Jupyter Notebook or Google Colab and run all cells sequentially.
