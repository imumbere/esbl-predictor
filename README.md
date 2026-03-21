# ESBL-PE Clinical Risk Predictor 🏥

A machine learning-based clinical decision support tool designed to predict the risk of **Extended-Spectrum Beta-Lactamase-producing Enterobacteriaceae (ESBL-PE)** colonization or infection in oncology patients.

## 📌 Project Overview
This tool was developed to assist clinicians in identifying high-risk patients who may require enhanced infection control or empirical antibiotic adjustment. The model prioritizes **Sensitivity (Recall)** to ensure that potential ESBL+ cases are not missed in a clinical setting.

## 📊 Model Performance
The current deployment uses a **Refined LASSO (Logistic Regression)** model, optimized for a class imbalance of 17.9% prevalence.

* **AUC-ROC:** 0.688
* **Target Sensitivity (Recall):** ~62%
* **Optimization Strategy:** F1-Score (balancing Precision and Recall)
* **Clinical Weighting:** 4.5x penalty for False Negatives to improve patient safety.

## 🧪 Validated Predictors (Table 2)
The model utilizes 10 statistically significant variables selected via LASSO regularization:
1.  **Cancer Classification & Stage** (Primary tumor type and progression)
2.  **Recent Chemotherapy** (Last 90 days)
3.  **Indwelling Devices** (Catheters/Stents in the last 12 months)
4.  **Antibiotic History** (Last 3 months)
5.  **Comorbidities:** Anemia, Chronic Kidney Disease, Diabetes, Heart Disease.
6.  **Prolonged Hospitalization:** Stays exceeding 3 weeks.

## 🚀 Deployment Instructions
The application is built with **Python (Flask)** and deployed via **Render**.

### Local Setup
1. Clone the repository:
   ```bash
   git clone [https://github.com/imumbere/esbl-predictor.git](https://github.com/imumbere/esbl-predictor.git)
