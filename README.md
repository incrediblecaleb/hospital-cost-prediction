# 🏥 Hospital Cost Prediction

Predict total hospital treatment cost (in GHS) from patient and admission details, using a tuned Ridge Regression model. Deployed with FastAPI + Docker.

**Live Demo:** 👉 [https://hospital-cost-prediction.onrender.com](https://hospital-cost-prediction.onrender.com)  
*Replace this link with your exact Render URL if it's different*

**Docker Hub:** `cay43/hospital-cost-api:latest`

---

## 📊 Model Performance

Dataset: `health_regression_cost.csv` — 2,000 admissions


## 📊 Model Comparison - Test Results

![Boxplot comparing test R² scores across models](cv_r2_boxplot.png)

The boxplot above shows the distribution of test scores across cross-validation folds for each model tested.

- **Ridge, Linear Regression, and Lasso** have the highest and most stable scores, clustered around **R² = 0.93**
- **Random Forest** is lower and more spread out, around **R² = 0.88**, showing it was less consistent on this dataset
- Ridge was chosen as the final model because it had the best balance of high accuracy and low variance.

| Model | Test R² | MAE (GHS) | RMSE (GHS) |
| :--- | :--- | :--- | :--- |
| **Ridge (Final)** | **0.929** | **1,462.84** | **1,834.45** |
| Linear Regression | 0.929 | 1,463.29 | 1,834.80 |
| Lasso | 0.929 | 1,463.04 | 1,834.43 |
| Random Forest | 0.880 | 1,889.47 | 2,383.36 |

- Tuning: `RandomizedSearchCV` — 30 candidates, 5-fold CV
- Best CV R²: `0.925`
- 6-fold CV comparison confirmed linear models beat Random Forest on this dataset.

### What drives cost the most? (Ridge coefficients)

| Feature | Coefficient |
| :--- | :--- |
| BMI | +4,655.96 |
| Length of Stay (days) | +4,086.61 |
| Has Chronic Condition | +1,240.14 |
| Num. Procedures | +974.52 |
| Emergency Admission | +932.43 |
| Age | +754.02 |
| Insurance: NHIS | -620.46 |

> NHIS reduces predicted cost vs. the baseline, while longer stays and higher BMI increase it — which matches real hospital billing.

---

## 🧠 Features Used

- `age`
- `gender` (Label Encoded)
- `bmi`
- `length_of_stay_days`
- `num_procedures`
- `num_medications`
- `has_chronic_condition` (0 / 1)
- `insurance_type` — NHIS / Private / Self-pay (One-Hot, `drop_first=True`)
- `admission_type` — Elective / Emergency / Urgent (One-Hot, `drop_first=True`)

Target: `total_hospital_cost_ghs`

---

## ⚙️ How It Works

1. User fills the web form
2. `app.py` builds a DataFrame from the inputs
3. Categorical features are one-hot encoded (`drop_first=True`)
4. `reindex(columns=feature_columns)` re-aligns columns to the exact training order — this prevents the classic train/serve skew bug with `drop_first`
5. `StandardScaler` scales the features
6. Ridge model predicts cost in GHS

---

## 🚀 Run It

### With Docker (recommended)

```bash
docker pull cay43/hospital-cost-api:latest
docker run -p 8000:8000 cay43/hospital-cost-api:latest
```
Then open: http://localhost:8000

### Locally (without Docker)
```bash
pip install -r requirements.txt
uvicorn app:app --reload
```
Then open: http://localhost:8000
## 📁 Project Structure
```
├── app.py
├── cv_r2_boxplot.png
├── Dockerfile
├── feature_columns.joblib
├── gender_encoder.joblib
├── LICENSE
├── README.md
├── requirements.txt
├── ridge_best_model.joblib
├── scaler.joblib
└── train.py
```

### ⚠️ Disclaimer
This is an educational / estimation tool, not a medical billing system. Predictions are estimates based on historical patterns and should not be used as a final hospital bill.

### 🛠 Tech Stack
Python • scikit-learn • Pandas • FastAPI • Uvicorn • Docker • Render
