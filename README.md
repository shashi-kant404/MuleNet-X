# MuleNet-X 🔍
### AI-Powered Financial Mule Account & Fraud Network Detection

**MLDS Academic Project | IIIT-Raichur | Roll No: AD24B1057**

---

## Project Overview

MuleNet-X is an end-to-end machine learning system that detects
suspicious financial transactions and money mule account networks
using the IBM AML (Anti-Money Laundering) dataset.

**Laundering patterns detected:**
FAN-OUT, CYCLE, GATHER-SCATTER, STACK, BIPARTITE, RANDOM

---

## Results

| Model | PR-AUC | F1 | Precision | Recall |
|-------|--------|----|-----------|--------|
| Logistic Regression | 0.086 | 0.204 | 0.275 | 0.162 |
| Random Forest | 0.315 | 0.369 | 0.332 | 0.415 |
| **XGBoost (Final)** | **0.702** | **0.703** | **0.866** | **0.592** |

- Class imbalance ratio: **1:980**
- Handled via: **class weighting + threshold tuning**
- False alarms on 863,896 test transactions: **148 only**

---

## Project Structure

```
MuleNet-X/
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing_and_Features.ipynb
│   └── 03_ML_Models.ipynb
├── app/
│   └── main.py               ← Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## Dataset

IBM Transactions for Anti-Money Laundering (AML)
- Kaggle: https://kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
- Variant used: **HI-Small**
- Dataset NOT included (500MB+). Download from Kaggle
  and place files inside `data/raw/`

---

## How to Run

**1. Clone the repo**
```bash
git clone https://github.com/shashi-kant404/MuleNet-X.git
cd MuleNet-X
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Download dataset** from Kaggle link above
Place in `data/raw/`

**4. Run notebooks in order**
01_EDA.ipynb
02_Preprocessing_and_Features.ipynb
03_ML_Models.ipynb


**5. Launch dashboard**
```bash
streamlit run app/main.py
```

---

## Key EDA Findings

- ACH payment format → 7.4× average laundering rate
- Laundering amounts → 10× larger than normal (median)
- Laundering peaks → 8am to 6pm business hours
- Class imbalance → 1:980 ratio

## SHAP Top Features

| Rank | Feature | SHAP |
|------|---------|------|
| 1 | Payment Format — ACH | 0.581 |
| 2 | Sender unique receivers | 0.176 |
| 3 | Fan-out ratio | 0.153 |
| 4 | Fan-in ratio | 0.120 |
| 5 | Transaction velocity | 0.090 |

---

## Tech Stack

`Python` `Pandas` `NumPy` `Scikit-learn` `XGBoost`
`SHAP` `Streamlit` `Plotly` `Matplotlib` `Seaborn`