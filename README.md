# Comparative Analysis of Imputation Methods for Missing Financial Data in the Annual Survey of Industries (ASI)

**BSc (Hons) in Data Science and Business Analytics — Group Project (Year 3, 2025)**  
General Sir John Kotelawala Defence University  
Group 04 | Supervised by Dr. Chitraka Wickramarachchi & Dr. Priyadarshana Dharmawardana (DCS)

---

## Overview

The Annual Survey of Industries (ASI) conducted by the Department of Census and Statistics (DCS) of Sri Lanka is a key source of establishment-level manufacturing data. However, the dataset contains severe missing values in financial variables due to non-response, reporting errors, and confidentiality concerns.

This project evaluates and compares multiple imputation techniques for handling missing financial data in the ASI 2020 dataset, and delivers an automated imputation system designed for institutional deployment at DCS.

---

## Key Finding

**MICE with XGBoost** consistently outperformed all other methods, achieving R² scores of up to **0.9994** across all tested variables and sectors. Traditional methods (Mean, Hot Deck) failed completely with negative R² values, confirming their unsuitability for skewed industrial financial data.

| Method | Performance |
|---|---|
| MICE (XGBoost) | ✅ R² 0.72 – 0.9994 — Best across all cases |
| XGBoost standalone | ✅ R² 0.59 – 0.9888 — Strong |
| Random Forest | ✅ R² 0.59 – 0.9839 — Strong |
| KNN | ⚠️ R² 0.27 – 0.78 — Moderate, variable |
| Mean Imputation | ❌ Negative R² — Fails |
| Hot Deck | ❌ Negative R² — Fails |
| GAN-based | ❌ Unstable on small samples |

---

## Repository Structure

```
ASI-Imputation-Project/
│
├── 01_EDA/
│   └── ASI_EDA_and_Exploration.ipynb       # Dataset exploration, ISIC filtering, missingness analysis
│
├── 02_Model_Comparison/
│   ├── Tea_Sector_10791/
│   │   ├── Q17_Products_Value_Tea.ipynb             # Products value moved out — Tea
│   │   ├── Q20_RawMaterial_Tea.ipynb                # Raw material purchases — Tea
│   │   ├── Q20_PackingMaterial_Tea.ipynb            # Packing material purchases — Tea
│   │   └── Q17_FinishedGoods_Tea_Discontinued.ipynb # Finished goods stock (discontinued — insufficient data)
│   │
│   └── Apparel_Sector_14101/
│       ├── Q17_Products_Value_Apparel.ipynb         # Products value moved out — Apparel
│       └── Q20_RawMaterial_Apparel.ipynb            # Raw material purchases — Apparel
│
├── 03_Automated_System/
│   ├── imputation_engine.py        # Core MICE-XGBoost imputation logic (importable module)
│   ├── app.py                      # Streamlit web application UI
│   ├── Automated_System_Demo.ipynb # Notebook demo of the automated system
│   └── requirements.txt            # Python dependencies
│
├── data/
│   └── README.md                   # ⚠️ Data not included — see confidentiality notice below
│
├── .gitignore
└── README.md
```

---

## Methodology

1. **Data Preprocessing** — Placeholder values (`' - '`) and domain-specific zeros in financial columns replaced with NaN; numeric coercion applied.
2. **Stratification** — Dataset filtered to manufacturing sector (Sector = 2) then to specific ISIC 5-digit subsectors.
3. **Feature Selection** — Combined scoring of correlation strength + predictor completeness; top 5 predictors selected per target variable.
4. **Imputation Methods Compared** — Mean, Hot Deck, KNN, EM, Regression, Random Forest, XGBoost, MICE (XGBoost), GAN.
5. **Evaluation** — Artificial missingness masking with RMSE, MAE, R² metrics.
6. **Automated System** — MICE-XGBoost pipeline with safe-fail validation checks (minimum row threshold, maximum missingness threshold).

---

## Sectors Analyzed

| Sector | ISIC Code | Role |
|---|---|---|
| Tea Manufacturing | 10791 | Primary analysis |
| Apparel Manufacturing | 14101 | Validation / generalizability check |

---

## Automated System — Quick Start

The automated system takes an ASI dataset, an ISIC code, and a target column as input and runs the full MICE-XGBoost pipeline.

### Run as a Streamlit web app

```bash
cd 03_Automated_System
pip install -r requirements.txt
streamlit run app.py
```

### Run programmatically

```python
from imputation_engine import run_automated_system_user_input

df_result = run_automated_system_user_input(
    file_path="data/ASI2020_MicroData_named.csv",
    isic_5d_code=10791,                              # Tea manufacturing
    target_col=" Q17_total_products_value_moved_out_establishment_2019"
)
```

The system will automatically:
- Clean and standardize missing values
- Filter to the specified sector and ISIC code
- Validate row count and missingness thresholds (safe-fail if criteria not met)
- Remove all-NaN and zero-variance predictors
- Apply Z-score normalization
- Run MICE with XGBoost estimator
- Inverse-transform back to original scale
- Output the imputed dataset as a CSV with an `IMPUTED_MASK` column flagging imputed rows

---

## Dependencies

```
pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn, scipy, statsmodels, streamlit, openpyxl
```

Install all with:
```bash
pip install -r 03_Automated_System/requirements.txt
```

---

## ⚠️ Data Confidentiality Notice

> **The dataset is not included in this repository and cannot be shared publicly.**

The dataset used in this project is the **ASI 2020 Microdata** collected by the **Department of Census and Statistics (DCS) of Sri Lanka**. It contains establishment-level financial records of manufacturing companies and is classified as **confidential microdata** under DCS data governance policies. Redistributing or publishing it without explicit DCS authorization is not permitted.

Access to the data was granted to our research group specifically for this academic project under the supervision of Dr. Priyadarshana Dharmawardana (Deputy Director, DCS).

**If you wish to replicate this study**, you can request access to the ASI microdata directly from the DCS:
- Website: [https://www.statistics.gov.lk](https://www.statistics.gov.lk)
- Department of Census and Statistics, No. 306/71, Polduwa Road, Battaramulla, Sri Lanka

Once access is granted, place the file in the `data/` folder as `ASI2020_MicroData_named.csv` and the code will work as-is.

---

## Authors

- K.D. Lokuge (D-DBA-23-0002)
- D.T. Navoda (D-DBA-23-0010)
- A.W.I. Wijerathne (D-DBA-23-0016)
- H.A.H.D. Wijayarathna (D-DBA-23-0030)

**Supervisors:** Dr. Chitraka Wickramarachchi · Dr. Priyadarshana Dharmawardana (DCS)
