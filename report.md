# E-Commerce Customer Churn Prediction & Retention Strategy Report

## 1. Executive Summary

Customer acquisition in e-commerce is substantially more expensive than retaining existing buyers, yet churn risk is heavily concentrated in early customer lifecycles and post-complaint experiences. Using a real-world e-commerce customer dataset (`5,630` raw records; `5,073` unique customer profiles after deduplication), this project delivers an end-to-end, leakage-free churn prediction pipeline covering data auditing, statistical exploratory data analysis (EDA), domain feature engineering, class imbalance benchmarking, hyperparameter tuning, SHAP explainability, and targeted retention recommendations.

**Key Findings & Outcomes:**
- **Preventing Evaluation Leakage:** Auditing uncovered **557 exact duplicate customer profiles** (ID-shifted copies of existing records). Removing them prior to train/test splitting prevented cross-split leakage and ensured honest generalization metrics (`16.58%` churn rate across `4,058` train and `1,015` test customers).
- **Best Performing Model:** **Tuned LightGBM** achieved a held-out test **ROC-AUC of 0.9928** and **PR-AUC of 0.9765** (`F1 = 0.9258` at threshold `0.50`; `Precision = 90.23%`, `Recall = 93.45%`, `F1 = 0.9181` at the CV-optimized threshold `0.355`, identifying `157` of `168` test churners with only `17` false alarms).
- **Primary Churn Drivers:** Short **Tenure** (customers in months `0–1` churn at **51.3%** vs. **0.0%** at `25+` months), unresolved **Complaints** (**31.31%** churn vs. **10.77%** without complaints; **52.4%** among `Mobile Phone` buyers with complaints), **OrdersPerTenureMonth**, **MaritalStatus = Single** (**26.72%** churn), lower **CashbackAmount**, longer **WarehouseToHome** distance, and **CityTier = 3**.
- **Campaign Targeting Efficiency:** Using the tuned LightGBM risk scores, the **top 10% risk decile (D1)** yields a **100.0% actual churn rate**, and targeting the **top 20% highest-risk customers (D1–D2)** captures **95.83%** of all churners.

---

## 2. Dataset Overview & Data Cleaning

### 2.1 Raw Dataset Profile
- **Source:** `data/raw_ecommerce_churn.xlsx` (sheet `E Comm`, `5,630` rows × `20` columns, accompanied by a `Data Dict` sheet).
- **Target Variable:** `Churn` (`1` = Churned, `0` = Retained), with `948` churned (`16.84%`) and `4,682` retained (`83.16%`) in the raw file.
- **Missing Values:** Seven numerical columns contained ~`4.1%–5.7%` missing values (`Tenure`: 264, `WarehouseToHome`: 251, `HourSpendOnApp`: 255, `OrderAmountHikeFromlastYear`: 265, `CouponUsed`: 256, `OrderCount`: 258, `DaySinceLastOrder`: 307).

### 2.2 Data Cleaning Steps (`src/data_cleaning.py`)
1. **Schema Standardization:** Renamed misspelled `PreferedOrderCat` to `PreferredOrderCat` and stripped whitespace across string columns.
2. **Categorical Label Consolidation:** Merged synonymous category labels that fragmented counts:
   - `PreferredLoginDevice`: `'Phone'` → `'Mobile Phone'`
   - `PreferredPaymentMode`: `'COD'` → `'Cash on Delivery'`, `'CC'` → `'Credit Card'`
   - `PreferredOrderCat`: `'Mobile'` → `'Mobile Phone'`
3. **Deduplication (Critical Leakage Control):** Ignoring `CustomerID`, **557 rows** were exact feature-and-target duplicates (e.g., ID-shifted copies offset by 1,470 IDs). Removing them yielded **`5,073` unique customer profiles** (`841` churned = `16.58%`, `4,232` retained = `83.42%`).
4. **Leakage-Free Imputation & Outlier Capping (`src/feature_engineering.py`):**
   - Extreme values (e.g., `WarehouseToHome` up to `127`, `Tenure` up to `61`, `DaySinceLastOrder` up to `46`, `NumberOfAddress` up to `22`) were clipped at each feature's **99.5th percentile learned strictly on the training split**.
   - Binary missingness flags (`{col}_is_missing`) were added **before** median imputation using training medians.

---

## 3. Exploratory Data Analysis & Statistical Findings

![Churn Distribution and Informative Missingness](visualizations/01_churn_distribution_and_missingness.png)

### 3.1 Informative Missingness (MNAR / MAR Signal)
Chi-square tests proved that missingness itself carries strong predictive signal rather than occurring completely at random:

| Feature | Missing Count (%) | Churn Rate (Missing) | Churn Rate (Present) | Chi-Square $p$-value |
|---|---:|---:|---:|---:|
| `WarehouseToHome` | 221 (4.36%) | **32.13%** | 15.87% | $3.77 \times 10^{-10}$ |
| `Tenure` | 231 (4.55%) | **29.44%** | 15.96% | $1.23 \times 10^{-7}$ |
| `CouponUsed` | 210 (4.14%) | **2.38%** | 17.19% | $2.77 \times 10^{-8}$ |
| `OrderAmountHikeFromlastYear` | 252 (4.97%) | **5.56%** | 17.15% | $2.14 \times 10^{-6}$ |
| `OrderCount` | 243 (4.79%) | **6.58%** | 17.08% | $2.61 \times 10^{-5}$ |

Retaining missingness indicator flags preserved this signal for downstream models.

### 3.2 Numerical Feature Hypothesis Tests (Mann–Whitney U)

![Numerical Distributions by Churn](visualizations/02_numerical_distributions_by_churn.png)

| Feature | Retained Mean (Median) | Churned Mean (Median) | Pearson $r$ | Mann–Whitney $p$-value |
|---|---:|---:|---:|---:|
| `Tenure` | 11.50 (10.0) | **3.47 (1.0)** | -0.3424 | $3.80 \times 10^{-168}$ |
| `DaySinceLastOrder` | 4.83 (4.0) | **3.33 (2.0)** | -0.1518 | $3.19 \times 10^{-34}$ |
| `CashbackAmount` | 180.80 (166.32) | **161.78 (151.00)** | -0.1432 | $3.92 \times 10^{-29}$ |
| `NumberOfDeviceRegistered` | 3.63 (4.0) | 3.96 (4.0) | +0.1168 | $4.62 \times 10^{-15}$ |
| `SatisfactionScore` | 2.97 (3.0) | 3.34 (3.0) | +0.1009 | $9.98 \times 10^{-13}$ |
| `CityTier` | 1.62 (1.0) | 1.86 (1.0) | +0.0981 | $3.46 \times 10^{-12}$ |
| `WarehouseToHome` | 15.27 (13.0) | 16.99 (15.0) | +0.0730 | $5.52 \times 10^{-8}$ |

**Important Behavioral Nuance:** Churned users show a *shorter* median `DaySinceLastOrder` (`2.0` vs. `4.0` days) because most churn occurs in the first month (`Tenure` median = `1.0` month) immediately following an unsatisfactory early order. Additionally, `SatisfactionScore` exhibits a mild positive correlation with churn in this dataset (`23.05%` churn at score `5` vs. `11.51%` at score `1`), indicating that raw survey scores alone are unreliable without behavioral context such as `Complain` and `Tenure`.

### 3.3 Categorical & Binary Associations (Chi-Square & Cramér's V)

![Categorical Churn Rates](visualizations/03_categorical_churn_rates.png)

| Feature | Chi-Square ($\chi^2$) | $p$-value | Cramér's V | Highest-Risk Group (Rate) | Lowest-Risk Group (Rate) |
|---|---:|---:|---:|---|---|
| `Complain` | 312.28 | $6.95 \times 10^{-70}$ | **0.2477** | Raised Complaint `1` (**31.31%**) | No Complaint `0` (10.77%) |
| `PreferredOrderCat` | 229.06 | $2.10 \times 10^{-48}$ | **0.2107** | Mobile Phone (**26.31%**) | Grocery (4.37%) |
| `MaritalStatus` | 171.68 | $5.25 \times 10^{-38}$ | **0.1829** | Single (**26.72%**) | Married (11.30%) |
| `PreferredPaymentMode` | 51.96 | $1.41 \times 10^{-10}$ | 0.0972 | Cash on Delivery (**25.38%**) | Credit Card (14.16%) |
| `CityTier` | 48.86 | $2.46 \times 10^{-11}$ | 0.0961 | Tier 3 (**21.93%**) | Tier 1 (13.98%) |
| `PreferredLoginDevice` | 12.85 | $3.38 \times 10^{-4}$ | 0.0483 | Computer (19.56%) | Mobile Phone (15.38%) |

![Correlation Heatmap](visualizations/04_correlation_heatmap.png)

---

## 4. Feature Engineering, Selection & Class Imbalance Handling

### 4.1 Feature Engineering & Selection Ablation
After adding `7` missingness flags, `9` domain features (`IsNewCustomer`, `CashbackPerOrder`, `CouponUsageRatio`, `OrdersPerTenureMonth`, `AppHoursPerDevice`, `RecencyToTenureRatio`, `DissatisfactionRiskIndex`, `HighDistanceAndComplain`, `AddressPerDevice`), and one-hot encoding nominal variables, the feature space contained **44 features**.

A consensus ranking (normalized Mutual Information + L1 Logistic Regression coefficients + Random Forest importance) was evaluated via 5-fold Stratified CV:

| Feature Set | # Features | Logistic Regression CV ROC-AUC (F1) | LightGBM CV ROC-AUC (F1) |
|---|---:|---:|---:|
| `Top_15` | 15 | 0.8830 (0.5778) | 0.9591 (0.8310) |
| `Top_22` | 22 | 0.9037 (0.6206) | 0.9777 (0.8777) |
| `Top_28` | 28 | **0.9050 (0.6205)** | 0.9808 (**0.8835**) |
| `All_44` | 44 | 0.9044 (0.6108) | **0.9839** (0.8778) |

Because LightGBM achieved its highest CV ROC-AUC (`0.9839`) on the full `44` engineered features (with tree regularization handling weaker one-hot levels cleanly), all `44` features were retained for final modeling.

### 4.2 Class Imbalance Strategy Comparison (5-Fold CV)

![Imbalance Strategy Comparison](visualizations/05_imbalance_strategy_comparison.png)

To address the `5:1` (`83.42%` vs. `16.58%`) class imbalance without leakage, `None`, `Class_Weight`, and `SMOTE` (applied strictly inside each CV training fold via `imblearn.pipeline.Pipeline`) were benchmarked:

| Model | Strategy | CV ROC-AUC | CV PR-AUC | CV F1 | CV Precision | CV Recall |
|---|---|---:|---:|---:|---:|---:|
| LogisticRegression | None | **0.9047** | **0.7448** | **0.6446** | **0.7539** | 0.5632 |
| LogisticRegression | Class_Weight | 0.9044 | 0.7371 | 0.6108 | 0.4871 | **0.8188** |
| LogisticRegression | SMOTE | 0.9012 | 0.7299 | 0.6074 | 0.4878 | 0.8054 |
| RandomForest | None | 0.9764 | **0.9172** | **0.8256** | 0.8994 | 0.7638 |
| RandomForest | Class_Weight | **0.9776** | 0.9159 | 0.8234 | **0.9032** | 0.7578 |
| RandomForest | SMOTE | 0.9750 | 0.9059 | 0.8249 | 0.8545 | **0.7979** |
| LightGBM | None | 0.9835 | 0.9501 | 0.8812 | **0.9266** | 0.8411 |
| LightGBM | Class_Weight | 0.9837 | **0.9510** | 0.8819 | 0.8908 | **0.8738** |
| LightGBM | SMOTE | **0.9849** | 0.9501 | **0.8829** | 0.9170 | 0.8514 |

**Takeaway:** `Class_Weight` improved minority-class recall markedly for linear and boosted models (e.g., LightGBM recall rose from `0.8411` to `0.8738`, LR recall from `0.5632` to `0.8188`) without synthetic interpolation artifacts, so `class_weight` / `scale_pos_weight` was included in the hyperparameter search space alongside `None`.

---

## 5. Model Comparison, Tuning & Evaluation

### 5.1 Baseline Model Benchmark (6 Model Families, Held-Out Test Set `n = 1,015`)

![Baseline ROC and PR Curves](visualizations/06_baseline_roc_pr_curves.png)

| Model | CV ROC-AUC | CV F1 | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC | Test Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM** | 0.9803 | **0.8776** | 0.9029 | **0.9405** | 0.9213 | **0.9943** | **0.9814** | 0.9734 |
| **Extra Trees** | **0.9862** | 0.8516 | **0.9803** | 0.8869 | **0.9313** | 0.9931 | 0.9758 | **0.9783** |
| **XGBoost** | 0.9747 | 0.8520 | 0.8220 | 0.9345 | 0.8747 | 0.9887 | 0.9616 | 0.9557 |
| **Random Forest** | 0.9784 | 0.8173 | 0.9655 | 0.8333 | 0.8946 | 0.9872 | 0.9596 | 0.9675 |
| **SVM (RBF)** | 0.9331 | 0.7044 | 0.7895 | 0.7143 | 0.7500 | 0.9485 | 0.8040 | 0.9212 |
| **Logistic Regression** | 0.9044 | 0.6108 | 0.4651 | 0.8333 | 0.5970 | 0.8892 | 0.7078 | 0.8138 |

Tree ensembles and gradient boosters substantially outperformed linear (`ROC-AUC = 0.8892`) and kernel (`0.9485`) models, confirming strong non-linear feature interactions (e.g., `Tenure` × `Complain` × `PreferredOrderCat`).

### 5.2 Tuned Models & Decision Threshold Optimization

Four representative models (`LightGBM`, `XGBoost`, `Random Forest`, `Logistic Regression`) were tuned with `RandomizedSearchCV` (`5`-fold Stratified CV optimizing `roc_auc`), followed by out-of-fold CV F1 threshold optimization:

![Tuned ROC and PR Curves](visualizations/07_tuned_roc_pr_curves.png)

| Tuned Model | CV ROC-AUC | Opt. CV Threshold | Prec (@0.50) | Rec (@0.50) | F1 (@0.50) | Prec (@Opt) | Rec (@Opt) | F1 (@Opt) | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM (Tuned)** | **0.9823** | 0.355 | 0.9231 | **0.9286** | **0.9258** | 0.9023 | **0.9345** | **0.9181** | **0.9928** | **0.9765** |
| **XGBoost (Tuned)** | 0.9794 | 0.475 | 0.9494 | 0.8929 | 0.9202 | **0.9434** | 0.8929 | 0.9174 | 0.9924 | 0.9752 |
| **Random Forest (Tuned)** | 0.9781 | 0.375 | **0.9655** | 0.8333 | 0.8946 | 0.8793 | 0.9107 | 0.8947 | 0.9879 | 0.9596 |
| **Logistic Regression (Tuned)** | 0.9054 | 0.335 | 0.7015 | 0.5595 | 0.6225 | 0.6051 | 0.7024 | 0.6501 | 0.8892 | 0.7201 |

**Best Tuned Hyperparameters (`LightGBM (Tuned)`):** `n_estimators=600`, `learning_rate=0.1`, `num_leaves=15`, `min_child_samples=10`, `subsample=0.85`, `colsample_bytree=0.85`, `reg_alpha=0.1`, `scale_pos_weight=5.03`.

### 5.3 Confusion Matrices (Test Set, `n = 1,015`: `847` Retained, `168` Churned)

![Confusion Matrices](visualizations/08_confusion_matrices_tuned_models.png)

| Tuned Model (at CV-Optimal Threshold) | True Neg (TN) | False Pos (FP) | False Neg (FN) | True Pos (TP) |
|---|---:|---:|---:|---:|
| **LightGBM (Tuned, `t=0.355`)** | 830 | 17 | **11** | **157** |
| **XGBoost (Tuned, `t=0.475`)** | **838** | **9** | 18 | 150 |
| **Random Forest (Tuned, `t=0.375`)** | 826 | 21 | 15 | 153 |
| **Logistic Regression (Tuned, `t=0.335`)** | 770 | 77 | 50 | 118 |

- **LightGBM (Tuned)** offers the highest churn recall (`157 / 168 = 93.45%`) while maintaining `90.23%` precision (`17` false positives), making it ideal when missing a churner is costlier than a targeted retention voucher.
- **XGBoost (Tuned)** minimizes false alarms (`9` FP, `94.34%` precision) while still catching `89.29%` (`150 / 168`) of churners, ideal for high-cost retention offers (e.g., VIP concierge outreach).

---

## 6. Churn Drivers & Business Risk Segmentation

![Feature Importance and Selection](visualizations/09_feature_importance_and_selection.png)
![SHAP Summary](visualizations/10_shap_summary_drivers.png)

### 6.1 Top Churn Drivers (SHAP & Permutation Importance)
Across both SHAP (`TreeExplainer` on `LightGBM (Tuned)`) and test-set Permutation Importance (ROC-AUC drop), the top predictive drivers are:
1. **`Tenure`** (Mean `|SHAP| = 1.538`, Permutation ROC-AUC drop `= 0.1795`): Dominating early-tenure churn risk.
2. **`Complain`** (Mean `|SHAP| = 0.946`, Permutation drop `= 0.0347`): Immediate post-complaint attrition trigger.
3. **`OrdersPerTenureMonth`** (Mean `|SHAP| = 0.692`, engineered): High short-term order bursts on brand-new accounts (`Tenure = 0–1m`) signal transactional/promo-hunting behavior that churns rapidly.
4. **`AddressPerDevice`** (Mean `|SHAP| = 0.557`, engineered) & **`NumberOfAddress`** (Permutation drop `= 0.0237`): Multi-address accounts show elevated churn risk when paired with delivery friction.
5. **`MaritalStatus_Single`** (Mean `|SHAP| = 0.535`): Single shoppers churn at `26.72%` vs. `11.30%` for married shoppers.
6. **`CashbackAmount`** (Mean `|SHAP| = 0.533`) & **`CashbackPerOrder`** (Mean `|SHAP| = 0.332`): Lower cashback yields consistently push SHAP values toward churn.
7. **`WarehouseToHome`** (Mean `|SHAP| = 0.500`) & **`CityTier`** (Mean `|SHAP| = 0.465`): Longer delivery distances and Tier-3 locations amplify fulfillment dissatisfaction.

### 6.2 Risk Segments & Decile Lift

![Risk Segments and Decile Lift](visualizations/11_risk_segments_and_decile_lift.png)

- **Onboarding Cliff (`0–1` Months):** Customers with `0–1` month tenure churn at **51.3%** (`n = 1,076`), plummeting to **8.2%** at `2–3` months (`n = 328`), **5.7%** at `7–12` months (`n = 1,184`), and **0.0%** beyond `25` months (`n = 393`).
- **Category × Complaint Hotspot:** Customers buying **Mobile Phones** who raise a complaint churn at **52.4%** (vs. `15.6%` without a complaint, and only `3.2%–7.1%` in `Grocery`).
- **Model Lift:** Scoring customers into risk deciles concentrates **100.0%** churn rate in `D1` (top 10%) and **95.83%** cumulative churn capture in `D1–D2` (top 20%).

---

## 7. Practical Recommendations to Reduce Customer Churn

1. **Launch a "First-60-Days" Onboarding & Second-Order Retention Program (Targets `51.3%` Churn Cohort):**
   - *Who:* New customers (`Tenure <= 1` month), especially `Single` shoppers and `Mobile Phone` / `Laptop & Accessory` buyers.
   - *Action:* Trigger an automated second-order incentive (targeted cashback boost or free express shipping) 7–10 days after the first purchase, paired with proactive delivery-status check-ins before `DaySinceLastOrder` passes the 2–5 day critical window.
2. **Deploy Real-Time Complaint Escalation & SLA Recovery (Targets `31.3%`–`52.4%` Churn Segments):**
   - *Who:* Any customer raising a complaint (`Complain == 1`), with **Tier-1 priority** for `Mobile Phone` and `Fashion` orders or customers with `WarehouseToHome > 20`.
   - *Action:* Treat complaint submission as a live churn-alert event in the CRM. Guarantee <24-hour resolution and issue an automatic service-recovery cashback credit (`10–15%` or flat voucher) upon ticket closure—converting the strongest churn trigger into a trust-building moment.
3. **Optimize Fulfillment & Payment Friction in Tier-3 Cities and COD Orders:**
   - *Who:* `CityTier == 3` (`21.93%` churn), distant `WarehouseToHome` deliveries, and `Cash on Delivery` (`25.38%` churn) users.
   - *Action:* Audit regional last-mile courier SLAs for Tier-3 zones, offer incentives (e.g., extra cashback) for switching from `Cash on Delivery` to `Credit Card` / `UPI` (which show `14%–17%` churn and higher retention stickiness), and fix address-validation drop-offs for multi-address accounts.
4. **Operationalize Weekly Risk-Decile Scoring with Cost-Tiered Interventions:**
   - *Who:* Top `20%` predicted risk customers (`D1`–`D2`, capturing `95.83%` of churners) scored weekly by the LightGBM pipeline (`t >= 0.355`).
   - *Action:*
     - **D1 (`prob >= 0.75`, ~100% churn risk):** High-touch retention call / instant cashback credit + expedited support.
     - **D2 (`0.355 <= prob < 0.75`):** Automated personalized app push + category-specific coupon.
     - **D3–D10:** Exclude from costly discount blasts to preserve margin.
5. **Fix Upstream Telemetry & Survey Capture:**
   - Because missing `WarehouseToHome` (`32.13%` churn) and missing `Tenure` (`29.44%` churn) correlate with ~2× higher attrition, audit account-onboarding and guest-checkout logging pipelines, and supplement the noisy `SatisfactionScore` survey with post-delivery behavioral CSAT prompts.
