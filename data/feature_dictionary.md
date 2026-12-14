# Feature & Data Dictionary

## 1. Raw Customer Features (`raw_ecommerce_churn.xlsx` -> `cleaned_ecommerce_churn.csv`)

| Feature | Type | Description | Cleaning / Notes |
|---|---|---|---|
| `CustomerID` | Identifier | Unique customer identifier (`50001`–`55630`) | Excluded from modeling; used only to audit duplicate profiles |
| `Churn` | Binary Target | `1` = Churned, `0` = Retained | 16.58% positive class after removing 557 duplicate records |
| `Tenure` | Numeric | Customer tenure with the platform (months) | 264 missing raw values; missing indicator + median imputed |
| `PreferredLoginDevice` | Categorical | Primary login device (`Mobile Phone`, `Computer`) | Standardized `'Phone'` → `'Mobile Phone'` |
| `CityTier` | Ordinal (1–3) | Customer city tier (`1` = metro, `3` = tier-3) | Treated as ordinal numeric |
| `WarehouseToHome` | Numeric | Distance from fulfillment warehouse to customer home | Contains extreme outliers (up to `127`); capped at train 99.5th pct |
| `PreferredPaymentMode` | Categorical | Preferred payment method (`Debit Card`, `Credit Card`, `E wallet`, `UPI`, `Cash on Delivery`) | Standardized `'COD'` → `'Cash on Delivery'`, `'CC'` → `'Credit Card'` |
| `Gender` | Categorical | Customer gender (`Male`, `Female`) | Binary one-hot encoded |
| `HourSpendOnApp` | Numeric | Daily hours spent on mobile app/website | Missing indicator + median imputed |
| `NumberOfDeviceRegistered` | Numeric | Total devices linked to account | Complete, integer |
| `PreferredOrderCat` | Categorical | Preferred product category last month | Renamed from `PreferedOrderCat`; merged `'Mobile'` → `'Mobile Phone'` |
| `SatisfactionScore` | Ordinal (1–5) | Service satisfaction rating | Treated as ordinal numeric |
| `MaritalStatus` | Categorical | Customer marital status (`Married`, `Single`, `Divorced`) | One-hot encoded |
| `NumberOfAddress` | Numeric | Saved shipping addresses on account | Capped at train 99.5th percentile |
| `Complain` | Binary | `1` = Raised a complaint in the last month | Strongest categorical churn signal |
| `OrderAmountHikeFromlastYear` | Numeric | YoY percentage increase in order value | Missing indicator + median imputed |
| `CouponUsed` | Numeric | Coupons redeemed last month | Missing indicator + median imputed |
| `OrderCount` | Numeric | Total orders placed last month | Missing indicator + median imputed |
| `DaySinceLastOrder` | Numeric | Days elapsed since last order | Missing indicator + median imputed; capped at train 99.5th pct |
| `CashbackAmount` | Numeric | Average cashback earned last month | Complete |

## 2. Engineered Features (`src/feature_engineering.py`)

| Engineered Feature | Formula / Logic | Rationale |
|---|---|---|
| `{col}_is_missing` (7 flags) | `1` if raw `col` was `NaN`, else `0` | Captures informative missingness (e.g., missing `Tenure`/`WarehouseToHome` has >30% churn) |
| `IsNewCustomer` | `1` if `Tenure <= 3` else `0` | Captures elevated early-lifecycle churn risk |
| `CashbackPerOrder` | `CashbackAmount / (OrderCount + 1)` | Normalizes cashback intensity per order |
| `CouponUsageRatio` | `CouponUsed / (OrderCount + 1)` | Measures promo/discount dependency |
| `OrdersPerTenureMonth` | `OrderCount / (Tenure + 1)` | Purchase velocity normalized by customer lifetime |
| `AppHoursPerDevice` | `HourSpendOnApp / (NumberOfDeviceRegistered + 1)` | Engagement depth per registered device |
| `RecencyToTenureRatio` | `DaySinceLastOrder / (Tenure * 30 + 1)` | Inactivity duration relative to total account age |
| `DissatisfactionRiskIndex` | `Complain * (6 - SatisfactionScore)` | Amplifies risk when an unresolved complaint coincides with low satisfaction |
| `HighDistanceAndComplain` | `(WarehouseToHome > 20) & (Complain == 1)` | Flags logistics friction paired with service complaints |
| `AddressPerDevice` | `NumberOfAddress / (NumberOfDeviceRegistered + 1)` | Account complexity / multi-recipient usage proxy |
