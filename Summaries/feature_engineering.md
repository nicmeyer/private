
# Transforming Data into Factors

This document summarizes the feature engineering process used to transform raw financial data into meaningful quantitative factors.  
Each section describes the **type of feature**, **what it captures**, **how it is calculated**, and provides a **self-contained Python code example**.

---

## 1. Monthly Returns

**What it captures:**  
Captures asset performance over different monthly periods, reflecting short- to long-term return behavior.

**How it’s calculated:**  
- **Data needed:** Adjusted close prices (daily).  
- **Steps:**  
  1. Resample daily prices to month-end frequency.  
  2. Compute percentage change over lags (1, 2, 3, 6, 9, 12 months).  
  3. Winsorize outliers at 1% and 99% quantiles.  
  4. Normalize returns using geometric mean.  

```python
lags = [1, 2, 3, 6, 9, 12]
outlier_cutoff = 0.01
data = pd.DataFrame()

for lag in lags:
    data[f'return_{lag}m'] = (
        monthly_prices
        .pct_change(lag)
        .stack()
        .pipe(lambda x: x.clip(lower=x.quantile(outlier_cutoff),
                               upper=x.quantile(1 - outlier_cutoff)))
        .add(1)
        .pow(1 / lag)
        .sub(1)
    )
data = data.swaplevel().dropna()
```

---

## 2. Rolling Factor Betas (Fama–French Factors)

**What it captures:**  
Estimates each stock’s exposure to systematic risk factors — market, size, value, profitability, and investment.

**How it’s calculated:**  
- **Data needed:**  
  - Monthly returns (from previous step)  
  - Fama–French 5-factor data from `pandas-datareader`  
- **Steps:**  
  1. Download monthly factor returns.  
  2. Merge with stock return data.  
  3. Apply rolling linear regression (24-month window).  
  4. Extract rolling betas (factor loadings).  

```python
from statsmodels.regression.rolling import RollingOLS
import statsmodels.api as sm

factors = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
factor_data = web.DataReader('F-F_Research_Data_5_Factors_2x3', 'famafrench', start='2000')[0]
factor_data = factor_data.drop('RF', axis=1).div(100)
factor_data.index = factor_data.index.to_timestamp()

T = 24
betas = (
    factor_data.groupby(level='ticker', group_keys=False)
    .apply(lambda x: RollingOLS(
        endog=x.return_1m,
        exog=sm.add_constant(x.drop('return_1m', axis=1)),
        window=min(T, x.shape[0]-1)
    ).fit(params_only=True).params.drop('const', axis=1))
)
```

---

## 3. Momentum Factors

**What it captures:**  
Measures relative strength by comparing recent returns to longer-term returns.

**How it’s calculated:**  
- **Data needed:** Monthly returns from multiple time horizons.  
- **Steps:**  
  1. Compute difference between 1-month and longer lags.  
  2. Add cross-lag feature (3-month vs. 12-month returns).  

```python
for lag in [2, 3, 6, 9, 12]:
    data[f'momentum_{lag}'] = data[f'return_{lag}m'] - data['return_1m']
data['momentum_3_12'] = data['return_12m'] - data['return_3m']
```

---

## 4. Lagged Returns

**What it captures:**  
Captures short-term autocorrelation in returns, useful for time-series models.

**How it’s calculated:**  
- **Data needed:** Monthly 1-month return series.  
- **Steps:** Shift previous returns forward to align with current month.

```python
for t in range(1, 7):
    data[f'return_1m_t-{t}'] = data.groupby(level='ticker')['return_1m'].shift(t)
```

---

## 5. Target Variables (Holding Period Returns)

**What it captures:**  
Future performance over various holding horizons for supervised learning.

**How it’s calculated:**  
- **Data needed:** Monthly returns.  
- **Steps:**  
  1. Shift normalized returns backward by 1–12 months.  
  2. Align with current features as prediction targets.

```python
for t in [1, 2, 3, 6, 12]:
    data[f'target_{t}m'] = data.groupby(level='ticker')[f'return_{t}m'].shift(-t)
```

---

## 6. Company Age Proxy

**What it captures:**  
Represents maturity or lifecycle stage using IPO year quintiles.

**How it’s calculated:**  
- **Data needed:** IPO year for each ticker.  
- **Steps:**  
  1. Compute quintiles of IPO years.  
  2. Assign integers 1–5 as age groups.  

```python
data = data.join(
    pd.qcut(stocks['ipoyear'], q=5, labels=range(1, 6))
      .astype(float)
      .fillna(0)
      .astype(int)
      .to_frame('age')
)
data['age'] = data['age'].fillna(-1)
```

---

## 7. Dynamic Size Proxy

**What it captures:**  
Tracks firm size evolution using historical price-adjusted market capitalization deciles.

**How it’s calculated:**  
- **Data needed:**  
  - Current market cap  
  - Historical monthly prices  
- **Steps:**  
  1. Compute cumulative product of monthly price returns.  
  2. Multiply by market cap to estimate historical size.  
  3. Rank into deciles per period.  

```python
size_factor = (
    monthly_prices.sort_index(ascending=False)
    .pct_change().fillna(0).add(1).cumprod()
)

msize = size_factor.mul(stocks['marketcap'], axis=1)

data['msize'] = (
    msize.apply(lambda x: pd.qcut(x, q=10, labels=range(1, 11)), axis=1)
         .stack()
         .swaplevel()
         .astype(int)
)
data['msize'] = data['msize'].fillna(-1)
```

---

## 8. Date Indicators

**What it captures:**  
Encodes seasonal and calendar-based effects such as month or year trends.

**How it’s calculated:**  
Extract year and month components from each observation’s date index.

```python
dates = data.index.get_level_values('date')
data['year'] = dates.year
data['month'] = dates.month
```

---

## 9. One-Hot Encoded Features

**What it captures:**  
Encodes categorical variables like year, month, size decile, age group, and sector for model training.

**How it’s calculated:**  
Convert categorical columns into dummy variables using `pd.get_dummies()`.

```python
dummy_data = pd.get_dummies(
    data,
    columns=['year', 'month', 'msize', 'age', 'sector'],
    prefix=['year', 'month', 'msize', 'age', ''],
    prefix_sep=['_', '_', '_', '_', '']
)
dummy_data = dummy_data.rename(columns={c: c.replace('.0', '') for c in dummy_data.columns})
```

---

## 10. Final Dataset

The processed dataset combines all the above features, aligned by ticker and date, and stored for reuse.

```python
with pd.HDFStore(DATA_STORE) as store:
    store.put('engineered_features', data.sort_index())
```

---

**Result:**  
A feature-rich dataset ready for factor modeling, regression, and machine learning applications in quantitative finance.
