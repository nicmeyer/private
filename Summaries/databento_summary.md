
# Feature Engineering Summary — Databento HFT sklearn Article

This summary covers the feature-engineering and evaluation methods described in [Building high-frequency trading signals in Python with Databento and sklearn](https://databento.com/blog/hft-sklearn-python).  
It includes **feature type**, **what it captures**, **how to calculate (including what data is needed)**, **self-contained code examples**, **evaluation methods**, and **visualization**.

---

## 1. Top‑of‑Book Skew

**Type:** Depth imbalance (best bid and ask).  
**Captures:** Relative resting liquidity at the best price levels — signals potential buy/sell pressure.  
**Data Needed:** `bid_sz_00`, `ask_sz_00` (sizes at best bid and ask).  

**Calculation:**
```python
import numpy as np
df['skew'] = np.log(df['bid_sz_00']) - np.log(df['ask_sz_00'])
```

**Example:**
```python
import numpy as np
import pandas as pd

df = pd.DataFrame({
    'bid_sz_00': [100, 150, 120],
    'ask_sz_00': [80, 160, 110]
})

df['skew'] = np.log(df['bid_sz_00']) - np.log(df['ask_sz_00'])
print(df[['bid_sz_00','ask_sz_00','skew']])
```

**Interpretation:** Positive = buy-side strength; Negative = sell-side strength.

---

## 2. Order‑Count Imbalance (Top 10 Levels)

**Type:** Multi-level order count imbalance.  
**Captures:** Number of orders across bid vs. ask levels — proxy for participation depth and market sentiment.  
**Data Needed:** `bid_ct_00`…`bid_ct_09`, `ask_ct_00`…`ask_ct_09`.  

**Calculation:**
```python
df['imbalance'] = np.log(df[list(df.filter(regex='bid_ct_0[0-9]'))].sum(axis=1))                 - np.log(df[list(df.filter(regex='ask_ct_0[0-9]'))].sum(axis=1))
```

**Example:**
```python
import numpy as np
import pandas as pd

df = pd.DataFrame({
    'bid_ct_00': [10, 8, 9],
    'bid_ct_01': [5, 6, 4],
    'bid_ct_02': [3, 2, 3],
    'ask_ct_00': [9, 12, 11],
    'ask_ct_01': [6, 4, 5],
    'ask_ct_02': [2, 1, 2],
})

bid_counts = df[['bid_ct_00', 'bid_ct_01', 'bid_ct_02']].sum(axis=1)
ask_counts = df[['ask_ct_00', 'ask_ct_01', 'ask_ct_02']].sum(axis=1)

df['imbalance'] = np.log(bid_counts) - np.log(ask_counts)
print(df[['imbalance']])
```

**Interpretation:** Positive imbalance = more bid orders → buy pressure.

---

## 3. Future Mid‑Price Return (Target Construction)

**Type:** Target variable (future mid-price movement).  
**Captures:** Direction and magnitude of price change after N future trades (e.g., 500).  
**Data Needed:** `bid_px_00`, `ask_px_00`, and `action` (to filter for trades).  

**Calculation:**
```python
df = df[df.action == 'T']
df['mid'] = (df['bid_px_00'] + df['ask_px_00'])/2
df['ret_500t'] = df['mid'].shift(-500) - df['mid']
df = df.dropna()
```

**Example:**
```python
import pandas as pd

df = pd.DataFrame({
    'action': ['T','T','T','T','T','T'],
    'bid_px_00': [100.1, 100.2, 100.15, 100.3, 100.25, 100.35],
    'ask_px_00': [100.3, 100.4, 100.35, 100.5, 100.45, 100.55]
})

df = df[df['action'] == 'T'].copy()
df['mid'] = (df['bid_px_00'] + df['ask_px_00'])/2
df['ret_2t'] = df['mid'].shift(-2) - df['mid']
print(df[['mid','ret_2t']])
```

**Interpretation:** Used as the prediction target for supervised learning models.

---

## 4. Model Evaluation Method

**Goal:** Assess how predictive each feature (or combination) is for future mid-price returns.

### Step 1 — Train/Test Split
```python
split = int(0.66 * len(df))
df_train = df.iloc[:split]
df_test = df.iloc[split:]
```

### Step 2 — Fit Linear Models
```python
from sklearn.linear_model import LinearRegression

X_train = df_train[['skew', 'imbalance']]
y_train = df_train['ret_500t']

X_test = df_test[['skew', 'imbalance']]
y_test = df_test['ret_500t']

model = LinearRegression(fit_intercept=False, positive=True)
model.fit(X_train, y_train)

r2 = model.score(X_test, y_test)
print(f"Out-of-sample R²: {r2:.4f}")
```

### Step 3 — Check Correlation Matrix
```python
corr = df[['skew', 'imbalance', 'ret_500t']].corr()
print(corr)
```

### Step 4 — Try Nonlinear Model (Optional)
```python
from sklearn.ensemble import HistGradientBoostingRegressor

hgb = HistGradientBoostingRegressor(max_depth=3)
hgb.fit(X_train, y_train)
r2_boost = hgb.score(X_test, y_test)
print(f"Boosted R²: {r2_boost:.4f}")
```

### Step 5 — Visualize Feature Influence
After fitting, plot feature importance by ordering coefficients by absolute value.

```python
import matplotlib.pyplot as plt
import pandas as pd

coefs = pd.Series(model.coef_, index=X_train.columns)
coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index)

plt.figure(figsize=(6,3))
coefs.plot(kind='bar')
plt.title("Feature Influence on Future Mid-Price Return")
plt.ylabel("Coefficient Value")
plt.grid(True, axis='y', alpha=0.3)
plt.show()
```

**Interpretation:**  
- Larger absolute coefficients → stronger influence on returns.  
- Positive/negative signs show direction of predictive bias.  
- Databento’s plot demonstrates that `skew` and `imbalance` carry weak but consistent signals.

---

## Summary Table

| Feature Name | Type | Captures | Data Needed | Formula |
|---------------|-------|-----------|--------------|----------|
| Top‑of‑book skew | Depth imbalance | Bid vs ask liquidity | `bid_sz_00`, `ask_sz_00` | log(bid) – log(ask) |
| Order‑count imbalance | Multi‑level order imbalance | Relative count of orders | `bid_ct_00…09`, `ask_ct_00…09` | log(sum(bid_ct)) – log(sum(ask_ct)) |
| Future mid‑price return | Target variable | Future price direction | `bid_px_00`, `ask_px_00`, trade filter | mid.shift(-N) – mid |
| Evaluation | Model testing | Predictive R² and feature ranking | sklearn | 66/34 split, linear/HGBR |

---

## Notes
- Very simple features → low R² (~0.01).  
- Realistic extensions: multi‑level imbalance, queue dynamics, order flow.  
- Drop NaNs and ensure no lookahead bias.  
- Use feature ordering plot to gauge predictive direction and magnitude.

---
