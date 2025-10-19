# Factor Evaluation Metrics – Manual Alphalens Replacement

This notebook reproduces key Alphalens metrics (without using `alphalens`), including:
- Mean Return by Quantile  
- Information Coefficient (IC)  
- Turnover  

It uses `pandas`, `numpy`, and `scipy` only.  
All computations are shown with example data.

---

## 🧩 Setup & Example Data
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

np.random.seed(42)

# Parameters
n_assets = 20
n_days = 200
dates = pd.date_range("2020-01-01", periods=n_days, freq="B")
assets = [f"Asset_{i}" for i in range(n_assets)]

# Simulated prices: geometric random walk
prices = pd.DataFrame(
    np.cumprod(1 + np.random.normal(0.0005, 0.01, (n_days, n_assets)), axis=0),
    index=dates, columns=assets
)

# Simulated factor (e.g. mean reversion score)
factors = pd.DataFrame(
    np.random.normal(0, 1, (n_days, n_assets)),
    index=dates, columns=assets
)

prices.head(), factors.head()
```

---

## 📈 1. Mean Return by Quantile

### **Method**
Split assets into quantiles based on factor values and compute average **forward returns** for each quantile.

### **What it shows**
Measures whether higher (or lower) factor values predict higher future returns.

### **Data needed**
- `factor`: Signal values for each asset-date  
- `prices`: Historical prices for same assets and dates  

### **Computation Steps**
1. Compute forward returns:  
   \( r_{t+1} = \frac{P_{t+1}}{P_t} - 1 \)
2. Assign assets to factor quantiles per day.
3. Compute average forward returns by quantile.

```python
def compute_forward_returns(prices: pd.DataFrame, period: int = 5):
    """Compute forward returns over a holding period."""
    return prices.shift(-period) / prices - 1

def mean_return_by_quantile(factors: pd.DataFrame, forward_returns: pd.DataFrame, quantiles: int = 5):
    """Compute mean forward return by quantile."""
    results = []
    for date in factors.index:
        factor_today = factors.loc[date]
        returns_today = forward_returns.loc[date]
        if returns_today.isna().all():
            continue
        quantile_bins = pd.qcut(factor_today, quantiles, labels=False, duplicates="drop")
        df = pd.DataFrame({
            "quantile": quantile_bins,
            "forward_return": returns_today
        }).dropna()
        results.append(df.groupby("quantile").mean().T)
    return pd.concat(results).groupby(level=0).mean().T

# Compute 5-day forward returns
forward_5d = compute_forward_returns(prices, 5)

# Compute mean returns by quantile
mean_ret_q = mean_return_by_quantile(factors, forward_5d, quantiles=5)
mean_ret_q
```

### **Visualization**
```python
mean_ret_q.T.plot(kind="bar")
plt.title("Mean Forward Return by Factor Quantile (5D)")
plt.xlabel("Quantile")
plt.ylabel("Mean Forward Return")
plt.show()
```

---

## 🧠 2. Information Coefficient (IC)

### **Method**
Calculate the Spearman rank correlation between factor values and subsequent returns for each day.

### **What it shows**
Measures **predictive rank correlation** — how well factor rankings predict relative asset returns.

### **Data needed**
- Factor values (by date & asset)  
- Forward returns (same dates & assets)

### **Computation Steps**
1. For each date, compute Spearman correlation between factor and forward return.
2. Average (or roll) over time to assess stability.

```python
def compute_information_coefficient(factors: pd.DataFrame, forward_returns: pd.DataFrame):
    """Compute daily Spearman rank IC."""
    ic_series = []
    for date in factors.index:
        f = factors.loc[date]
        r = forward_returns.loc[date]
        valid = f.notna() & r.notna()
        if valid.sum() < 3:
            ic_series.append(np.nan)
            continue
        ic, _ = spearmanr(f[valid], r[valid])
        ic_series.append(ic)
    return pd.Series(ic_series, index=factors.index)

ic_5d = compute_information_coefficient(factors, forward_5d)

# Plot rolling average IC
ic_5d.rolling(20).mean().plot(title="5D Information Coefficient (20D Rolling Avg)")
plt.xlabel("Date")
plt.ylabel("Spearman IC")
plt.show()

print("Mean IC:", ic_5d.mean())
```

---

## 🔁 3. Turnover

### **Method**
Turnover measures how often the membership of each quantile changes over time.

### **What it shows**
Indicates **portfolio churn** — high turnover implies higher trading costs.

### **Data needed**
- Quantile assignments per asset-date  

### **Computation Steps**
1. For each date, assign assets to quantiles.
2. Compare quantile membership between consecutive dates.
3. Compute fraction of assets that moved out of each quantile.

```python
def compute_quantile_memberships(factors: pd.DataFrame, quantiles: int = 5):
    """Return DataFrame of quantile assignments per asset/date."""
    memberships = factors.copy()
    for date in factors.index:
        memberships.loc[date] = pd.qcut(factors.loc[date], quantiles, labels=False, duplicates="drop")
    return memberships.astype(float)

def compute_turnover(memberships: pd.DataFrame):
    """Compute average turnover (fraction of assets changing quantile)."""
    turnovers = []
    prev = None
    for date, current in memberships.iterrows():
        if prev is None:
            prev = current
            continue
        diff = (current != prev) & current.notna() & prev.notna()
        turnovers.append(diff.sum() / diff.count())
        prev = current
    return pd.Series(turnovers, index=memberships.index[1:])

memberships = compute_quantile_memberships(factors)
turnover_series = compute_turnover(memberships)
turnover_series.plot(title="Average Factor Turnover Over Time")
plt.xlabel("Date")
plt.ylabel("Fraction of Assets Changed Quantile")
plt.show()

print("Mean turnover:", turnover_series.mean())
```

---

## 📊 Summary

| Metric | Purpose | Key Output |
|:--------|:---------|:------------|
| **Mean Return by Quantile** | Measures if higher factor values yield higher future returns | Average returns per quantile |
| **Information Coefficient (IC)** | Rank correlation between factor & returns | Daily or rolling IC values |
| **Turnover** | Frequency of portfolio change | % of assets switching quantiles |

---

## ✅ Conclusion
This notebook reproduces the essential insights from **Alphalens** — predictive strength (IC), return stratification (mean returns by quantile), and implementation cost (turnover) — without relying on the library.

All functions are written in `pandas` and `numpy` and can easily integrate into a custom research or backtesting workflow.
