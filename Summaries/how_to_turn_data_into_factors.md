
# How to Transform Data into Factors — Summary

## Overview

This notebook demonstrates how to transform US equity price data into a structured dataset of **financial factors** for quantitative analysis and modeling.  
The workflow covers the full pipeline from raw price data to factor engineering and evaluation via **mutual information**.

---

## Approach

1. **Load and preprocess OHLCV data** (2000–2018) from Quandl’s Wiki dataset.
2. **Filter stocks** to include only those with at least 10 years of data.
3. **Compute basic technical indicators** (RSI, Bollinger Bands, ATR, MACD).
4. **Compute dollar volume** to identify the most liquid 500 equities.
5. **Resample prices to monthly frequency** for longer-term signal analysis.
6. **Generate returns** over multiple horizons (1m, 3m, 6m, 12m) and winsorize outliers.
7. **Estimate rolling betas** versus Fama–French 5 factors using rolling OLS.
8. **Engineer momentum features** (e.g., `momentum_3_12 = return_12m - return_3m`).
9. **Add time-based features** (`year`, `month`) and **target** (next month return).
10. **Evaluate feature importance** using **mutual information** for regression and classification.

---

## Rationale

- Factors capture **systematic sources of risk and return**, such as momentum, size, and volatility.
- Comparing **innovative factors** to known ones helps detect **incremental predictive signals**.
- The **Fama–French 5-factor model** is used as a baseline for traditional risk exposures.
- **Mutual information** measures non-linear dependence between features and returns.

---

## Self-Contained Example Code

```python
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import pandas_datareader.data as web
from statsmodels.regression.rolling import RollingOLS
import statsmodels.api as sm
from talib import RSI, BBANDS, MACD, NATR, ATR
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_style('whitegrid')
idx = pd.IndexSlice

# --- Load data ---
DATA_STORE = '../data/assets.h5'
START, END = 1995, 2017

with pd.HDFStore(DATA_STORE) as store:
    prices = (store['quandl/wiki/prices']
              .loc[idx[str(START):str(END), :], :]
              .filter(like='adj_')
              .dropna()
              .swaplevel()
              .rename(columns=lambda x: x.replace('adj_', ''))
              .join(store['us_equities/stocks'][['sector']])
              .dropna())

# --- Basic filters ---
min_obs = 10 * 252
nobs = prices.groupby(level='ticker').size()
prices = prices.drop(nobs[nobs < min_obs].index, level='ticker')

# --- Factors ---
prices['rsi'] = prices.groupby(level='ticker').close.apply(RSI)

def compute_bb(close):
    high, mid, low = BBANDS(np.log1p(close), timeperiod=20)
    return pd.DataFrame({'bb_high': high, 'bb_mid': mid, 'bb_low': low}, index=close.index)

prices = prices.join(prices.groupby(level='ticker').close.apply(compute_bb))

def compute_atr(df):
    atr = ATR(df.high, df.low, df.close, timeperiod=14)
    return atr.sub(atr.mean()).div(atr.std())

prices['atr'] = prices.groupby(level='ticker', group_keys=False).apply(compute_atr)
prices['macd'] = prices.groupby(level='ticker').close.apply(lambda x: MACD(x)[0])

prices['dollar_volume'] = prices.close * prices.volume / 1e6

# --- Monthly resampling ---
prices = prices.unstack('ticker')
data = (pd.concat([
            prices.dollar_volume.resample('M').mean().stack('ticker').to_frame('dollar_volume'),
            prices[['close', 'rsi', 'atr', 'macd']].resample('M').last().stack('ticker')
        ], axis=1)
        .swaplevel()
        .dropna())

# --- Select top 500 by liquidity ---
data['dollar_volume'] = (data['dollar_volume']
                         .unstack('ticker')
                         .rolling(5*12, min_periods=12)
                         .mean()
                         .stack()
                         .swaplevel())
data['rank'] = data.groupby('date').dollar_volume.rank(ascending=False)
data = data[data['rank'] < 500].drop(['dollar_volume', 'rank'], axis=1)

# --- Returns ---
lags = [1, 3, 6, 12]
returns = []
for lag in lags:
    r = (data.close.unstack('ticker').pct_change(lag).stack('ticker'))
    returns.append(r.to_frame(f'return_{lag}m'))
returns = pd.concat(returns, axis=1).swaplevel()

# --- Fama-French betas ---
factors = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
ff = web.DataReader('F-F_Research_Data_5_Factors_2x3', 'famafrench', start=START)[0].drop('RF', axis=1)
ff.index = ff.index.to_timestamp()
ff = ff.resample('M').last().div(100)
factor_data = ff.join(returns['return_1m']).dropna()
factor_data['return_1m'] -= factor_data['Mkt-RF']

def rolling_betas(x):
    model = RollingOLS(endog=x.return_1m, exog=sm.add_constant(x.drop('return_1m', axis=1)), window=60)
    return model.fit(params_only=True).params.drop('const', axis=1)

betas = factor_data.groupby(level='ticker', group_keys=False).apply(rolling_betas)

# --- Merge and create target ---
data = data.join(returns).join(betas.groupby(level='ticker').shift())
data['target'] = data.groupby(level='ticker')['return_1m'].shift(-1)
data.dropna(inplace=True)

# --- Mutual Information ---
X = data.drop('target', axis=1)
X['sector'] = pd.factorize(data['sector'])[0]
mi_reg = pd.Series(mutual_info_regression(X, data.target), index=X.columns)
mi_cls = pd.Series(mutual_info_classif(X, (data.target > 0).astype(int)), index=X.columns)

print("Top 10 features (Regression):")
print(mi_reg.nlargest(10))
print("\nTop 10 features (Classification):")
print(mi_cls.nlargest(10))
```

---

## Key Insights

- Technical indicators (RSI, MACD, ATR) serve as **momentum and volatility factors**.  
- Fama–French betas capture **systematic exposures** to known risk factors.  
- Liquidity filters (via dollar volume) ensure data robustness.  
- Mutual information reveals which factors contribute most to predicting future returns.

---

## Output

- `data.h5`: Cleaned and factorized dataset.
- `us/equities/monthly`: Monthly resampled version for modeling.

---

**Author:** Adapted summary from Quantitative Investment Notebook  
**Purpose:** Reproducible factor dataset creation for machine learning-based return prediction.
