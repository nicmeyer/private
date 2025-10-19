Here is a summary of the provided files, structured by topic to cover the methods and concepts required for an online assessment.

# Summary of Quantitative Finance & Machine Learning Techniques

This document summarizes the core techniques demonstrated in the provided Python scripts, covering data preparation, feature engineering, machine learning modeling, and strategy backtesting for predicting stock returns.

---

## 1. Data Preparation & Feature Engineering

Before building any model, raw financial data must be transformed into informative features (or "factors").

### Common Financial Features (Technical Indicators)

Technical indicators are heuristic or pattern-based signals produced by the price, volume, and/or open interest of a security.

#### Bollinger Bands®

*   **Use:** Bollinger Bands are used to measure a market's volatility and identify "overbought" or "oversold" conditions relative to recent price action. They consist of a middle band (a simple moving average) and an upper and lower band that are typically two standard deviations away from the middle band.
*   **Interpretation:**
    *   Prices near the upper band may be considered overbought.
    *   Prices near the lower band may be considered oversold.
    *   The width of the bands indicates volatility; wider bands mean higher volatility.
*   **Data Required:** A time series of closing prices.
*   **Application:** Can be used to create features like the distance of the current price from the upper or lower band.
*   **Code:** The `talib` library is commonly used.

```python
import numpy as np
import pandas as pd
import talib

# 1. Data Setup
close_prices = pd.Series(np.random.randn(100).cumsum() + 50, name='close')

# 2. Calculation
upper_band, middle_band, lower_band = talib.BBANDS(
    close_prices, 
    timeperiod=20, # 20-day moving average
    nbdevup=2,     # 2 standard deviations above
    nbdevdn=2      # 2 standard deviations below
)

# 3. Create Features
# Feature: Price position relative to the lower band
bbl_feature = close_prices / lower_band 
# Feature: Price position relative to the upper band
bbu_feature = upper_band / close_prices

print("Bollinger Bands Features:")
print(pd.concat([bbl_feature.rename('bbl'), bbu_feature.rename('bbu')], axis=1).tail())
```

#### Relative Strength Index (RSI)

*   **Use:** RSI is a momentum oscillator that measures the speed and change of price movements. It oscillates between 0 and 100.
*   **Interpretation:**
    *   Traditionally, RSI values of 70 or above indicate that a security is becoming overbought or overvalued and may be primed for a trend reversal or corrective pullback in price.
    *   An RSI reading of 30 or below indicates an oversold or undervalued condition.
*   **Data Required:** A time series of closing prices.
*   **Application:** Used directly as a feature representing momentum.
*   **Code:**

```python
import numpy as np
import pandas as pd
import talib

# 1. Data Setup
close_prices = pd.Series(np.random.randn(100).cumsum() + 50, name='close')

# 2. Calculation
rsi = talib.RSI(close_prices, timeperiod=14) # 14-day lookback period

print("RSI:")
print(rsi.tail())
```

#### Moving Average Convergence Divergence (MACD)

*   **Use:** MACD is a trend-following momentum indicator that shows the relationship between two moving averages of a security’s price. It consists of the MACD line, a signal line, and a histogram.
*   **Interpretation:** The MACD line is the difference between a short-term (e.g., 12-period) and a long-term (e.g., 26-period) exponential moving average (EMA). Crossovers of the MACD and its signal line can be used as buy or sell signals.
*   **Data Required:** A time series of closing prices.
*   **Application:** The MACD value (or its standardized version) is used as a feature to capture momentum.
*   **Code:**

```python
import numpy as np
import pandas as pd
import talib

# 1. Data Setup
close_prices = pd.Series(np.random.randn(100).cumsum() + 50, name='close')

# 2. Calculation
# macd is the MACD line, macdsignal is the signal line, macdhist is the histogram
macd, macdsignal, macdhist = talib.MACD(
    close_prices, 
    fastperiod=12, 
    slowperiod=26, 
    signalperiod=9
)

print("MACD:")
print(macd.tail())
```

### Returns and Momentum

*   **Use:** Past returns are powerful predictors of future returns (phenomena known as momentum and mean-reversion). They are calculated over different time horizons (lags).
*   **Data Required:** A time series of closing prices.
*   **Application:**
    *   `return_1m`: The return over the last 1 month.
    *   `momentum_12`: The return over the last 12 months, often excluding the most recent month to avoid short-term reversals.
*   **Code:**

```python
import pandas as pd
import numpy as np

# 1. Data Setup (MultiIndex for multiple stocks)
dates = pd.to_datetime(pd.date_range('2020-01-01', periods=100))
tickers = ['AAPL', 'GOOG']
idx = pd.MultiIndex.from_product([tickers, dates], names=['ticker', 'date'])
close_prices = pd.Series(np.random.rand(200) + np.repeat([100, 200], 100), index=idx)

# 2. Calculation for multiple lags
lags = [1, 5, 21] # 1-day, 1-week, 1-month returns
by_ticker = close_prices.groupby('ticker')
returns = pd.DataFrame()
for lag in lags:
    returns[f'return_{lag}d'] = by_ticker.pct_change(lag)

print("Lagged Returns:")
print(returns.tail())
```

### Fama-French Factor Betas

*   **Use:** To measure a stock's sensitivity (beta) to well-known risk factors like the market (Mkt-RF), size (SMB), and value (HML). A high beta indicates that the stock's excess return is highly sensitive to that factor's excess return.
*   **Data Required:**
    *   Stock's historical returns.
    *   Historical returns of the Fama-French factors.
*   **Application:** These historical betas are used as features, assuming that a stock's risk profile has some persistence. They are calculated using a rolling linear regression.
*   **Code:**

```python
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

# 1. Data Setup
T = 252 # Time periods
# Dummy stock returns (excess returns) and factor returns
data = pd.DataFrame({
    'stock_return': np.random.randn(T) * 0.02,
    'Mkt-RF': np.random.randn(T) * 0.01,
    'SMB': np.random.randn(T) * 0.005
})

# 2. Rolling OLS Calculation
y = data['stock_return']
X = sm.add_constant(data[['Mkt-RF', 'SMB']])
rolling_window = 60 # 60-day rolling window

# Using statsmodels RollingOLS
rols = RollingOLS(y, X, window=rolling_window)
rres = rols.fit()
betas = rres.params.dropna()

print("Rolling Fama-French Betas:")
print(betas.tail())
```

---

## 2. Machine Learning Models for Prediction

### Decision Trees

*   **Use:** A non-linear model that learns a set of hierarchical `if-then-else` rules to make predictions. Can be used for both regression (predicting continuous returns) and classification (predicting price direction).
*   **Interpretation:** Highly interpretable. The decision path for any prediction can be explicitly visualized.
*   **Restrictions:** Prone to overfitting. A single tree is often high-variance, meaning small changes in the training data can lead to a drastically different tree structure.
*   **Data Required:** A feature matrix `X` and a target vector `y`.
*   **Application:** A good starting point for non-linear modeling and for understanding feature interactions.
*   **Code:**

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.metrics import mean_squared_error, roc_auc_score

# 1. Data Setup
X = pd.DataFrame(np.random.rand(100, 5), columns=[f'F{i}' for i in range(5)])
# For regression
y_reg = pd.Series(X.sum(axis=1) + np.random.randn(100) * 0.1) 
# For classification
y_clf = pd.Series((y_reg > y_reg.median()).astype(int))

X_train, X_test, y_reg_train, y_reg_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)
_, _, y_clf_train, y_clf_test = train_test_split(X, y_clf, test_size=0.2, random_state=42)

# 2. Regression Tree
reg_tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=10, random_state=42)
reg_tree.fit(X_train, y_reg_train)
y_pred_reg = reg_tree.predict(X_test)
print(f"Regression Tree MSE: {mean_squared_error(y_reg_test, y_pred_reg):.4f}")

# 3. Classification Tree
clf_tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=42)
clf_tree.fit(X_train, y_clf_train)
y_pred_clf_proba = clf_tree.predict_proba(X_test)[:, 1]
print(f"Classification Tree AUC: {roc_auc_score(y_clf_test, y_pred_clf_proba):.4f}")
```

### Bagging & The Bias-Variance Tradeoff

*   **Use:** Bagging (Bootstrap Aggregating) is an ensemble technique used to reduce the variance of a model. It works by training multiple models (e.g., decision trees) on different random subsets of the training data (drawn with replacement) and averaging their predictions.
*   **Interpretation:** The final prediction is more robust and less sensitive to the noise in a single training set. This helps combat overfitting.
*   **Application:** It's the core idea behind Random Forests. It is most effective on high-variance, low-bias models like fully grown decision trees.
*   **Code:**

```python
import pandas as pd
from sklearn.ensemble import BaggingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# 1. Data Setup
X = pd.DataFrame(np.random.rand(100, 5))
y = pd.Series(X.sum(axis=1) + np.random.randn(100) * 0.5) # More noise
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Single Decision Tree (High Variance)
tree = DecisionTreeRegressor(random_state=42)
tree.fit(X_train, y_train)
y_pred_tree = tree.predict(X_test)
print(f"Single Tree MSE: {mean_squared_error(y_test, y_pred_tree):.4f}")

# 3. Bagged Decision Trees (Lower Variance)
# Use the same base estimator but wrap it in BaggingRegressor
bagged_tree = BaggingRegressor(
    base_estimator=DecisionTreeRegressor(random_state=42),
    n_estimators=50, # Train 50 trees
    random_state=42,
    n_jobs=-1
)
bagged_tree.fit(X_train, y_train)
y_pred_bagged = bagged_tree.predict(X_test)
print(f"Bagged Trees MSE: {mean_squared_error(y_test, y_pred_bagged):.4f}")
```

### Random Forests

*   **Use:** A Random Forest is an ensemble of decision trees that improves on simple bagging. In addition to drawing random samples of data for each tree, it also uses a random subset of features when considering splits at each node. This "decorrelates" the trees and further reduces variance.
*   **Interpretation:** Less interpretable than a single tree, but we can extract an overall `feature_importance_` score, which shows which features were most useful on average across all trees.
*   **Application:** A powerful, general-purpose model that often provides excellent performance with minimal tuning. It is a workhorse in quantitative finance. The scripts use both `sklearn` and `lightgbm`'s implementation.
*   **Code:**

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# 1. Data Setup
X = pd.DataFrame(np.random.rand(100, 10), columns=[f'F{i}' for i in range(10)])
y = pd.Series(X.sum(axis=1) + np.random.randn(100) * 0.2)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Random Forest Regressor
rf = RandomForestRegressor(
    n_estimators=100,    # Number of trees
    max_features='sqrt', # Consider sqrt(n_features) at each split
    max_depth=5,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print(f"Random Forest MSE: {mean_squared_error(y_test, y_pred_rf):.4f}")

# 3. Feature Importances
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature Importances:")
print(importances.head())
```

---

## 3. Model Training & Evaluation

### Time-Series Cross-Validation

*   **Use:** Standard k-fold cross-validation is not suitable for time-series data because it shuffles the data, allowing the model to "peek into the future" (lookahead bias). Time-series CV respects the temporal order of data. A common method is a "walk-forward" or "rolling window" validation.
*   **Interpretation:** Provides a more realistic estimate of how a model will perform on unseen, future data.
*   **Application:** Essential for any financial time-series modeling to avoid overly optimistic performance estimates. The scripts use a custom `MultipleTimeSeriesCV` class that implements this.
*   **Conceptual Code:**

```python
# The concept of Time-Series CV (simplified walk-forward)
# The library `sklearn.model_selection.TimeSeriesSplit` implements this.

from sklearn.model_selection import TimeSeriesSplit
import numpy as np

X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12]])
y = np.array([1, 2, 3, 4, 5, 6])

tscv = TimeSeriesSplit(n_splits=3)

print("Time Series CV Splits:")
for train_index, test_index in tscv.split(X):
    print(f"TRAIN indices: {train_index}, TEST indices: {test_index}")
    # In practice:
    # X_train, X_test = X[train_index], X[test_index]
    # y_train, y_test = y[train_index], y[test_index]
    # model.fit(X_train, y_train)
    # score = model.score(X_test, y_test)
```

### Hyperparameter Tuning with `GridSearchCV`

*   **Use:** Automates the process of finding the optimal model hyperparameters (e.g., `max_depth` for a tree, `n_estimators` for a random forest) by exhaustively testing all specified combinations.
*   **Application:** Used in combination with a proper cross-validation scheme (like `MultipleTimeSeriesCV`) to select the best model configuration based on out-of-sample performance.
*   **Code:**

```python
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import numpy as np

# 1. Data Setup
X = pd.DataFrame(np.random.rand(200, 10))
y = pd.Series(X.sum(axis=1) + np.random.randn(200) * 0.2)

# 2. Setup GridSearchCV
rf = RandomForestRegressor(random_state=42)
# Parameters to test
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [3, 5, None],
    'min_samples_leaf': [10, 20]
}
# Use TimeSeriesSplit for CV
tscv = TimeSeriesSplit(n_splits=3)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring='neg_mean_squared_error', # Scorer to optimize
    cv=tscv,
    n_jobs=-1,
    verbose=1
)

# 3. Run Search
grid_search.fit(X, y)

print(f"\nBest Parameters: {grid_search.best_params_}")
print(f"Best CV Score (Negative MSE): {grid_search.best_score_:.4f}")
```

### Performance Metrics: Information Coefficient (IC)

*   **Use:** The Information Coefficient measures the correlation between a model's predicted values and the actual outcomes. In finance, it is typically the **Spearman's Rank Correlation** between predicted returns and actual future returns.
*   **Interpretation:**
    *   Ranges from -1 to +1.
    *   A positive IC indicates that higher predictions correspond to higher actual returns (a good signal).
    *   An IC near 0 means the signal has no predictive power.
    *   A negative IC means the signal is predictive but in the wrong direction.
    *   An average daily IC of > 0.02 is often considered good in practice.
*   **Application:** It's the primary metric for evaluating the quality of an "alpha factor" or predictive signal in a regression context.
*   **Code:**

```python
import pandas as pd
from scipy.stats import spearmanr

# 1. Data Setup
predictions = pd.Series(np.random.randn(100), name='predicted_return')
actuals = pd.Series(predictions * 0.1 + np.random.randn(100) * 0.9, name='actual_return')

# 2. Calculate Spearman's Rank Correlation (IC)
ic, p_value = spearmanr(predictions, actuals)

print(f"Information Coefficient (IC): {ic:.4f}")
```

---

## 4. Strategy Evaluation & Backtesting

Once a model is trained, its signals must be evaluated for profitability.

### Alpha Factor Analysis with Alphalens

*   **Use:** `Alphalens` is a powerful library for analyzing the predictive quality of a financial signal (an "alpha factor"). It provides a standardized report with key metrics.
*   **Restrictions:** It requires data to be in a specific format (a MultiIndex DataFrame with `date` and `asset` levels).
*   **Key Metrics:**
    *   **Information Coefficient (IC):** As described above, calculated for different forward return periods.
    *   **Quantile Analysis:** The data is split into quantiles (e.g., 5 groups) based on the signal's value. Alphalens then shows the average forward return for each quantile. A good signal will have monotonically increasing returns from the lowest to the highest quantile.
    *   **Factor Turnover:** Measures how much the factor portfolio changes from one period to the next. High turnover can lead to high transaction costs.
*   **Application:** A crucial step to validate a signal's predictive power before committing to a full backtest.
*   **Code (using the library):**

```python
# Alphalens is a complex third-party library. The workflow is shown below.
# To install: pip install alphalens
import pandas as pd
import numpy as np
from alphalens.utils import get_clean_factor_and_forward_returns
from alphalens.tears import create_summary_tear_sheet

# 1. Data Setup (must be in the right format)
dates = pd.date_range('2020-01-01', periods=100, tz='UTC')
tickers = ['AAPL', 'GOOG', 'MSFT']
assets = list(range(len(tickers)))
asset_map = dict(zip(tickers, assets))

# Dummy pricing data
prices_df = pd.DataFrame(
    np.random.randn(100, 3).cumsum(axis=0) + 100,
    columns=assets,
    index=dates
)

# Dummy factor (signal) data
idx = pd.MultiIndex.from_product([dates, assets], names=['date', 'asset'])
factor_df = pd.Series(np.random.randn(300), index=idx, name='my_factor').to_frame()

# 2. Alphalens Data Preparation
# This function aligns the factor with forward prices to calculate returns
factor_data = get_clean_factor_and_forward_returns(
    factor=factor_df['my_factor'],
    prices=prices_df,
    quantiles=5,
    periods=(1, 5, 10) # Calculate 1-day, 5-day, 10-day forward returns
)

# 3. Generate Analysis Report
# create_summary_tear_sheet(factor_data) # This would pop up plots in a notebook
```

*   **Pure Python Replication (Simplified Quantile Analysis):** We can replicate the core idea of the quantile analysis to understand how it works.

```python
import pandas as pd
import numpy as np

# Use the same data as above
# 1. Combine factor and returns into one DataFrame
factor_data_simple = factor_df.copy()
# Calculate 1-period forward returns
forward_returns = prices_df.pct_change().shift(-1) 
# Melt returns to align with factor's MultiIndex format
melted_returns = forward_returns.stack().rename('forward_return')
factor_data_simple = factor_data_simple.join(melted_returns)

# 2. Calculate Quantiles
# For each day, rank the stocks by the factor and assign to a quantile
factor_data_simple['quantile'] = factor_data_simple.groupby(level='date')['my_factor'].transform(
    lambda x: pd.qcut(x, 5, labels=False, duplicates='drop')
)

# 3. Calculate Mean Return by Quantile
mean_return_by_quantile = factor_data_simple.groupby('quantile')['forward_return'].mean()

print("Mean Return by Quantile (Simplified Alphalens):")
print(mean_return_by_quantile)
```

### Event-Driven Backtesting with Zipline

*   **Use:** `Zipline` is a framework for simulating how a trading strategy would have performed on historical data. It handles portfolio management, commissions, slippage, and order execution in a realistic, event-driven manner.
*   **Key Components:**
    *   `initialize`: A function that runs once at the start to set up the algorithm's parameters.
    *   `handle_data` / `schedule_function`: The core logic that runs on a defined schedule (e.g., daily) to make trading decisions.
    *   `Pipeline API`: A powerful tool within Zipline for efficiently computing features and filtering the universe of stocks to trade each day. ML signals are integrated into this pipeline.
*   **Application:** The final step in strategy evaluation. It provides a full simulation of the strategy's P&L, risk, and other performance metrics over time.
*   **Code:** Zipline is a full framework and cannot be summarized in a simple snippet. The file `07_backtesting_with_zipline.py` provides a complete, working example of a long-short strategy based on ML signals. The core logic involves:
    1.  Loading ML predictions into a `DataFrameLoader`.
    2.  Creating a `CustomFactor` in the Pipeline to access these predictions daily.
    3.  Using the pipeline to rank stocks and identify the top `N` longs and bottom `N` shorts.
    4.  In the `rebalance` function, placing `order_target_percent` orders to construct a dollar-neutral portfolio.

### Backtest Performance Analysis with Pyfolio

*   **Use:** `Pyfolio` takes the output from a Zipline backtest (or just a simple time series of returns) and creates a comprehensive performance and risk analysis report.
*   **Key Metrics:**
    *   **Cumulative Returns:** The total return of the strategy over time.
    *   **Sharpe Ratio:** The average return earned in excess of the risk-free rate per unit of volatility (risk-adjusted return).
    *   **Max Drawdown:** The maximum loss from a peak to a trough of a portfolio, before a new peak is attained.
    *   **Calmar Ratio:** The ratio of annualized return over the maximum drawdown.
*   **Application:** Standardized way to evaluate and compare the performance of different backtested strategies.
*   **Code:**

```python
import pyfolio as pf
import pandas as pd
import numpy as np

# 1. Data Setup (Strategy Returns)
# In practice, this comes from a Zipline backtest.
days = 252 * 2
dates = pd.date_range('2020-01-01', periods=days, tz='UTC')
strategy_returns = pd.Series(np.random.randn(days) * 0.01, index=dates)

# 2. Generate Full Tear Sheet
# This creates a comprehensive report with numerous plots and tables
# pf.create_full_tear_sheet(strategy_returns) # This will generate many plots
```