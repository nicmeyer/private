Here is a summary of the provided files, structured as a study guide for a technical assessment.

# Quantitative Finance & Time Series Analysis Study Guide

This guide summarizes key techniques from the provided Python scripts, focusing on their application, interpretation, and implementation for quantitative finance assessments.

## Table of Contents
1.  [Time Series Fundamentals](#1-time-series-fundamentals)
    *   [Time Series Decomposition](#time-series-decomposition)
    *   [Stationarity & The Augmented Dickey-Fuller (ADF) Test](#stationarity--the-augmented-dickey-fuller-adf-test)
    *   [Correlograms: ACF & PACF](#correlograms-acf--pacf)
2.  [Univariate Time Series Models](#2-univariate-time-series-models)
    *   [ARIMA & SARIMA Models](#arima--sarima-models)
3.  [Volatility Modeling](#3-volatility-modeling)
    *   [ARCH & GARCH Models](#arch--garch-models)
4.  [Multivariate Time Series Models](#4-multivariate-time-series-models)
    *   [Vector Autoregression (VAR)](#vector-autoregression-var)
    *   [Cointegration](#cointegration)
5.  [Statistical Arbitrage & Pairs Trading](#5-statistical-arbitrage--pairs-trading)
    *   [Pairs Trading Strategy Overview](#pairs-trading-strategy-overview)
    *   [Kalman Filter for Dynamic Hedge Ratio](#kalman-filter-for-dynamic-hedge-ratio)
    *   [Bollinger Bands / Z-Score for Trading Signals](#bollinger-bands--z-score-for-trading-signals)
6.  [Systematic Trading & Backtesting](#6-systematic-trading--backtesting)
    *   [Backtesting with `backtrader`](#backtesting-with-backtrader)
    *   [Performance Evaluation with `pyfolio`](#performance-evaluation-with-pyfolio)

---

## 1. Time Series Fundamentals

### Time Series Decomposition
*   **Purpose**: To break down a time series into its underlying components: Trend, Seasonality, and Residual (noise). This helps in understanding the drivers of the series' behavior.
*   **Data Requirements**: A single time series (Pandas Series) with a regular frequency (e.g., monthly, quarterly).
*   **Assumptions**: The relationship between components can be additive (`Y = T + S + R`) or multiplicative (`Y = T * S * R`). The additive model is suitable when the magnitude of seasonal/cyclical fluctuations is constant over time. The multiplicative model is better when these fluctuations grow or shrink proportionally to the level of the series.
*   **Interpretation**:
    *   **Trend**: The long-term direction or movement of the series.
    *   **Seasonality**: Repeating patterns or cycles at a fixed frequency (e.g., yearly patterns in monthly data).
    *   **Residual**: The irregular, random noise left over after removing the trend and seasonality. Ideally, the residual should be white noise (stationary with no autocorrelation).
*   **Use Cases**: Understanding economic data, sales forecasting, initial data exploration before modeling.
*   **Code Example**:
    ```python
    import pandas as pd
    import numpy as np
    import statsmodels.api as sm
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Generate sample data with trend and seasonality
    dates = pd.date_range(start='2010-01-01', periods=120, freq='M')
    trend = np.linspace(0, 20, 120)
    seasonality = 10 * np.sin(np.arange(120) * (2 * np.pi / 12))
    noise = np.random.normal(0, 2, 120)
    data = pd.Series(trend + seasonality + noise, index=dates)

    # Perform additive decomposition
    decomposition = sm.tsa.seasonal_decompose(data, model='additive')

    # Plot the components
    fig = decomposition.plot()
    fig.set_size_inches(12, 8)
    plt.suptitle('Seasonal Decomposition', y=0.93)
    sns.despine()
    plt.tight_layout()
    plt.show()
    ```

### Stationarity & The Augmented Dickey-Fuller (ADF) Test
*   **Purpose**: Stationarity is a critical assumption for many time series models (like ARMA). A stationary series has statistical properties (mean, variance, autocorrelation) that are constant over time. The ADF test is a statistical test for stationarity. It tests for the presence of a "unit root," which is a formal way of saying the series is non-stationary.
*   **Data Requirements**: A single, numeric time series array or Pandas Series.
*   **Assumptions & Restrictions**:
    *   **Null Hypothesis (H₀)**: The series has a unit root (it is non-stationary).
    *   **Alternative Hypothesis (H₁)**: The series is stationary.
*   **Interpretation**:
    *   **ADF Statistic**: A more negative value indicates stronger evidence against the null hypothesis.
    *   **p-value**: The probability of observing the test statistic if the null hypothesis is true.
        *   If **p-value ≤ 0.05**: We reject the null hypothesis. The series is likely stationary.
        *   If **p-value > 0.05**: We fail to reject the null hypothesis. The series is non-stationary and likely needs transformation (e.g., differencing).
*   **Usefulness**: A non-stationary series can lead to spurious regressions and unreliable forecasts. Common transformations to achieve stationarity are:
    1.  **Log Transformation**: Stabilizes variance. Applied before differencing if growth is exponential.
    2.  **Differencing**: Subtracts the previous observation (`series.diff()`). This helps remove trends. If seasonality is present, seasonal differencing is used (`series.diff(12)` for monthly data).
*   **Code Example**:
    ```python
    import numpy as np
    import pandas as pd
    from statsmodels.tsa.stattools import adfuller

    # Create a non-stationary (random walk) and a stationary series
    non_stationary_series = pd.Series(np.random.randn(500).cumsum())
    stationary_series = pd.Series(np.random.randn(500))

    # Perform ADF test
    adf_result_non_stationary = adfuller(non_stationary_series)
    adf_result_stationary = adfuller(stationary_series)

    print('--- Non-Stationary Series ---')
    print(f'ADF Statistic: {adf_result_non_stationary[0]:.4f}')
    print(f'p-value: {adf_result_non_stationary[1]:.4f}') # Will be high

    print('\n--- Stationary Series ---')
    print(f'ADF Statistic: {adf_result_stationary[0]:.4f}')
    print(f'p-value: {adf_result_stationary[1]:.4f}') # Will be low
    
    # Make the non-stationary series stationary by differencing
    stationary_from_diff = non_stationary_series.diff().dropna()
    adf_result_diff = adfuller(stationary_from_diff)
    print('\n--- Differenced Series ---')
    print(f'ADF Statistic: {adf_result_diff[0]:.4f}')
    print(f'p-value: {adf_result_diff[1]:.4f}') # Should now be low
    ```

### Correlograms: ACF & PACF
*   **Purpose**: To identify the underlying autocorrelation structure in a stationary time series, which helps in determining the orders (p, q) for ARMA models.
    *   **ACF (Autocorrelation Function)**: Measures the correlation between a time series and its lagged values. It includes both direct and indirect correlations.
    *   **PACF (Partial Autocorrelation Function)**: Measures the direct correlation between a time series and its lagged values after removing the effects of intervening lags.
*   **Data Requirements**: A single, **stationary** time series.
*   **Interpretation**: The plots show correlation values at different lags. The shaded area is the confidence interval (typically 95%). Lags with bars extending beyond this area are statistically significant.
    *   **AR(p) model**: ACF tails off slowly; PACF cuts off after lag `p`.
    *   **MA(q) model**: ACF cuts off after lag `q`; PACF tails off slowly.
    *   **ARMA(p, q) model**: Both ACF and PACF tail off.
*   **Use Cases**: Identifying appropriate `p` and `q` parameters for ARMA, ARIMA, and SARIMA models. Checking model residuals for any remaining autocorrelation (residuals should show no significant spikes).
*   **Code Example**:
    ```python
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    from statsmodels.tsa.arima_process import ArmaProcess

    # Simulate AR(2) and MA(2) processes
    ar_params = np.array([0.75, -0.25])
    ma_params = np.array([0.65, 0.35])
    
    ar_process = ArmaProcess(ar=np.r_[1, -ar_params]).generate_sample(nsample=500)
    ma_process = ArmaProcess(ma=np.r_[1, ma_params]).generate_sample(nsample=500)

    # Plot ACF and PACF for AR(2)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    plot_acf(ar_process, ax=axes[0], lags=20, title='ACF of AR(2) Process')
    plot_pacf(ar_process, ax=axes[1], lags=20, title='PACF of AR(2) Process')
    fig.suptitle('AR(2) Correlogram: PACF cuts off at lag 2', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()

    # Plot ACF and PACF for MA(2)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    plot_acf(ma_process, ax=axes[0], lags=20, title='ACF of MA(2) Process')
    plot_pacf(ma_process, ax=axes[1], lags=20, title='PACF of MA(2) Process')
    fig.suptitle('MA(2) Correlogram: ACF cuts off at lag 2', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()
    ```

---

## 2. Univariate Time Series Models

### ARIMA & SARIMA Models
*   **Purpose**: To model and forecast a single time series based on its own past values and past forecast errors.
    *   **ARIMA(p, d, q)** combines:
        *   **AR(p)**: Autoregressive component - `p` lagged values of the series.
        *   **I(d)**: Integrated component - `d` is the number of differences required to make the series stationary.
        *   **MA(q)**: Moving Average component - `q` lagged forecast errors (residuals).
    *   **SARIMA(p, d, q)(P, D, Q)m** extends ARIMA by adding seasonal components:
        *   **(P, D, Q)**: The seasonal AR, Integrated, and MA orders.
        *   **m**: The length of the seasonal cycle (e.g., 12 for monthly data, 4 for quarterly).
*   **Data Requirements**: A single, numeric time series. The model handles non-stationarity via the `d` and `D` parameters.
*   **Assumptions**: The underlying process is linear and can be made stationary through differencing. Residuals of a well-fitted model should be white noise.
*   **Interpretation**:
    *   **Coefficients**: Show the magnitude and direction of the relationship for each AR and MA term. High p-values for coefficients suggest they might be insignificant and could be removed.
    *   **AIC/BIC**: Information criteria used for model selection. Lower values are better. Useful for comparing different (p,d,q) combinations.
    *   **Residual Diagnostics**: The ultimate test of a model. Plot the residuals' correlogram; there should be no significant spikes.
*   **Use Cases**: Forecasting economic indicators, stock prices (though often returns are modeled), sales figures.
*   **Code Example**:
    ```python
    import pandas as pd
    import numpy as np
    import statsmodels.api as sm
    from statsmodels.graphics.tsaplots import plot_acf

    # Generate sample data with trend and seasonality
    dates = pd.date_range(start='2010-01-01', periods=120, freq='M')
    data = pd.Series(
        np.linspace(0, 20, 120) + 10 * np.sin(np.arange(120) * (2 * np.pi / 12)) + np.random.normal(0, 2, 120),
        index=dates
    )
    
    # Split data
    train = data[:-12]
    test = data[-12:]

    # Fit a SARIMA model. We use (1,1,1) for non-seasonal and (1,1,0,12) for seasonal parts.
    # d=1 for trend, D=1 for seasonality.
    model = sm.tsa.SARIMAX(train,
                           order=(1, 1, 1),
                           seasonal_order=(1, 1, 0, 12),
                           enforce_stationarity=False,
                           enforce_invertibility=False)
    results = model.fit(disp=False)
    print(results.summary())

    # Check residuals
    plot_acf(results.resid, lags=24)
    plt.title('Residuals ACF - Should show no significant spikes')
    plt.show()

    # Forecast
    forecast = results.get_forecast(steps=12)
    forecast_ci = forecast.conf_int()

    # Plot forecast
    ax = data.plot(label='observed', figsize=(12, 6))
    forecast.predicted_mean.plot(ax=ax, label='Forecast')
    ax.fill_between(forecast_ci.index,
                    forecast_ci.iloc[:, 0],
                    forecast_ci.iloc[:, 1], color='k', alpha=.2)
    ax.set_xlabel('Date')
    ax.set_ylabel('Value')
    plt.legend()
    plt.show()
    ```

---

## 3. Volatility Modeling

### ARCH & GARCH Models
*   **Purpose**: To model and forecast volatility (the conditional variance) of a time series, typically financial returns. These models capture **volatility clustering**, the phenomenon where periods of high volatility are followed by more high volatility, and calm periods are followed by more calm.
    *   **ARCH(p)** (Autoregressive Conditional Heteroskedasticity): Models current variance as a function of `p` past squared forecast errors.
    *   **GARCH(p, q)** (Generalized ARCH): Extends ARCH by modeling current variance as a function of `p` past squared errors **and** `q` past conditional variances. It's more parsimonious.
*   **Data Requirements**: A stationary time series, usually financial returns (log returns are common).
*   **Assumptions**:
    1. The return series itself has little to no autocorrelation (or it has been modeled out with an ARMA mean model).
    2. The **squared** return series exhibits significant autocorrelation (this is the ARCH effect).
*   **Interpretation**:
    *   **Mean Model (mu)**: The expected return, often just a constant.
    *   **Volatility Model**:
        *   **omega (ω)**: The constant (baseline) variance. Must be positive.
        *   **alpha (α)** [ARCH terms]: Coefficients for past squared errors. Measures reaction to market shocks.
        *   **beta (β)** [GARCH terms]: Coefficients for past variances. Measures persistence in volatility.
    *   **α + β**: The sum indicates volatility persistence. If it's close to 1, shocks to volatility are very persistent. If it's > 1, the model is non-stationary in variance.
*   **Use Cases**: Risk management (Value at Risk - VaR), options pricing, portfolio optimization.
*   **Code Example**:
    ```python
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from arch import arch_model
    from statsmodels.graphics.tsaplots import plot_acf

    # Simulate data with GARCH(1,1) properties
    np.random.seed(42)
    n = 2000
    omega = 0.1
    alpha = 0.2
    beta = 0.75
    
    returns = np.zeros(n)
    variances = np.zeros(n)
    
    for t in range(1, n):
        variances[t] = omega + alpha * returns[t-1]**2 + beta * variances[t-1]
        returns[t] = np.sqrt(variances[t]) * np.random.standard_normal()
    
    returns = pd.Series(returns * 100) # Scale for better optimization

    # 1. Check for ARCH effects (autocorrelation in squared returns)
    plot_acf(returns**2, lags=30)
    plt.title('ACF of Squared Returns - Indicates ARCH effects')
    plt.show()

    # 2. Specify and fit the GARCH(1,1) model
    # p=1 (ARCH), q=1 (GARCH)
    model = arch_model(returns, vol='Garch', p=1, q=1)
    results = model.fit(disp='off')
    print(results.summary())

    # 3. Forecast volatility
    forecasts = results.forecast(horizon=5)
    print("\nForecasted Variance:")
    print(forecasts.variance.tail(1))
    
    # Plot annualized volatility forecast
    fig = results.plot(annualize='D')
    fig.set_size_inches(12, 8)
    plt.show()
    ```

---

## 4. Multivariate Time Series Models

### Vector Autoregression (VAR)
*   **Purpose**: To model the linear interdependencies among multiple time series. A VAR(p) model is a system of equations where each variable is regressed on `p` lagged values of itself and all other variables in the system. It captures bidirectional relationships.
*   **Data Requirements**: Two or more time series that are all **stationary**. If they are non-stationary, they should be differenced before modeling.
*   **Assumptions**: The relationships between the series are linear. Residuals should be white noise.
*   **Interpretation**:
    *   **Coefficients**: Show the impact of a variable's past on the current value of another (or its own). Interpretation can be complex with many variables.
    *   **Granger Causality Test**: A post-estimation test to see if past values of one series are useful in predicting another.
    *   **Impulse-Response Function (IRF)**: The primary tool for interpretation. It shows the effect of a one-time shock to one variable on the current and future values of all other variables. This traces the dynamic impact through the system.
*   **Use Cases**: Macroeconomic forecasting (e.g., modeling GDP, inflation, and interest rates together), analyzing market dynamics.
*   **Code Example**:
    ```python
    import pandas as pd
    import numpy as np
    import statsmodels.api as sm
    from statsmodels.tsa.api import VAR
    import matplotlib.pyplot as plt

    # Generate two correlated, stationary series
    np.random.seed(42)
    n_obs = 250
    # True VAR(1) process
    # x1_t = 0.5*x1_{t-1} + 0.3*x2_{t-1} + e1_t
    # x2_t = 0.2*x1_{t-1} + 0.6*x2_{t-1} + e2_t
    errors = np.random.normal(0, 1, (n_obs, 2))
    data = np.zeros((n_obs, 2))
    for t in range(1, n_obs):
        data[t, 0] = 0.5 * data[t-1, 0] + 0.3 * data[t-1, 1] + errors[t, 0]
        data[t, 1] = 0.2 * data[t-1, 0] + 0.6 * data[t-1, 1] + errors[t, 1]
    
    df = pd.DataFrame(data, columns=['Var1', 'Var2'])
    
    # All series must be stationary (data is stationary by construction here)
    
    # Select lag order (AIC is common)
    model_for_lag_selection = VAR(df)
    lag_order_results = model_for_lag_selection.select_order(maxlags=10)
    print(lag_order_results.summary())
    selected_lag = lag_order_results.aic

    # Fit the VAR model with the selected lag order
    model = VAR(df)
    results = model.fit(selected_lag)
    print("\n--- VAR Model Results ---")
    print(results.summary())

    # Generate a 10-step ahead forecast
    lagged_values = df.values[-selected_lag:]
    forecast = results.forecast(y=lagged_values, steps=10)
    print("\n--- Forecast ---")
    print(forecast)

    # Plot Impulse-Response Functions
    irf = results.irf(10)
    irf.plot(orth=False) # orth=False for simple shocks
    plt.suptitle('Impulse-Response Functions', fontsize=16)
    plt.show()
    ```

### Cointegration
*   **Purpose**: To identify a stable, long-run equilibrium relationship between two or more non-stationary time series. If a linear combination of these series is stationary, they are said to be cointegrated. This is different from correlation; two series can trend together (high correlation) but drift apart indefinitely. Cointegrated series will always revert to their common trend.
*   **Usefulness**: Cointegration is the statistical basis for pairs trading. A deviation from the long-run equilibrium (the "spread") is expected to be temporary and mean-reverting, creating a trading opportunity.
*   **Tests for Cointegration**:
    1.  **Engle-Granger Two-Step Test**:
        *   Step 1: Run a linear regression of one series on the other (`y = βx + c`).
        *   Step 2: Perform a stationarity test (like ADF) on the residuals of this regression.
        *   **H₀**: The residuals are non-stationary (no cointegration).
        *   **H₁**: The residuals are stationary (the series are cointegrated).
    2.  **Johansen Test**: A more powerful method that can detect multiple cointegrating relationships among more than two series.
        *   **Interpretation**: Compares a "trace statistic" to critical values. If the statistic is greater than the critical value, you reject the null hypothesis of `r` cointegrating relationships in favor of more than `r`. You test sequentially for r=0, r=1, etc.
*   **Code Example**:
    ```python
    import pandas as pd
    import numpy as np
    from statsmodels.tsa.stattools import coint

    # Create two non-stationary series that are cointegrated
    np.random.seed(123)
    x1 = np.random.normal(0, 1, 500).cumsum() + 100
    # x2 is a linear combination of x1 plus some stationary noise
    noise = np.random.normal(0, 2, 500)
    x2 = 0.8 * x1 + 5 + noise
    
    s1 = pd.Series(x1, name='X1')
    s2 = pd.Series(x2, name='X2')
    
    # Create two non-stationary series that are NOT cointegrated
    y1 = np.random.normal(0, 1, 500).cumsum() + 100
    y2 = np.random.normal(0, 1, 500).cumsum() + 100
    s3 = pd.Series(y1, name='Y1')
    s4 = pd.Series(y2, name='Y2')

    # Perform Engle-Granger cointegration test
    coint_result_good = coint(s1, s2)
    coint_result_bad = coint(s3, s4)

    print('--- Cointegrated Pair (X1, X2) ---')
    print(f'Test Statistic: {coint_result_good[0]:.4f}')
    print(f'p-value: {coint_result_good[1]:.4f}') # Should be low (< 0.05)
    print(f'Critical Values (1%, 5%, 10%): {coint_result_good[2]}')

    print('\n--- Non-Cointegrated Pair (Y1, Y2) ---')
    print(f'Test Statistic: {coint_result_bad[0]:.4f}')
    print(f'p-value: {coint_result_bad[1]:.4f}') # Should be high
    print(f'Critical Values (1%, 5%, 10%): {coint_result_bad[2]}')
    ```

---

## 5. Statistical Arbitrage & Pairs Trading

### Pairs Trading Strategy Overview
This is a market-neutral strategy that aims to profit from the temporary divergence of two cointegrated assets.

1.  **Formation Period**: Identify a pair of cointegrated assets (e.g., two stocks in the same sector, an ETF and a stock).
2.  **Trading Period**:
    *   Calculate the "spread" between the assets, typically `Spread = Price_A - (Hedge_Ratio * Price_B)`.
    *   Monitor the spread. When it deviates significantly from its historical mean (e.g., crosses +/- 2 standard deviations), open a position.
    *   If spread is too high: Short the outperforming asset (A) and buy the underperforming one (B).
    *   If spread is too low: Buy the underperforming asset (A) and short the outperforming one (B).
    *   Close the position when the spread reverts to its mean.

### Kalman Filter for Dynamic Hedge Ratio
*   **Purpose**: A simple linear regression to find the hedge ratio is static and sensitive to the lookback window. The Kalman Filter provides a more robust, adaptive way to estimate the hedge ratio in real-time. It updates its estimate of the "true" hedge ratio at each time step based on new price data.
*   **Usefulness**: It accounts for the possibility that the relationship between the assets (the hedge ratio) is not constant and may change over time. This can lead to more accurate spread calculations and better trade performance.
*   **Code Example**:
    ```python
    import pandas as pd
    import numpy as np
    from pykalman import KalmanFilter
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    sns.set_style('whitegrid')
    
    # --- 1. Data Generation and Kalman Filter (from your code) ---
    
    np.random.seed(123)
    x1 = np.random.normal(0, 1, 500).cumsum() + 100
    # Introduce a slight regime change to make the dynamic hedge ratio more useful
    true_hedge_ratio = np.concatenate([np.full(250, 0.8), np.full(250, 0.6)])
    noise = np.random.normal(0, 5, 500)
    x2 = true_hedge_ratio * x1 + 5 + noise
    
    y = pd.Series(x2, name='Y')
    x = pd.Series(x1, name='X')
    
    # Define the observation matrix
    obs_mat = np.vstack([x, np.ones(len(x))]).T[:, np.newaxis]
    
    # Initialize Kalman Filter
    kf = KalmanFilter(
        n_dim_obs=1,
        n_dim_state=2,
        initial_state_mean=np.zeros(2),
        initial_state_covariance=np.ones((2, 2)),
        transition_matrices=np.eye(2),
        observation_matrices=obs_mat,
        observation_covariance=1.0,
        transition_covariance=0.0001 * np.eye(2)
    )
    
    # Estimate the state (hedge ratio and intercept)
    state_means, _ = kf.filter(y.values)
    
    hedge_ratios = pd.Series(state_means[:, 0], index=x.index)
    intercepts = pd.Series(state_means[:, 1], index=x.index)
    
    # --- 2. Compute the Spread ---
    
    # The spread is the residual of the regression: Y - (beta * X + alpha)
    spread = y - (hedge_ratios * x + intercepts)
    
    # --- 3. Standardize the Spread (Z-Score) ---
    
    # We need a lookback window for the rolling mean and standard deviation
    zscore_window = 30
    rolling_mean = spread.rolling(window=zscore_window).mean()
    rolling_std = spread.rolling(window=zscore_window).std()
    
    # Calculate the Z-score
    z_score = (spread - rolling_mean) / rolling_std
    
    # --- 4. Generate Trading Signals ---
    
    # Define entry and exit thresholds for the Z-score
    entry_threshold = 2.0
    exit_threshold = 0.5 # Exit when it reverts closer to the mean
    
    # Create a DataFrame to hold all our data
    df = pd.DataFrame({
        'Y': y,
        'X': x,
        'Hedge_Ratio': hedge_ratios,
        'Spread': spread,
        'Z_Score': z_score
    })
    
    # Initialize positions column
    df['Position'] = 0
    
    # Determine entry points
    # Go short the spread when Z-score > entry_threshold
    df.loc[df['Z_Score'] > entry_threshold, 'Position'] = -1
    
    # Go long the spread when Z-score < -entry_threshold
    df.loc[df['Z_Score'] < -entry_threshold, 'Position'] = 1
    
    # Determine exit points
    # If short and Z-score crosses below exit threshold, exit
    df.loc[(df['Position'].shift(1) == -1) & (df['Z_Score'] < exit_threshold), 'Position'] = 0
    
    # If long and Z-score crosses above -exit threshold, exit
    df.loc[(df['Position'].shift(1) == 1) & (df['Z_Score'] > -exit_threshold), 'Position'] = 0
    
    # Forward fill the positions to hold them until an exit signal is generated
    df['Position'] = df['Position'].ffill().fillna(0)
    
    # Calculate the number of trades (changes in position)
    df['Trades'] = df['Position'].diff().abs()
    
    # --- 5. Simulate P&L (Backtest) ---
    
    # Calculate daily returns for each asset
    df['Y_Return'] = df['Y'].pct_change()
    df['X_Return'] = df['X'].pct_change()
    
    # Calculate the portfolio return
    # The position is on the spread:
    #   - Long spread (Position=1): Long Y, Short X (weighted by hedge ratio)
    #   - Short spread (Position=-1): Short Y, Long X (weighted by hedge ratio)
    # We need to use the previous day's position to calculate today's return
    df['Portfolio_Return'] = (
        (df['Position'].shift(1) * df['Y_Return']) -
        (df['Position'].shift(1) * df['Hedge_Ratio'].shift(1) * df['X_Return'])
    ).fillna(0)
    
    # Calculate the cumulative portfolio return (equity curve)
    df['Cumulative_Return'] = (1 + df['Portfolio_Return']).cumprod()
    
    # --- 6. Visualization and Analysis ---
    
    print(f"Strategy initiated {df['Trades'].sum()} trades.")
    
    # Plot 1: Hedge Ratio
    plt.figure(figsize=(14, 7))
    hedge_ratios.plot(label='Kalman Filter Hedge Ratio')
    plt.plot(true_hedge_ratio, color='r', linestyle='--', label='True Hedge Ratio')
    plt.title('Dynamic Hedge Ratio vs. True Hedge Ratio')
    plt.xlabel('Time')
    plt.ylabel('Hedge Ratio')
    plt.legend()
    plt.show()
    
    # Plot 2: Z-Score with Entry/Exit points
    plt.figure(figsize=(14, 7))
    df['Z_Score'].plot(label='Z-Score')
    plt.axhline(entry_threshold, color='red', linestyle='--', label='Short Entry')
    plt.axhline(-entry_threshold, color='green', linestyle='--', label='Long Entry')
    plt.axhline(exit_threshold, color='orange', linestyle='--', label='Short Exit')
    plt.axhline(-exit_threshold, color='orange', linestyle='--', label='Long Exit')
    plt.title('Spread Z-Score with Trading Thresholds')
    plt.legend()
    plt.show()
    
    # Plot 3: Equity Curve
    plt.figure(figsize=(14, 7))
    df['Cumulative_Return'].plot(label='Strategy Cumulative Return')
    plt.title('Pairs Trading Strategy Equity Curve')
    plt.xlabel('Time')
    plt.ylabel('Cumulative Return')
    plt.legend()
    plt.show()
    
    # Plot 4: Asset prices with trade markers
    fig, ax = plt.subplots(figsize=(14, 7))
    df['Y'].plot(ax=ax, label='Y', color='blue', alpha=0.7)
    df['X'].plot(ax=ax, label='X', color='black', alpha=0.7)
    
    # Add trade markers
    long_entry = df[df['Position'].diff() == 1].index
    short_entry = df[df['Position'].diff() == -1].index
    exit_trades = df[df['Position'].diff().abs() > 0 & (df['Position'] == 0)].index
    
    ax.scatter(long_entry, df.loc[long_entry, 'Y'], marker='^', color='green', s=100, label='Long Spread Entry')
    ax.scatter(short_entry, df.loc[short_entry, 'Y'], marker='v', color='red', s=100, label='Short Spread Entry')
    ax.scatter(exit_trades, df.loc[exit_trades, 'Y'], marker='x', color='orange', s=100, label='Exit')
    
    plt.title('Asset Prices with Trade Markers')
    plt.legend()
    plt.show()
    ```

### Bollinger Bands / Z-Score for Trading Signals
*   **Purpose**: To standardize the spread and generate objective entry/exit signals. Bollinger Bands are a common way to visualize this.
*   **Calculation**:
    1.  Calculate the spread: `spread = Price_Y - (hedge_ratio * Price_X)`
    2.  Calculate a rolling mean of the spread (e.g., over 20-50 periods).
    3.  Calculate a rolling standard deviation of the spread.
    4.  `Z-Score = (Current Spread - Rolling Mean) / Rolling Std Dev`
    5.  Upper Band = Rolling Mean + (Z * Rolling Std Dev)  (e.g., Z=2)
    6.  Lower Band = Rolling Mean - (Z * Rolling Std Dev)  (e.g., Z=2)
*   **Interpretation & Trading Rules**:
    *   **Entry**:
        *   When Z-Score > 2 (spread crosses upper band): Short the spread (Short Y, Long X).
        *   When Z-Score < -2 (spread crosses lower band): Long the spread (Long Y, Short X).
    *   **Exit**:
        *   When Z-Score returns to 0 (spread crosses its mean): Close the position.
*   **Code Example**:
    ```python
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    
    # Assume we have prices for Y and X, and a dynamic hedge ratio
    # Using the same data as the Kalman Filter example
    np.random.seed(123)
    x1 = pd.Series(np.random.normal(0, 1, 500).cumsum() + 100)
    noise = pd.Series(np.random.normal(0, 5, 500))
    hedge_ratio = 0.8
    x2 = hedge_ratio * x1 + 5 + noise
    
    # Calculate spread
    spread = x2 - hedge_ratio * x1
    
    # Calculate Bollinger Bands / Z-Score
    window = 30
    rolling_mean = spread.rolling(window).mean()
    rolling_std = spread.rolling(window).std()
    
    upper_band = rolling_mean + (2 * rolling_std)
    lower_band = rolling_mean - (2 * rolling_std)
    
    z_score = (spread - rolling_mean) / rolling_std

    # Plotting
    plt.figure(figsize=(14, 7))
    spread.plot(label='Spread', color='black')
    rolling_mean.plot(label='Rolling Mean', color='blue', linestyle='--')
    upper_band.plot(label='Upper Band (+2 std)', color='red')
    lower_band.plot(label='Lower Band (-2 std)', color='green')
    plt.title('Spread with Bollinger Bands')
    plt.legend()
    plt.show()

    plt.figure(figsize=(14, 4))
    z_score.plot(label='Z-Score')
    plt.axhline(2, color='red', linestyle='--')
    plt.axhline(-2, color='green', linestyle='--')
    plt.axhline(0, color='blue', linestyle='--')
    plt.title('Spread Z-Score')
    plt.legend()
    plt.show()
    ```

---

## 6. Systematic Trading & Backtesting

### Backtesting with `backtrader`
*   **Purpose**: To simulate a trading strategy on historical data to assess its performance before deploying it with real capital. `backtrader` is a popular Python framework for this.
*   **Key Components of a `backtrader` Strategy**:
    *   `__init__(self)`: The constructor. Used to initialize indicators, variables, and references to data lines.
    *   `log(self, ...)`: A helper function for logging trades and strategy status.
    *   `notify_order(self, order)`: A callback that is triggered by order status changes (submitted, completed, rejected, etc.). Essential for tracking trades.
    *   `next(self)`: The core logic of the strategy. This method is called once for each bar of data. Here, you check your conditions (e.g., Z-score > 2) and place orders (`self.buy()`, `self.sell()`).
*   **Process**:
    1.  Instantiate `bt.Cerebro()` (the "brain").
    2.  Add historical price data feeds to Cerebro.
    3.  Add the strategy class to Cerebro.
    4.  Set broker parameters (initial cash, commission).
    5.  Run `cerebro.run()` to execute the backtest.
    6.  Analyze the results (final portfolio value, plots, etc.).

### Performance Evaluation with `pyfolio`
*   **Purpose**: To generate a detailed performance analysis of a strategy's returns. It creates a "tear sheet" with numerous metrics and plots.
*   **Data Requirements**: A Pandas Series of daily (or other frequency) returns. Optionally, you can provide positions, transactions, and benchmark returns.
*   **Key Metrics & Plots**:
    *   **Cumulative Returns**: Shows the growth of the portfolio over time, often compared to a benchmark like the S&P 500.
    *   **Annualized Return**: The geometric average return per year.
    *   **Annualized Volatility**: The standard deviation of returns, annualized.
    *   **Sharpe Ratio**: A measure of risk-adjusted return (`(Return - RiskFreeRate) / Volatility`). Higher is better. A value > 1 is generally considered good.
    *   **Max Drawdown**: The largest peak-to-trough decline in portfolio value. Measures the worst-case loss.
    *   **Calmar Ratio**: `Annualized Return / abs(Max Drawdown)`. Another risk-adjusted return metric.
    *   **Sortino Ratio**: Similar to Sharpe, but only penalizes downside volatility.
*   **Usefulness**: Provides a standardized and comprehensive way to judge a strategy's historical performance, covering profitability, risk, and efficiency. It helps identify weaknesses, such as extreme drawdowns or high volatility.
*   **Code Example**:
    ```python
    import pyfolio as pf
    import pandas as pd
    import numpy as np
    
    # Generate some sample strategy returns
    np.random.seed(42)
    days = 1000
    returns = pd.Series(
        np.random.normal(0.0005, 0.01, days),
        index=pd.date_range('2018-01-01', periods=days)
    ).cumsum().diff().fillna(0) # Ensure returns are stationary around a mean
    returns.name = 'Strategy'

    # Generate sample benchmark returns
    benchmark_rets = pd.Series(
        np.random.normal(0.0004, 0.008, days),
        index=pd.date_range('2018-01-01', periods=days)
    ).cumsum().diff().fillna(0)
    benchmark_rets.name = 'Benchmark'
    
    # Create a full tear sheet
    # This will generate a large report with many plots and tables in a Jupyter environment
    # In a script, it won't display plots but will run the calculations.
    pf.create_full_tear_sheet(returns, benchmark_rets=benchmark_rets)
    
    # To get specific stats:
    perf_stats = pf.timeseries.perf_stats(returns)
    print(perf_stats)
    ```