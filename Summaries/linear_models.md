Here is a comprehensive study guide summarizing the provided files, designed for an online assessment.

# Quantitative Finance & Machine Learning Study Guide

This guide covers key techniques in quantitative finance, from feature engineering and factor modeling to predictive modeling using linear and logistic regression. Each section provides a summary of the method, its purpose, data requirements, assumptions, interpretation of results, and self-contained Python code examples.

## Part 1: Data Preparation & Feature Engineering

Before building any model, it's crucial to prepare the data and engineer meaningful features (alpha factors). This process involves cleaning data, selecting a relevant universe of assets, and calculating indicators that may predict future returns.

### 1.1. Universe Selection: Dollar Volume Ranking

*   **Usefulness:** To ensure models are trained on liquid stocks that can be realistically traded. Illiquid stocks have noisy price data and high transaction costs.
*   **Method:**
    1.  Calculate the daily dollar volume for each stock (`close_price * volume`).
    2.  Compute a rolling average of the dollar volume (e.g., 21-day/1-month average) to smooth out daily fluctuations.
    3.  On each day, rank all stocks based on their rolling average dollar volume.
    4.  Select the top `N` stocks (e.g., top 100) for the model universe.
*   **Code:**

    ```python
    import pandas as pd
    import numpy as np

    # Assume 'prices' is a DataFrame with MultiIndex ('ticker', 'date')
    # and columns ['close', 'volume']
    
    # prices = pd.read_hdf('data.h5', 'some_key') # Example loading
    
    # 1. Calculate Dollar Volume
    prices['dollar_vol'] = prices[['close', 'volume']].prod(axis=1)

    # 2. Compute 1-month rolling average
    # The .values is used to assign back correctly with a MultiIndex
    prices['dollar_vol_1m'] = (prices.dollar_vol
                              .groupby(level='ticker')
                              .rolling(window=21)
                              .mean()).values

    # 3. Rank stocks daily
    prices['dollar_vol_rank'] = (prices.groupby(level='date')
                                 .dollar_vol_1m
                                 .rank(ascending=False))
    
    # 4. Filter for the top 100 most liquid stocks
    top_100_liquid = prices[prices.dollar_vol_rank < 100]
    print(top_100_liquid.head())
    ```

### 1.2. Technical Indicators (Alpha Factors)

These are calculations based on historical price and volume data used to predict future price movements.

#### Relative Strength Index (RSI)
*   **Usefulness:** A momentum oscillator that measures the speed and change of price movements. It identifies overbought or oversold conditions.
*   **Interpretation:**
    *   RSI > 70: Stock is considered overbought and may be due for a price correction (negative signal).
    *   RSI < 30: Stock is considered oversold and may be due for a rebound (positive signal).
*   **Data Required:** A time series of closing prices.

#### Bollinger Bands® (BBands)
*   **Usefulness:** Measures market volatility and identifies overbought/oversold conditions relative to a moving average.
*   **Interpretation:**
    *   The bands widen with increasing volatility and narrow with decreasing volatility.
    *   Prices near the upper band may indicate an overbought condition.
    *   Prices near the lower band may indicate an oversold condition.
    *   The features are often engineered as the log-transformed distance from the price to the band, e.g., `log(1 + (price - lower_band) / price)`.

#### Average True Range (ATR)
*   **Usefulness:** A measure of market volatility. It does not indicate price direction, but rather the degree of price movement.
*   **Interpretation:** High ATR values indicate high volatility, and low ATR values indicate low volatility. Often standardized (z-scored) for use as a feature.

#### Moving Average Convergence Divergence (MACD)
*   **Usefulness:** A trend-following momentum indicator that shows the relationship between two moving averages of a security’s price.
*   **Interpretation:**
    *   The MACD line crossing above the signal line is a bullish signal.
    *   The MACD line crossing below the signal line is a bearish signal.
    *   The raw MACD value is often standardized for use as a feature.

*   **Code for Technical Indicators:**
    (Requires the `talib-binary` library: `pip install talib-binary`)
Of course. Here is the code example, modified to include the specific transformations used in the notebooks to create the final model-ready features.

Each transformation is designed to convert the raw indicator into a more stable and informative signal for a machine learning model.

```python
import pandas as pd
import numpy as np
# You may need to install talib-binary: pip install talib-binary
from talib import RSI, BBANDS, ATR, MACD

# --- Create Sample Data for a Runnable Example ---
# This simulates the 'prices' DataFrame from the notebooks
dates = pd.to_datetime(pd.date_range('2020-01-01', periods=100))
tickers = ['AAPL', 'GOOG']
index = pd.MultiIndex.from_product([tickers, dates], names=['ticker', 'date'])

# Generate some plausible price data
data = np.random.randn(200, 4).cumsum(axis=0) + 50
prices = pd.DataFrame(data, index=index, columns=['open', 'high', 'low', 'close'])
# Ensure high is the highest and low is the lowest for ATR
prices['high'] = prices[['open', 'close']].max(axis=1) + np.random.uniform(0, 1, 200)
prices['low'] = prices[['open', 'close']].min(axis=1) - np.random.uniform(0, 1, 200)
# --- End of Sample Data Creation ---


# Group by ticker to apply indicators to each stock series individually
grouped_prices = prices.groupby(level='ticker')

# 1. Relative Strength Index (RSI)
# Transformation: None. The raw RSI value is used directly as a feature.
# Its scale (0-100) is already well-defined.
prices['rsi'] = grouped_prices['close'].apply(RSI).droplevel(0)


# 2. Bollinger Bands (BBands)
# Transformation: Calculate the log-transformed relative distance of the
# close price to the upper and lower bands. This normalizes the signal
# across stocks with different price levels and volatilities.
def compute_bb_features(close_prices):
    # Get raw bands
    upper, middle, lower = BBANDS(close_prices, timeperiod=20)

    # Calculate the feature as log(1 + distance)
    # np.log1p(x) is equivalent to np.log(1+x) but more numerically stable
    bb_high = np.log1p(upper.sub(close_prices).div(upper))
    bb_low = np.log1p(close_prices.sub(lower).div(close_prices))

    return pd.DataFrame({'bb_high_feature': bb_high, 'bb_low_feature': bb_low}, index=close_prices.index)

bb_features_df = grouped_prices['close'].apply(compute_bb_features).droplevel(0)
prices = prices.join(bb_features_df)


# 3. Average True Range (ATR)
# Transformation: Standardize the ATR using a Z-score. This measures
# how the current volatility compares to its historical average for that stock.
def compute_standardized_atr(stock_data):
    # Get raw ATR
    raw_atr = ATR(stock_data.high, stock_data.low, stock_data.close, timeperiod=14)
    # Standardize (Z-Score): (value - mean) / std_dev
    atr_zscore = raw_atr.sub(raw_atr.mean()).div(raw_atr.std())
    return atr_zscore

prices['atr_zscore'] = grouped_prices.apply(compute_standardized_atr).droplevel(0)


# 4. Moving Average Convergence Divergence (MACD)
# Transformation: Standardize the MACD line using a Z-score. This converts
# the absolute momentum signal into a relative signal, showing how strong
# the current momentum is compared to the stock's own history.
def compute_standardized_macd(close_prices):
    # MACD returns macd, macdsignal, macdhist. We only need the first.
    macd_line = MACD(close_prices)[0]
    # Standardize (Z-Score)
    macd_zscore = (macd_line - np.mean(macd_line)) / np.std(macd_line)
    return macd_zscore

prices['macd_zscore'] = grouped_prices['close'].apply(compute_standardized_macd).droplevel(0)


# --- Display the final, transformed features ---
final_features = ['rsi', 'bb_high_feature', 'bb_low_feature', 'atr_zscore', 'macd_zscore']
print("Final Transformed Features Ready for Modeling:")
print(prices[final_features].dropna().head())

# To see the difference, let's look at one stock
print("\nExample for ticker 'AAPL':")
print(prices.loc['AAPL', final_features].dropna().head())
```

### Breakdown of the Transformations:

1.  **RSI (`rsi`)**:
    *   **Change:** No change. The raw 0-100 value is kept as is.
    *   **Reason:** It's already an oscillator with a fixed range, making it a naturally scaled feature.

2.  **Bollinger Bands (`bb_high_feature`, `bb_low_feature`)**:
    *   **Change:** Instead of just outputting the upper and lower band values, we now calculate `log(1 + distance_to_band / price)`.
    *   **Reason:** This feature measures *how close* the price is to the band in relative, percentage terms, which is a much more comparable signal across different stocks than the raw price distance. The `log1p` transform helps stabilize the variance.

3.  **ATR (`atr_zscore`)**:
    *   **Change:** The raw ATR value is converted into a Z-score (`(value - mean) / std_dev`).
    *   **Reason:** A raw ATR of $2.50 for a $500 stock is low volatility, but for a $10 stock, it's extremely high. The Z-score tells us if the current volatility is high *for that specific stock's history*, making it a standardized, comparable feature.

4.  **MACD (`macd_zscore`)**:
    *   **Change:** The raw MACD line is also converted into a Z-score.
    *   **Reason:** Similar to ATR, the absolute value of the MACD depends on the stock's price level. The Z-score transforms it into a signal of how strong the current momentum is relative to the stock's historical momentum. A value of +2.0 would mean the current bullish momentum is two standard deviations above its average.

### 1.3. Momentum & Target Features

#### Lagged & Forward Returns
*   **Usefulness:** Past returns (momentum) are common predictive features. Future returns are the target variable we want to predict.
*   **Method:**
    *   **Lagged Returns (Features):** Use `.pct_change(period)` to calculate historical returns over various periods (e.g., 1, 5, 21 days). These are then shifted forward in time so that at time `t`, we use returns from `t-period` to `t`.
    *   **Forward Returns (Target):** Use `.pct_change(period).shift(-period)` to calculate the return from time `t` to `t+period`. This is what the model at time `t` will try to predict.
*   **Important:**
    *   **Winsorization:** Extreme outliers in returns can skew the model. Capping returns at a certain percentile (e.g., 1st and 99th) is a common practice called winsorizing.
*   **Code:**

    ```python
    import pandas as pd
    import numpy as np
    
    # --- Create Sample Data for a Runnable Example ---
    dates = pd.to_datetime(pd.date_range('2020-01-01', periods=100))
    tickers = ['AAPL', 'GOOG']
    index = pd.MultiIndex.from_product([tickers, dates], names=['ticker', 'date'])
    data = np.random.randn(200, 1) / 100 + 1.0001
    prices = pd.DataFrame(data.cumprod(axis=0) * 100, index=index, columns=['close'])
    # --- End of Sample Data Creation ---
    
    
    lags = [1, 5, 21, 63]
    q = 0.01 # For winsorization
    
    for lag in lags:
        # This is the full, correct transformation pipeline
        prices[f'return_{lag}d'] = (prices.groupby(level='ticker').close
                                    .pct_change(lag)
                                    # Winsorize the raw period return to handle outliers
                                    .pipe(lambda x: x.clip(lower=x.quantile(q),
                                                           upper=x.quantile(1 - q)))
                                    # Step 1: Convert return to a growth factor (e.g., 0.05 -> 1.05)
                                    .add(1)
                                    # Step 2: Find the geometric average daily growth factor
                                    # This is the key normalization step.
                                    .pow(1 / lag)
                                    # Step 3: Convert the daily growth factor back to a daily return
                                    .sub(1)
                                    )
    
    # The target returns are NOT normalized because they are the raw outcomes we want to predict.
    forward_horizons = [1, 5, 21]
    for horizon in forward_horizons:
        prices[f'target_{horizon}d'] = (prices.groupby(level='ticker').close
                                        .pct_change(horizon)
                                        .shift(-horizon))
    
    
    print("Normalized Lagged Return Features:")
    print(prices[['return_1d', 'return_5d', 'return_21d']].dropna().head())
    print("\nRaw Target Return (for comparison):")
    print(prices[['target_5d']].dropna().head())
    ```

## Part 2: Linear Regression Models

Linear regression models the relationship between features (X) and a continuous target variable (y).

### 2.1. OLS for Statistical Inference (`statsmodels`)

*   **Usefulness:** Used to understand and quantify the statistical relationship between variables. It's focused on inference (which variables are significant and what is their impact?) rather than just prediction.
*   **Assumptions:**
    1.  **Linearity:** The relationship between X and y is linear.
    2.  **Independence:** Residuals are independent of each other (no autocorrelation).
    3.  **Homoscedasticity:** Residuals have constant variance.
    4.  **Normality:** Residuals are normally distributed.
*   **Interpretation of `statsmodels` OLS Summary:**
    *   `R-squared`: Percentage of variance in `y` explained by `X`. Higher is better.
    *   `Adj. R-squared`: R-squared adjusted for the number of features. Better for comparing models with different numbers of features.
    *   `coef`: The estimated coefficient for each feature. For a one-unit increase in the feature, `y` is expected to increase by the `coef` amount, holding all else constant.
    *   `P>|t|` (p-value): The probability of observing the relationship by chance. A p-value < 0.05 is typically used to declare a feature "statistically significant".
    *   `Durbin-Watson`: Tests for autocorrelation in residuals. A value around 2.0 suggests no autocorrelation.
    *   `Jarque-Bera`: Tests for normality of residuals. A high p-value (`Prob(JB)`) suggests residuals are normally distributed.
    *   `Cond. No.` (Condition Number): Tests for multicollinearity. A value > 30 can indicate serious multicollinearity issues.
*   **Code:**

    ```python
    import pandas as pd
    import numpy as np
    import statsmodels.api as sm

    # Generate sample data
    X1 = np.random.rand(100)
    X2 = np.random.rand(100)
    y = 5 + 3 * X1 - 2 * X2 + np.random.randn(100)
    X = pd.DataFrame({'X1': X1, 'X2': X2})

    # Add a constant (intercept) to the features
    X_with_const = sm.add_constant(X)

    # Create and fit the OLS model
    model = sm.OLS(y, X_with_const)
    results = model.fit()

    # Print the summary
    print(results.summary())
    ```

### 2.2. Linear Models for Prediction (`scikit-learn`)

*   **Usefulness:** Focused on making accurate predictions on unseen data. `scikit-learn` is optimized for this workflow, especially with cross-validation and regularization.

#### Time Series Cross-Validation
*   **Problem:** Standard cross-validation shuffles data randomly, which destroys the temporal order in time-series data. This leads to **lookahead bias**, where the model is trained on future data to predict the past, resulting in overly optimistic performance estimates.
*   **Solution:** Use a rolling-window or expanding-window approach. The `MultipleTimeSeriesCV` class implements this by creating splits where the training set always precedes the test set.

*   **Code for `MultipleTimeSeriesCV`:**

    ```python
    X = np.random.randn(12, 2)
    y = np.random.randint(0, 2, 12)
    tscv = TimeSeriesSplit(n_splits=3, test_size=2)
    for i, (train_index, test_index) in enumerate(tscv.split(X)):
        print(f"Fold {i}:")
        print(f"  Train: index={train_index}")
        print(f"  Test:  index={test_index}")
    ```

#### Regularization: Ridge (L2) & Lasso (L1)
*   **Usefulness:** Techniques to prevent overfitting and improve model generalization, especially when there are many features or high multicollinearity.
*   **Ridge Regression (L2 Penalty):**
    *   Adds a penalty equal to the *square* of the magnitude of coefficients.
    *   Shrinks coefficients towards zero, but does not set them exactly to zero.
    *   Good for handling multicollinearity.
*   **Lasso Regression (L1 Penalty):**
    *   Adds a penalty equal to the *absolute value* of the magnitude of coefficients.
    *   Can shrink some coefficients to exactly zero, effectively performing **feature selection**.
    *   Useful when you believe many features are irrelevant.
*   **Hyperparameter:** `alpha` controls the strength of the penalty. It must be tuned via cross-validation.

#### Evaluation Metrics for Prediction
*   **Root Mean Squared Error (RMSE):** Measures the average magnitude of the errors. It's in the same units as the target variable. Lower is better.
*   **Information Coefficient (IC):** Spearman's Rank Correlation between predictions and actuals. It measures the monotonic relationship (rank ordering) and is insensitive to scale. Ranges from -1 to 1. An average IC > 0.02 is often considered good in finance.

*   **Code for Predictive Modeling with Ridge:**

    ```python
    import pandas as pd
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import TimeSeriesSplit
    from scipy.stats import spearmanr
    
    # ---- Step 1: Generate sample time series data ----
    
    np.random.seed(42)
    n_obs = 300  # total observations (~1 year of trading days)
    n_features = 5
    
    # Create a date index (business days)
    dates = pd.date_range(start="2023-01-01", periods=n_obs, freq="B")
    
    # Simulate features (e.g., technical indicators, signals)
    X = pd.DataFrame(
        np.random.randn(n_obs, n_features).cumsum(axis=0),  # add temporal structure
        index=dates,
        columns=[f"feature_{i}" for i in range(1, n_features + 1)]
    )
    
    # Simulate target as a noisy linear combination of features with lag
    lookahead = 5
    target = f"target_{lookahead}d"
    
    # Create a synthetic relationship with noise
    true_weights = np.array([0.3, -0.2, 0.1, 0.05, -0.15])
    y_values = (X @ true_weights).shift(-lookahead) + np.random.normal(0, 0.5, n_obs)
    y = pd.DataFrame({target: y_values}, index=dates)
    
    # Drop the last few rows (where target is NaN due to shift)
    X = X.iloc[:-lookahead]
    y = y.iloc[:-lookahead]
    
    # ---- Step 2: Time series cross-validation setup ----
    
    cv = TimeSeriesSplit(
        n_splits=5,
        max_train_size=126,  # ~6 months
        test_size=21,        # ~1 month
        gap=lookahead
    )
    
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ])
    
    predictions, actuals = [], []
    
    # ---- Step 3: Cross-validation loop ----
    
    for train_idx, test_idx in cv.split(X):
        X_train, y_train = X.iloc[train_idx], y[target].iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y[target].iloc[test_idx]
    
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
    
        predictions.extend(y_pred)
        actuals.extend(y_test)
    
    # ---- Step 4: Evaluation ----
    
    rmse = np.sqrt(np.mean((np.array(actuals) - np.array(predictions)) ** 2))
    ic, p_val = spearmanr(actuals, predictions)
    
    print(f"Overall RMSE: {rmse:.4f}")
    print(f"Overall Information Coefficient (IC): {ic:.3f}")
    ```

## Part 3: Factor Models & Evaluation

### 3.1. Fama-Macbeth Regression

*   **Usefulness:** A two-stage method to estimate risk premia associated with risk factors (like size, value, momentum). It addresses the issue of cross-sectional correlation in residuals, which biases standard errors in a simple pooled OLS.
*   **Application:**
    1.  **Stage 1 (Time-Series Regressions):** For each of the `N` assets (or portfolios), run a time-series regression of its excess returns against the risk factors. This yields `N` sets of factor loadings (betas), which measure each asset's sensitivity to the factors.
    2.  **Stage 2 (Cross-Sectional Regressions):** For each of the `T` time periods, run a single cross-sectional regression of all asset excess returns for that period against their betas (estimated in Stage 1). This yields `T` sets of coefficients, which are the estimated risk premia (`lambdas`) for each factor in each period.
*   **Interpretation:**
    *   The final risk premium for a factor is the time-series average of the `T` estimated `lambdas`.
    *   The t-statistic for this average premium (calculated using the time-series standard deviation of the lambdas) tells us if the risk factor has historically earned a statistically significant premium. A positive, significant premium suggests that exposure to this factor has been rewarded.
*   **Code:**

    ```python
    import pandas as pd
    import statsmodels.api as sm
    from linearmodels.asset_pricing import LinearFactorModel

    # Assume ff_portfolio_data are T x N excess returns of N portfolios
    # Assume ff_factor_data are T x K excess returns of K factors
    
    # ff_portfolio_data, ff_factor_data = load_fama_french_data()

    # --- Manual Two-Stage Implementation ---
    # Stage 1: Get Betas
    betas = []
    for portfolio in ff_portfolio_data:
        model1 = sm.OLS(ff_portfolio_data[portfolio], 
                        sm.add_constant(ff_factor_data)).fit()
        betas.append(model1.params.drop('const'))
    betas = pd.DataFrame(betas, index=ff_portfolio_data.columns, columns=ff_factor_data.columns)

    # Stage 2: Get Lambdas (Risk Premia)
    lambdas = []
    for period in ff_portfolio_data.index:
        # Note: In practice, the intercept is often omitted in stage 2
        model2 = sm.OLS(ff_portfolio_data.loc[period], betas).fit()
        lambdas.append(model2.params)
    lambdas = pd.DataFrame(lambdas, index=ff_portfolio_data.index)

    # Final Results
    avg_risk_premia = lambdas.mean()
    t_stats = avg_risk_premia / (lambdas.std() / np.sqrt(len(lambdas)))
    print("Average Risk Premia:\n", avg_risk_premia)
    print("\nT-statistics:\n", t_stats)


    # --- Using `linearmodels` library (Recommended) ---
    mod = LinearFactorModel(portfolios=ff_portfolio_data, factors=ff_factor_data)
    res = mod.fit()
    print("\nResults from linearmodels:\n", res)
    ```

### 3.2. Alpha Signal Evaluation (Alphalens Replication)

*   **Usefulness:** To rigorously test whether a predictive signal (alpha factor) has predictive power for future returns.
*   **Key Concepts:**
    *   **Information Coefficient (IC):** The primary measure of skill. A positive mean IC indicates the signal is predictive.
    *   **Quantile Analysis:** A good signal should have a monotonic relationship with future returns. The portfolio of stocks with the highest factor values (top quantile) should have the highest future returns, and the lowest quantile should have the lowest returns.
*   **Replicating Core Alphalens Analysis in pure Python/Pandas:**

    ```python
    import pandas as pd
    import numpy as np

    def analyze_alpha_signal(factor_data, forward_returns):
        """
        Performs a basic analysis of an alpha factor.

        Args:
            factor_data (pd.Series): MultiIndex ('date', 'symbol'), values are the factor scores.
            forward_returns (pd.Series): MultiIndex ('date', 'symbol'), values are fwd returns.
        
        Returns:
            dict: A dictionary containing analysis results.
        """
        # Align factor and returns data
        df = pd.DataFrame({'factor': factor_data, 'return': forward_returns}).dropna()
        
        # --- 1. Information Coefficient (IC) Analysis ---
        def calculate_daily_ic(group):
            # Spearman correlation for each day
            return spearmanr(group['factor'], group['return'])[0]

        daily_ic = df.groupby(level='date').apply(calculate_daily_ic)
        mean_ic = daily_ic.mean()
        ic_std_err = daily_ic.std() / np.sqrt(len(daily_ic))
        ic_t_stat = mean_ic / ic_std_err

        # --- 2. Quantile Analysis ---
        def assign_quantiles(group, n_quantiles=5):
            return pd.qcut(group['factor'], q=n_quantiles, labels=False, duplicates='drop') + 1

        df['quantile'] = df.groupby(level='date').apply(assign_quantiles)
        
        # Calculate mean return per quantile
        quantile_returns = df.groupby('quantile')['return'].mean()

        return {
            'mean_ic': mean_ic,
            'ic_t_stat': ic_t_stat,
            'quantile_returns': quantile_returns,
            'daily_ic_series': daily_ic
        }

    # --- Example Usage ---
    # Assume 'predictions' is a Series of model predictions (our factor)
    # Assume 'fwd_returns_5d' is a Series of 5-day forward returns
    
    # analysis = analyze_alpha_signal(predictions, fwd_returns_5d)
    # print(f"Mean Daily IC: {analysis['mean_ic']:.4f}")
    # print(f"IC T-statistic: {analysis['ic_t_stat']:.2f}")
    # print("\nMean Return by Quantile:")
    # print(analysis['quantile_returns'])
    ```
*   **Interpretation of Replication Results:**
    *   `mean_ic`: The average daily rank correlation. Positive values are good.
    *   `ic_t_stat`: If > 2, the IC is statistically significant.
    *   `quantile_returns`: This series should be monotonic. For a positive signal, quantile 5 should have a higher mean return than quantile 4, and so on. This proves the signal can be used to sort stocks effectively.

## Part 4: Logistic Regression for Classification

*   **Usefulness:** Used when the target variable is categorical (binary). In finance, this is often used to predict the *direction* of a price move (up or down) rather than its magnitude.
*   **Model:** It predicts the probability of an outcome belonging to a class. It uses a logistic (sigmoid) function to squeeze the output of a linear equation to be between 0 and 1.
*   **Target Variable:** Must be binary (0 or 1). For example, `target = (forward_return > 0).astype(int)`.
*   **Evaluation Metric:**
    *   **ROC AUC Score (Area Under the Receiver Operating Characteristic Curve):** Measures the ability of the model to distinguish between classes.
        *   `AUC = 1`: Perfect classifier.
        *   `AUC = 0.5`: No better than random guessing.
        *   `AUC < 0.5`: Worse than random guessing (predictions are inverted).
*   **Hyperparameter:** `C` is the inverse of regularization strength (similar to `1/alpha` in Ridge/Lasso). High `C` means less regularization. It must be tuned via cross-validation.
*   **Code:**

    ```python
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import roc_auc_score
    import numpy as np

    # Assume X is prepared features DataFrame
    # Assume y_cont is a continuous returns target Series
    # Assume MultipleTimeSeriesCV class is defined

    # Create binary target
    lookahead = 1
    y = (y_cont[f'target_{lookahead}d'] > 0).astype(int)

    # Setup CV
    cv = MultipleTimeSeriesCV(n_splits=50, 
                              train_period_length=126,
                              test_period_length=21,
                              lookahead=lookahead)
    
    # Build pipeline
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(C=1.0, random_state=42)) # Start with C=1.0
    ])

    scores = []
    for train_idx, test_idx in cv.split(X):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

        # Skip folds with only one class
        if len(np.unique(y_test)) < 2:
            continue

        pipe.fit(X_train, y_train)
        # Use predict_proba for AUC score
        y_prob = pipe.predict_proba(X_test)[:, 1] # Probability of class 1
        
        auc = roc_auc_score(y_test, y_prob)
        scores.append(auc)

    print(f"Mean ROC AUC Score across all folds: {np.mean(scores):.4f}")
    ```