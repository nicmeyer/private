```
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from arch import arch_model (pip install arch)

from statsmodels.tsa.api import VAR
model = VAR(df)

from statsmodels.tsa.stattools import coint
coint_result_good = coint(s1, s2)

from pykalman import KalmanFilter (pip install pykalman)

from scipy.stats import normaltest # test for normality
```

# Python Library Quick Reference for Quantitative Finance

This guide provides a quick reference for common libraries and functions used in quantitative analysis and modeling, focusing on their import, instantiation, and subsequent use for inference or analysis.

---

### `statsmodels`

#### Ordinary Least Squares (OLS) for Inference

*   **Import:**
    ```python
    import statsmodels.api as sm
    ```

*   **How it's called:**
    ```python
    # X should be a pandas DataFrame of features, y a pandas Series of the target
    # sm.add_constant is crucial for including an intercept in the model
    X_with_const = sm.add_constant(X)
    model = sm.OLS(y, X_with_const)
    results = model.fit()
    ```

*   **Inference & Follow-up:**
    ```python
    # Print a detailed statistical summary
    print(results.summary())

    # Get model parameters (coefficients)
    coefficients = results.params

    # Get p-values for statistical significance
    p_values = results.pvalues

    # Get R-squared value
    r_squared = results.rsquared

    # Get predictions
    predictions = results.predict(X_with_const)

    # Get residuals (errors)
    residuals = results.resid
    ```

#### Logistic Regression for Classification

*   **Import:**
    ```python
    import statsmodels.api as sm
    ```

*   **How it's called:**
    ```python
    # y_binary should be a pandas Series containing only 0s and 1s
    X_with_const = sm.add_constant(X)
    model = sm.Logit(y_binary, X_with_const)
    results = model.fit()
    ```

*   **Inference & Follow-up:**
    ```python
    # Print a summary including Pseudo R-squ. and Log-Likelihood
    print(results.summary())

    # Get coefficients
    coefficients = results.params

    # Get predicted probabilities
    probabilities = results.predict(X_with_const)
    ```

#### Autocorrelation Plot for Residual Analysis

*   **Import:**
    ```python
    from statsmodels.graphics.tsaplots import plot_acf
    ```
*   **How it's called:**
    ```python
    # 'residuals' is a time-series of model errors
    plot_acf(residuals, lags=20)
    plt.show() # Requires matplotlib
    ```
*   **Inference & Follow-up:**
    *   Look for bars that extend beyond the shaded confidence interval. Significant bars at non-zero lags indicate autocorrelation in the residuals, which violates a key OLS assumption.

---

### `scikit-learn`

#### Linear Regression for Prediction

*   **Import:**
    ```python
    from sklearn.linear_model import LinearRegression
    ```
*   **How it's called:**
    ```python
    # X is a numpy array or pandas DataFrame of features, y is the target
    model = LinearRegression()
    model.fit(X, y)
    ```
*   **Inference & Follow-up:**
    ```python
    # Get the intercept (beta_0)
    intercept = model.intercept_

    # Get the coefficients (beta_1, beta_2, ...)
    coefficients = model.coef_

    # Make predictions on new data
    predictions = model.predict(X_new)

    # Get the R-squared score
    score = model.score(X, y)
    ```

#### Ridge (L2) and Lasso (L1) Regression

*   **Import:**
    ```python
    from sklearn.linear_model import Ridge, Lasso
    ```
*   **How it's called:**
    ```python
    # alpha is the regularization strength (hyperparameter)
    ridge_model = Ridge(alpha=1.0)
    ridge_model.fit(X, y)

    lasso_model = Lasso(alpha=0.1)
    lasso_model.fit(X, y)
    ```
*   **Inference & Follow-up:**
    *   Same as `LinearRegression` (`.coef_`, `.intercept_`, `.predict()`).
    *   The primary purpose is prediction on unseen data. The `alpha` parameter is typically tuned using cross-validation to find the optimal value that minimizes test error. For Lasso, check `.coef_` to see which features were set to zero.

#### Logistic Regression for Classification

*   **Import:**
    ```python
    from sklearn.linear_model import LogisticRegression
    ```
*   **How it's called:**
    ```python
    # C is the inverse of regularization strength
    # y_binary contains 0s and 1s
    model = LogisticRegression(C=1.0, solver='liblinear')
    model.fit(X, y_binary)
    ```
*   **Inference & Follow-up:**
    ```python
    # Predict class labels (0 or 1)
    class_predictions = model.predict(X_new)

    # Predict class probabilities [prob_of_0, prob_of_1]
    prob_predictions = model.predict_proba(X_new)

    # Get the probability of the positive class (1)
    positive_class_prob = prob_predictions[:, 1]

    # Get coefficients and intercept
    coefficients = model.coef_
    intercept = model.intercept_
    ```

#### Preprocessing & Pipelines

*   **Import:**
    ```python
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    ```
*   **How it's called:**
    ```python
    # Create a sequence of steps: first scale the data, then fit the model
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', Ridge(alpha=1.0))
    ])
    
    # Fit the entire pipeline on the data
    pipeline.fit(X_train, y_train)
    ```
*   **Inference & Follow-up:**
    ```python
    # Predict using the entire pipeline
    predictions = pipeline.predict(X_test)

    # Access steps within the pipeline
    fitted_model = pipeline.named_steps['model']
    coefficients = fitted_model.coef_
    ```
---

### `linearmodels`

#### Fama-Macbeth Regression

*   **Import:**
    ```python
    from linearmodels.asset_pricing import LinearFactorModel
    ```
*   **How it's called:**
    ```python
    # 'portfolios' is a T x N DataFrame of asset excess returns
    # 'factors' is a T x K DataFrame of factor returns
    model = LinearFactorModel(portfolios=portfolios, factors=factors)
    results = model.fit()
    ```
*   **Inference & Follow-up:**
    ```python
    # Print the full Fama-Macbeth results summary
    print(results)

    # Get the estimated risk premia (lambdas)
    risk_premia = results.params

    # Get the t-statistics for the risk premia
    t_stats = results.tstats

    # Get factor betas from the first stage regression
    betas = results.betas
    ```
---

### `scipy.stats`

#### Spearman Rank Correlation (for Information Coefficient)

*   **Import:**
    ```python
    from scipy.stats import spearmanr
    ```
*   **How it's called:**
    ```python
    # 'predictions' and 'actuals' are array-like (e.g., pandas Series, numpy array)
    ic, p_value = spearmanr(predictions, actuals)
    ```
*   **Inference & Follow-up:**
    *   `ic` (Information Coefficient) measures the rank correlation. A value close to 1 indicates strong positive rank correlation, while -1 indicates strong negative rank correlation. 0 indicates no rank correlation.
    *   `p_value` indicates the statistical significance of the correlation.

---

### `pandas_datareader`

#### Fetching Fama-French Data

*   **Import:**
    ```python
    import pandas_datareader.data as web
    ```
*   **How it's called:**
    ```python
    # Specify the dataset name and data source
    # The result is a dictionary of DataFrames
    ff_data = web.DataReader('F-F_Research_Data_5_Factors_2x3',
                             'famafrench',
                             start='2010', end='2023')[0]
    ```
*   **Inference & Follow-up:**
    *   The returned DataFrame contains the factor data, typically indexed by date. It can be used directly as the `factors` input for the `LinearFactorModel`.

---

### `alphalens` (Third-Party)

#### Factor Tear Sheet Analysis

*   **Import:**
    ```python
    from alphalens.tears import create_summary_tear_sheet
    from alphalens.utils import get_clean_factor_and_forward_returns
    ```
*   **How it's called:**
    ```python
    # 'factor' is a pd.Series with MultiIndex ('date', 'asset')
    # 'prices' is a pd.DataFrame with columns as assets and index as dates
    factor_data = get_clean_factor_and_forward_returns(factor=my_alpha_factor,
                                                       prices=trade_prices,
                                                       quantiles=5,
                                                       periods=(1, 5, 10))
                                                       
    create_summary_tear_sheet(factor_data)
    ```
*   **Inference & Follow-up:**
    *   The function generates a series of plots and tables.
    *   **Mean IC:** Check the mean Information Coefficient table for positive values and significant t-stats.
    *   **Quantile Analysis:** Examine the "Mean Return by Quantile" plot for a monotonic trend (top quantile should have highest returns, bottom should have lowest).
    *   **Turnover:** Look at factor rank autocorrelation to understand how quickly the signal changes.