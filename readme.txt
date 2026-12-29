EXPLANATORY SYSTEM OVERVIEW - QuantTradingApp
==============================================

GENERAL FLOW
------------

config/settings.py
        |
        v
Market_Data_Feed.py
Downloads OHLCV and Euribor data
        |
        v
Returns and indicators
RSI, Euribor, DDN, Sharpe/correlation
        |
        v
WalkForwardTraining.py
Walk-forward training
        |
        v
Optimized parameters
trained_models/params_train.csv
config/training_settings.json
        |
        v
Strategy.py
Combined Markowitz systems
        |
        v
Portfolio weights and target positions
        |
        v
Exposure and volatility constraints
        |
        v
Sequential backtest
Backtest_Class.py
        |
        +---------------------------+
        v                           v
Streamlit app.py              trading_bot.py
Visualization                  Telegram notifications


1. CONFIGURATION
----------------

The main configuration is stored in config/settings.py.

Included assets:
- ES=F: S&P 500 futures.
- NQ=F: Nasdaq futures.
- GC=F: gold futures.
- CL=F: oil futures.
- EURUSD=X: EUR/USD exchange rate.
- BTC-USD: bitcoin.
- cash: cash balance remunerated according to Euribor.

General configuration:
- Training start date: 1996-01-01.
- Trading data start date: 2017-01-01.
- Additional horizon for position estimation: add_days = 5.
- Volatility target: approximately 11%.
- Maximum exposure: 2.5.
- Maximum of 6 contracts in the current trading configuration.
- Per-asset commissions, multipliers and margin rates.

Derived configurations are loaded from:
- config/training_settings.json after training.
- config/trading_settings.py by the application or bot.


2. DATA
-------

Market_Data_Feed.py contains the Data and Indicators classes.

DATA

The Data class performs the following tasks:
- Downloads prices from Yahoo Finance.
- Uses historical local CSV files when needed.
- Keeps Open, High, Low, Close and volume fields.
- Removes duplicate indexes and missing values.
- Reindexes and fills data from markets with different calendars.
- Aligns the one-year Euribor series with asset prices.
- Builds the daily return of each asset.
- Calculates closing prices in euros and the EUR/USD exchange rate.
- Extends the horizon with five additional days to estimate future positions.
- Stores a price cache in data/price_cache.parquet.
- Can operate offline when the offline option is enabled.

Data_Ind_Feed combines the Data and Indicators classes and returns:
- data: closing prices, returns and OHLC data.
- indicators_dict: RSI and additional factors used by the strategy.


INDICATORS

The Indicators class calculates several per-asset factors.

RSI:
- Calculates RSI from cumulative returns.
- Detects high or low levels.
- Keeps the signal active for a configurable window.
- Modulates the Markowitz positions.

Euribor:
- Calculates the cash return.
- Can activate or deactivate the relative cash weight.
- Compares strategy returns with a low-risk benchmark.

DDN:
- Calculates factors based on asset drawdowns.
- Allows exposure to be reduced or an improving asset's weight to increase.

Sharpe/correlation:
- Normalizes the historical performance of each asset.
- Calculates a Sharpe-like metric in rolling windows.
- Compares this metric with historical indicators using correlation.

The factors are multiplied into a combined matrix called comb_weights.
This matrix determines how much weight to preserve or adjust for each
asset on each date.


3. TRAINING
-----------

Training_Markowitz.py is the training entry point.

Its workflow is:
1. Load data and indicators.
2. Create temporal train/test windows.
3. Optimize parameters for each window.
4. Apply post-optimization.
5. Run the test.
6. Apply position restrictions.
7. Run the backtest.
8. Save results and positions.

WALK-FORWARD TRAINING

WalkForwardTraining.py divides the historical series into blocks.

- train_length: 245 * 7 days.
- train_length_min: 245 * 3 days.
- test_length: annual, monthly, weekly or quarterly according to settings.
- Each block retrains using previous data.
- The model is applied only to subsequent periods.

Trained parameters include:
- Target volatility.
- Maximum weight sum.
- Fast, medium and slow Markowitz windows.
- Position multipliers and thresholds.
- RSI parameters.

If settings['params'] contains parameters, the system tests combinations
around the previous values and selects the combination with the lowest score.

TRAINING ANALYTICS

The parameters are evaluated using return and risk metrics. The score
combines measurements such as:
- Annualized return.
- Volatility.
- Drawdown.
- Return/risk ratio.

POST-OPTIMIZATION

Two main adjustments are applied after training:

VolatilityAdjuster:
- Compares realized volatility with target volatility.
- Changes the position factor to increase or reduce exposure.

KellyAdjuster:
- Adjusts the factor according to return stability.
- Reduces positions when the system loses consistency.

The final applied factor is:

post_factor = kelly_factor * vol_factor

Post-optimized parameters are saved in:
- trained_models/params_train.csv


4. PORTFOLIO SYSTEMS
--------------------

Strategy.py combines several methodologies rather than relying on a
single Markowitz model.

4.1 CLASSIC MARKOWITZ WITH SCIPY

RollingMarkowitzWeights calculates weights using rolling historical data.

Current windows:
- Fast: 44 days.
- Medium: 180 days.
- Slow: 360 days.

For each window:
- Calculates the covariance matrix.
- Optimizes an objective function.
- Limits volatility.
- Respects upper and lower limits for each asset.
- Respects daily bounds adjusted by CAGR.

The optimization can use:
- Weekly rebalancing.
- Monthly rebalancing.

The three results are combined through a weighted mean.


4.2 VECTORIZED MARKOWITZ

Markowitz_Vectorized.py performs a vectorized search for combinations.

It uses:
- Covariance windows.
- CAGR windows of 10, 20, 180, 250 and 390 days.
- Daily and weekly periods.
- Per-asset limits.
- Utility factors.

The objective is to avoid reliance on a single estimation window.
It combines volatility, cumulative return and stability.


4.3 DDN LIMITED PORTFOLIO

ddn_ltd_portfolio.py creates weights constrained by drawdown.

Main measurements:
- Relative drawdown.
- Drawdown deviation.
- Daily CAGR.
- Per-asset limits.
- Separate limits for risky assets.
- Maximum total leverage.

Risky assets:
- BTC-USD.
- CL=F.

Assets excluded from the DDN model:
- ES=F.
- EURUSD=X.


4.4 MINMAX MEAN PORTFOLIO

minmax_mean_portfolio.py compares recent maximum values with recent means.

It uses:
- minmax_w = 180 days.
- A threshold of 3% above the minimum mean.
- Per-asset limits.
- Vectorized weighting.


4.5 SYSTEM COMBINATION

Strategy.py stores each source in:
- scipy.
- vectorized.
- ddn.
- minmax.

Configured factors:
- scipy_blend_factor.
- vectorized_blend_factor.
- ddn_blend_factor.
- minmax_blend_factor.

Each source is normalized and combined with the others. Then comb_weights
is applied, containing the RSI, Euribor, DDN and correlation factors.


5. POSITION CREATION
--------------------

After combining the weights, final restrictions are applied.

Applied in Strategy:
- Upper limit per asset.
- Removal of weights below w_min_lim.
- Upper and lower limits.
- Daily CAGR adjustment.

Applied in Training_Markowitz or Trading_Markowitz:
- Volatility limit applied twice.
- Position exponent.
- Position multiplier.
- Specific asset exclusions or adjustments.
- Maximum exposure.
- Maximum number of contracts.

Approximate formula:

position = sign(weight) * abs(weight) ^ pos_exp_factor
position = position * pos_mult_factor

The target weight is then converted into a number of contracts.


6. SEQUENTIAL BACKTEST
----------------------

Backtest_Class.py is the simulation engine.

Inputs:
- Target positions.
- Open, High, Low and Close prices.
- Contract multiplier for each asset.
- EUR/USD exchange rate.
- Euribor.
- Commissions.
- Margin.
- Exposure limits.

For each day:
1. Reads the target position.
2. Calculates the contract count.
3. Compares it with the previous position.
4. Determines whether it is a buy or sell.
5. Calculates the stop price.
6. Checks whether the price is inside the intraday range.
7. Executes or cancels the order.
8. Updates positions.
9. Calculates holding return.
10. Calculates execution return.
11. Subtracts commissions.
12. Converts USD to EUR.
13. Adds the cash return.

TRIGGERS

A buy requires:
- The target position to be increasing.
- The recent low to allow entry.

A sell requires:
- The target position to be decreasing.
- The recent high to allow exit.

Stop prices are calculated using historical volatility and Low/High limits.

CASH

Cash is calculated from Euribor and is reserved according to:
- Futures margin.
- ETF_TICKERS.
- BTC-USD.
- Margin for futures assets.

When Euribor exceeds the configured minimum:
- Return is calculated on free cash.
- The return is added to portfolio_value_eur.


7. RESULTS AND LOGS
-------------------

The backtest generates:

- bt_log_dict: internal daily data.
- log_history: order, execution, cancellation and end-of-day events.
- eod_log_history: end-of-day positions and values.
- trading_history: days on which the portfolio changes.

Generated files:
- results/training_log_history.csv
- results/training_eod_log_history.csv
- results/training_positions.csv
- results/trading_log_history.csv

The log includes:
- Date and time.
- Asset.
- Buy/sell.
- Market/stop order type.
- Number of contracts.
- Price.
- Commission.
- Previous and next position.
- Portfolio value in USD and EUR.
- Daily gain.
- Drawdown.
- Cash in euros.
- Exchange rate.


8. STREAMLIT APPLICATION
------------------------

app.py loads the web application.

The page displays:
- Current prices.
- Daily variation.
- Current positions.
- Contract count.
- Exposure.
- Portfolio value.
- Daily, weekly and monthly returns.
- Drawdown.
- Today's orders.
- Forecasted subsequent operations.
- Evolution by asset.
- QuantStats report.

app.py uses:
- Streamlit for the interface.
- Altair for charts.
- QuantStats for analysis.
- Trading_Markowitz.compute for position calculation.
- Market_Data_Feed for data and caching.

The cache is valid for 900 seconds.
The Refresh button clears the cache and downloads data again.


9. CURRENT TRADING
------------------

Trading_Markowitz.py handles recent-date trading.

It does not retrain the strategy from scratch.
It loads the trained parameters and:

1. Downloads current data.
2. Calculates indicators.
3. Applies parameters from params_train.csv.
4. Calculates target positions.
5. Applies final restrictions.
6. Runs the backtest on simulated data.
7. Gets the positions to place.
8. Generates the order log.

There is no direct broker connection.
Orders are considered manual instructions.


10. TELEGRAM NOTIFICATIONS
--------------------------

trading_bot.py obtains positions and generates a summary.

The summary contains:
- Date and time.
- Today's orders.
- Forecasted orders.
- Assets and contracts.
- Exposure.
- Cash.
- Euribor.
- Portfolio value.
- Daily change.
- Weekly change.
- Monthly change.
- Yearly change.
- Streamlit URL.

Automated execution is defined in:

.github/workflows/trading_alert.yml

Characteristics:
- Runs on weekdays.
- Cron configured for 05:00 UTC.
- This corresponds to 06:00 CET or 07:00 CEST, depending on DST.
- Installs requirements.txt.
- Executes trading_bot.py.
- Uses GitHub secrets:
  TELEGRAM_TOKEN
  TELEGRAM_CHAT_ID


11. TECHNOLOGY STACK
--------------------

Training and data:
- Pandas and NumPy.
- SciPy for optimization.
- Scikit-learn for metrics.
- Yahoo Finance.
- pandas-market-calendars.
- ta for technical indicators.
- External Euribor data.

Strategy:
- Classic Markowitz.
- Vectorized Markowitz.
- DDN portfolio.
- MinMax portfolio.
- RSI.
- Euribor.
- Volatility.
- CAGR.
- Drawdown.
- Kelly.

Backtest:
- Custom sequential engine in Backtest_Class.py.
- Contract and margin calculations.
- USD/EUR conversion.
- Per-asset commissions.
- Euribor return on free cash.
- Stop prices.

Interface:
- Streamlit.
- Altair.
- Matplotlib.
- QuantStats/QuantStats Lumi.

Integration:
- GitHub Actions.
- Telegram API.
- Requests.
- GitHub Secrets.


12. TRAINING VS. TRADING
------------------------

TRAINING

Training_Markowitz.py:
- Uses the complete available history.
- Runs walk-forward training.
- Optimizes parameters.
- Saves the parameter CSV.
- Runs a historical backtest.
- Can generate complex reports.

TRADING

Trading_Markowitz.py:
- Uses current data.
- Loads previously trained parameters.
- Applies the model to the recent period.
- Calculates estimated positions.
- Generates forecasted orders.
- Does not optimize again on each request.


13. SYSTEM LIMITATIONS
----------------------

- Yahoo Finance may publish incomplete or delayed data.
- The backtest uses OHLC and approximates executions.
- Real broker conditions may differ.
- Detailed slippage is not modeled.
- Commissions are fixed per contract.
- Positions are executed manually.
- Futures may have different contract and margin adjustments.
- Cash and futures must remain synchronized.
- The model may be affected by overfitting.
- The output is not financial advice.
