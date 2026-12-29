QUANTTRADINGAPP - GRAPHICAL SYSTEM OVERVIEW
==========================================

0. MAIN ARCHITECTURE
--------------------

+----------------------+
|     settings.py      |
| Assets, windows,     |
| volatility, limits   |
+----------+-----------+
           |
           v
+----------------------+       +----------------------+
|  Market_Data_Feed    |------>|  DataBundle / Cache  |
| Yahoo Finance, CSV   |       | OHLCV + Euribor      |
+----------+-----------+       +----------+-----------+
           |                              |
           v                              v
+----------------------------------------------------------+
|                         DATA + INDICATORS                |
|                                                           |
|  [ Prices ] [ Returns ] [ RSI ] [ Euribor ] [ DDN ]      |
|  [ Sharpe ] [ Correlation ] [ CAGR bounds ] [ Volatility ] |
+---------------------------+-------------------------------+
                            |
             +--------------+--------------+
             |                             |
             v                             v
+--------------------------+  +----------------------------+
|      TRAINING MODE       |  |       TRADING MODE         |
+--------------------------+  +----------------------------+
| Historical walk-forward  |  | Current or recent data     |
| Parameter optimization   |  | Load trained parameters    |
| Post-optimization        |  | Build current positions    |
| Save trained parameters  |  | Generate broker orders     |
+------------+-------------+  +-------------+--------------+
             |                              |
             v                              v
+----------------------------------------------------------+
|                         STRATEGY LAYER                   |
|                                                           |
|  Classic Markowitz + Vectorized Markowitz                 |
|  + DDN Limited Portfolio + MinMax Portfolio              |
|  + RSI + Euribor + DDN + Correlation factors             |
+---------------------------+-------------------------------+
                            |
                            v
+----------------------------------------------------------+
|  WEIGHT LIMITS -> POSITION CONSTRAINTS -> CONTRACT COUNT |
+---------------------------+-------------------------------+
                            |
                            v
+----------------------------------------------------------+
|                 SEQUENTIAL BACKTEST / SIMULATOR          |
| OHLC -> triggers -> stop orders -> execution -> P&L      |
+-------------+----------------------------+----------------+
              |                            |
              v                            v
+---------------------------+  +----------------------------+
|     Streamlit dashboard   |  | Telegram / GitHub Actions  |
| Positions, charts, orders |  | Daily alerts and forecast  |
+---------------------------+  +----------------------------+


1. TRAINING FLOW
----------------

+----------------+
| Historical data|
| 1996 to today  |
+-------+--------+
        |
        v
+----------------------+
| Walk-forward windows |
|                      |
| [ train ] [ test ]   |
|     [ train ] [ test ] |
+----------+-----------+
           |
           v
+----------------------+
| Try parameter values |
| near the previous    |
| best configuration   |
+----------+-----------+
           |
           v
+----------------------+
| Calculate metrics    |
| CAGR / volatility    |
| drawdown / risk      |
+----------+-----------+
           |
           v
+----------------------+
| Select best score    |
+----------+-----------+
           |
           v
+----------------------+
| Post-optimization    |
| Kelly x Volatility   |
+----------+-----------+
           |
           v
+----------------------+
| Save parameters      |
| params_train.csv     |
+----------------------+

Each test period uses parameters trained only with earlier information.
This avoids applying a parameter set directly to the same period in which
it was optimized.


2. LIVE TRADING FLOW
--------------------

+------------------+
| Yahoo / CSV data |
+--------+---------+
         |
         v
+------------------+
| Load trained     |
| parameters       |
+--------+---------+
         |
         v
+------------------+
| Calculate current|
| indicators       |
+--------+---------+
         |
         v
+--------------------------------+
| Choose target portfolio weights|
+----------------+---------------+
                 |
                 v
+--------------------------------+
| Convert weights to contracts   |
+----------------+---------------+
                 |
                 v
+--------------------------------+
| Apply stop and execution rules |
+----------------+---------------+
                 |
                 v
+--------------------------------+
| Show or send order instructions|
+--------------------------------+

The system does not connect directly to a broker. It generates manual
buy and sell instructions.


3. PORTFOLIO STRATEGIES
-----------------------

+---------------------------+
|       Market returns      |
+-------------+-------------+
              |
      +-------+-------+-----------+
      |       |       |           |
      v       v       v           v
+---------+ +---------+ +-------+ +--------+
| Classic | |Vectorized| |  DDN  | | MinMax |
|Markowitz| |Markowitz| |Limited| | Portfolio|
+----+----+ +----+----+ +--+----+ +---+----+
     |           |         |          |
     +-----------+----+----+----------+
                      |
                      v
+-----------------------------------+
| Normalize and blend source weights|
+----------------+------------------+
                 |
                 v
+-----------------------------------+
|        Apply indicator factors    |
| RSI x Euribor x DDN x correlation |
+----------------+------------------+
                 |
                 v
+-----------------------------------+
| Markowitz weights and constraints |
+-----------------------------------+

Blend weights:

+-------------+    +-------------+    +-------------+    +-------------+
| SciPy       |    | Vectorized  |    | DDN         |    | MinMax      |
| 20% default |    | 50% default |    | 50% default |    | 15% default |
+-------------+    +-------------+    +-------------+    +-------------+

The source weights are normalized before combination.


4. POSITION PIPELINE
--------------------

+----------------------+
| Raw portfolio weight |
+----------+-----------+
           |
           v
+----------------------+
| Blend strategy       |
| weight sources       |
+----------+-----------+
           |
           v
+----------------------+
| Apply RSI, Euribor,  |
| DDN and correlation  |
+----------+-----------+
           |
           v
+----------------------+
| Clip upper/lower     |
| weight limits        |
+----------+-----------+
           |
           v
+----------------------+
| Remove positions     |
| below minimum weight |
+----------+-----------+
           |
           v
+----------------------+
| Apply volatility     |
| limit twice          |
+----------+-----------+
           |
           v
+----------------------+
| Apply exponent and   |
| multiplier           |
+----------+-----------+
           |
           v
+----------------------+
| Convert weight to    |
| target contracts     |
+----------------------+

Approximate formula:

    position = sign(weight) * abs(weight) ^ pos_exp_factor
    position = position * pos_mult_factor


5. BACKTEST ENGINE
------------------

+----------------------+
| OHLC + target position|
+----------+-----------+
           |
           v
+----------------------+
| Compare with previous|
| contract position    |
+----------+-----------+
           |
     +-----+-----+
     |           |
     v           v
+---------+  +---------+
| Buy     |  | Sell    |
| trigger |  | trigger |
+----+----+  +----+----+
     |           |
     +-----+-----+
           |
           v
+----------------------+
| Calculate stop price |
+----------+-----------+
           |
           v
+----------------------+
| Check intraday range |
+----------+-----------+
           |
     +-----+-----+
     |           |
     v           v
+---------+  +---------+
| Execute |  | Cancel  |
+----+----+  +----+----+
     |           |
     +-----+-----+
           |
           v
+----------------------+
| Holding P&L          |
| + execution P&L      |
| - commissions        |
+----------+-----------+
           |
           v
+----------------------+       +----------------------+
| USD to EUR conversion|------>| Add Euribor cash P&L |
+----------+-----------+       +----------+-----------+
           |                              |
           +-------------+----------------+
                         |
                         v
+------------------------------------------------+
| Portfolio value, cash, exposure, drawdown, log |
+------------------------------------------------+


6. ORDER LOGIC
--------------

+--------------------+        +------------------------+
| Target position UP |        | Target position DOWN   |
+---------+----------+        +------------+-----------+
          |                                |
          v                                v
+--------------------+        +------------------------+
| Recent low permits |        | Recent high permits    |
| entry              |        | exit                   |
+---------+----------+        +------------+-----------+
          |                                |
          v                                v
+--------------------+        +------------------------+
| Generate BUY order |        | Generate SELL order    |
+---------+----------+        +------------+-----------+
          |                                |
          v                                v
+--------------------+        +------------------------+
| Volatility stop    |        | Volatility stop        |
+---------+----------+        +------------+-----------+
          |                                |
          +----------------+---------------+
                           |
                           v
+------------------------------------------------+
| Execute only if stop price is inside the       |
| available intraday Low/High range               |
+------------------------------------------------+


7. DAILY USER OUTPUT
--------------------

+---------------------------------------------------------------+
|                         STREAMLIT APP                         |
+-----------------------+---------------------------------------+
| MARKET STATE          | PORTFOLIO                             |
| Current closes        | Contract count                        |
| Daily return          | Exposure                              |
| Data freshness        | Portfolio value                       |
| Asset charts          | Cash / Euribor                        |
+-----------------------+---------------------------------------+
| TODAY'S ORDERS        | FORECASTED ORDERS                     |
| Asset, side, size     | Next date and proposed trades         |
+-----------------------+---------------------------------------+
| PERFORMANCE           | ANALYTICS                             |
| Daily / weekly        | CAGR / drawdown                       |
| Monthly / yearly      | QuantStats report                     |
+-----------------------+---------------------------------------+


8. AUTOMATED ALERT PIPELINE
---------------------------

+----------------------+
| GitHub Actions       |
| weekday 05:00 UTC    |
+----------+-----------+
           |
           v
+----------------------+
| Run trading_bot.py   |
+----------+-----------+
           |
           v
+----------------------+
| Calculate current    |
| positions and orders |
+----------+-----------+
           |
           v
+----------------------+
| Format Telegram      |
| summary message      |
+----------+-----------+
           |
           v
+----------------------+
| Telegram API         |
+----------+-----------+
           |
           v
+----------------------+
| User receives alert  |
+----------------------+

Schedule:

+-------------------------+------------------------+
| GitHub Actions UTC      | Madrid local time      |
+-------------------------+------------------------+
| 05:00                   | 06:00 CET / 07:00 CEST |
+-------------------------+------------------------+


9. TRAINING VS. TRADING
-----------------------

+-------------------------------+-------------------------------+
| TRAINING                      | TRADING                       |
+-------------------------------+-------------------------------+
| Full historical history       | Current or recent data        |
| Walk-forward optimization     | Load trained parameters       |
| Tests all parameter windows   | Apply model once per refresh  |
| Saves params_train.csv        | Generates current contracts   |
| Runs historical backtest      | Generates manual orders       |
| Can create complex reports    | Updates Telegram and app      |
+-------------------------------+-------------------------------+


10. TECHNOLOGY BLOCKS
---------------------

+---------------------+  +---------------------+  +------------------+
| DATA / TRAINING     |  | PORTFOLIO MODEL     |  | EXECUTION / UI   |
+---------------------+  +---------------------+  +------------------+
| Pandas              |  | Classic Markowitz   |  | Sequential BT    |
| NumPy               |  | Vectorized optimize |  | Streamlit        |
| SciPy               |  | DDN portfolio       |  | Altair           |
| Scikit-learn        |  | MinMax portfolio    |  | Matplotlib       |
| Yahoo Finance       |  | RSI / Euribor       |  | QuantStats       |
| ta                  |  | Kelly / volatility  |  | GitHub Actions   |
| pandas calendars    |  | CAGR / drawdown     |  | Telegram API     |
+---------------------+  +---------------------+  +------------------+


11. KEY DATA FILES
------------------

+------------------------------------+
| data/price_cache.parquet           |
+------------------------------------+
| datasets/*.csv                     |
+------------------------------------+
| trained_models/params_train.csv    |
+------------------------------------+
| config/training_settings.json      |
+------------------------------------+
| results/training_positions.csv     |
+------------------------------------+
| results/training_log_history.csv   |
+------------------------------------+
| results/trading_log_history.csv    |
+------------------------------------+


12. IMPORTANT LIMITATIONS
-------------------------

+--------------------------------------------------------------+
| Yahoo data may be delayed or incomplete.                     |
+--------------------------------------------------------------+
| The backtest uses OHLC approximations.                       |
+--------------------------------------------------------------+
| Detailed slippage is not modeled.                            |
+--------------------------------------------------------------+
| Broker commissions and margin may differ.                    |
+--------------------------------------------------------------+
| No direct broker connection is included.                     |
+--------------------------------------------------------------+
| Orders are generated as manual instructions.                 |
+--------------------------------------------------------------+
| Walk-forward training helps, but overfitting remains possible|
+--------------------------------------------------------------+
| This system is for research and is not financial advice.      |
+--------------------------------------------------------------+
