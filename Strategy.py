# import libraries and functions
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from Markowitz_Vectorized import compute_optimized_markowitz_d_w,get_combined_strategy_by_markowitz
from utils import weighted_mean_of_dfs_dict, create_results_by_period_df, compute_daily_adjusted_bounds,plot_bounds_and_cagr
from MarkowitzWeights import MarkowitzWeights


class Strategy:
    """
    This class implements a portfolio optimization strategy based on the Markowitz model.

    Attributes:
        inputs:
            settings: A dictionary containing various settings for the strategy.
            st_tickers_returns: A DataFrame containing historical returns for the assets.
            indicators_dict: A dictionary containing technical indicators.
        outputs:
            weights_df: A DataFrame containing the calculated portfolio weights.
            positions: A DataFrame containing the positions to be taken.
            strategy_returns: A Series containing the strategy returns.

    Methods:
        calculate_markowitz_weights: Calculates the optimal portfolio weights using the Markowitz model.
        apply_strategy_weights: Applies additional strategy weights (e.g., RSI-based) to the Markowitz weights.
        calculate_returns: Calculates the strategy returns based on the final positions and ticker returns.
    """
    def __init__(self,settings,st_tickers_returns,indicators_dict):

        def trim_sources_to_common_start(sources: dict) -> dict:
            """
            Drop leading rows where any source has all-zero weights.
            Returns sources trimmed to the first date where ALL sources
            have at least one non-zero weight row.
            """
            first_valid = {}
            for name, (w, factor) in sources.items():
                # Find first row where any weight is non-zero
                nonzero_mask = (w.abs() > 1e-8).any(axis=1)
                if nonzero_mask.any():
                    first_valid[name] = nonzero_mask.idxmax()
                else:
                    raise ValueError(f"Source '{name}' has no non-zero weights at all.")

            # Use the latest of the first-valid dates across all sources
            common_start = max(first_valid.values())
            #print(f"[trim_sources] First valid dates per source: { {k: str(v.date()) for k, v in first_valid.items()} }")
            #print(f"[trim_sources] Trimming to common start: {common_start.date()}")

            return {
                name: (w.loc[common_start:], factor)
                for name, (w, factor) in sources.items()
            }

        def compute_blend_factors(sources: dict, returns_df: pd.DataFrame, settings: dict) -> pd.DataFrame:
            """
            Compute normalized blend factors for each source using fixed factors.

            Parameters
            ----------
            sources      : dict  name -> (weights_df, fixed_factor)
            returns_df   : pd.DataFrame  DatetimeIndex x tickers, daily returns (unused, kept for interface consistency)
            settings     : dict  (unused, kept for interface consistency)

            Returns
            -------
            pd.DataFrame  DatetimeIndex x source_names, normalized factors (each row sums to 1)
            """
            reference_index = next(iter(sources.values()))[0].index

            fixed = {name: factor for name, (_, factor) in sources.items()}
            total = sum(fixed.values()) or 1.0
            norm = {name: f / total for name, f in fixed.items()}

            return pd.DataFrame(norm, index=reference_index)

        def combine_sources(sources: dict, returns_df: pd.DataFrame, settings: dict) -> pd.DataFrame:

            if len(sources) == 1:
                return next(iter(sources.values()))[0].copy()

            norm_factors = compute_blend_factors(sources, returns_df, settings)

            reference_index = next(iter(sources.values()))[0].index

            return sum(
                w.reindex(reference_index).fillna(0).multiply(norm_factors[name], axis=0)
                for name, (w, _) in sources.items()
            )

        # ======================================================================
        # Main portfolio weight computation block
        # ======================================================================

        if (not settings['mkwtz_scipy']) and (not settings['mkwtz_vectorized']) and (not settings['ddn_ltd_portfolio']):
            print("Error at settings: Any Optimize Strategy must be selected 'mkwtz_scipy' or/and 'mkwtz_vectorized' or 'ddn_ltd_portfolio'")
            return

        # Pull precomputed bounds, sliced to this walk-forward window's dates
        lower_bounds_df = indicators_dict['cagr_lower_bounds'].reindex(st_tickers_returns.index)
        upper_bounds_df = indicators_dict['cagr_upper_bounds'].reindex(st_tickers_returns.index)

        # --- END NEW ---

        sources = {}  # name -> (weights_df, fixed_factor)

        if settings['mkwtz_scipy']:
            self.s_weights_df = self.PortfolioWeightsMarkowitzScipy(st_tickers_returns, indicators_dict, settings,
                                                                    lower_bounds_df, upper_bounds_df  # NEW args
                                                                    )
            sources['scipy'] = (self.s_weights_df, settings.get('scipy_blend_factor', 1.0))

        if settings['mkwtz_vectorized']:
            v_upper_bounds_df = None
            if 'cagr_upper_bounds' in indicators_dict:
                v_upper_bounds_df = indicators_dict['cagr_upper_bounds'].reindex(st_tickers_returns.index)

            self.v_weights_df, *_ = compute_optimized_markowitz_d_w(st_tickers_returns, settings, upper_bounds_df=v_upper_bounds_df)
            sources['vectorized'] = (self.v_weights_df, settings.get('vectorized_blend_factor', 1.0))


        if settings['ddn_ltd_portfolio']:
            from ddn_ltd_portfolio import DDNLimitedPortfolio
            portfolio_manager = DDNLimitedPortfolio(settings)
            ddn_weights = portfolio_manager.compute_weights(st_tickers_returns)
            sources['ddn'] = (ddn_weights, settings.get('ddn_blend_factor', 1.0))

        if settings['minmax_portfolio']:
            from minmax_mean_portfolio import compute_minmax_mean_portfolio
            minmax_weight, _, _, _, _ = compute_minmax_mean_portfolio(st_tickers_returns, settings)
            sources['minmax'] = (minmax_weight, settings.get('minmax_blend_factor', 1.0))

        #Set comon start without zero weights
        sources = trim_sources_to_common_start(sources)
        common_start = next(iter(sources.values()))[0].index[0]
        st_tickers_returns = st_tickers_returns.loc[common_start:]

        # Combine all active sources using fixed factors or rolling performance metric
        self.weights_df = combine_sources(sources, st_tickers_returns, settings)

        if settings['apply_strategy_weights']:
            # Apply RSI and other additional Strategy Weights on top of Markowitz weights
            positions=self.ApplyStrategyWeights(self.weights_df,indicators_dict['comb_weights'])

        else:
            positions=self.weights_df.copy()

        # Limit Upper individual position
        positions = positions.clip(upper=settings['w_upper_lim'])

         #Make Zero individual positions bellow 'w_min_lim'
        # We keep the value if |x| >= threshold, otherwise set to 0
        positions = positions.where(positions.abs() >= settings['w_min_lim'], 0)

        #positions.plot(title='positions_filtered')

        self.positions = positions.copy()

        self.strategy_returns=self.Returns(self.positions,st_tickers_returns)




    #def PortfolioWeightsMarkowitzScipy(self,st_tickers_returns,indicators_dict,settings):

        #Compute Markowitz for diferent windows and save instance to a dict
        #self.tsw_dict = {
        #    str(w): RollingMarkowitzWeights(w, p, settings['volatility_target'], st_tickers_returns,indicators_dict, settings)
        #    for w, p in zip(settings['mkwtz_ws'], settings['mkwtz_ps'])
        #}

    def PortfolioWeightsMarkowitzScipy(self, st_tickers_returns, indicators_dict, settings,
                                       lower_bounds_df, upper_bounds_df):

        self.tsw_dict = {
            str(w): RollingMarkowitzWeights(w, p, settings['volatility_target'], st_tickers_returns,
                                            indicators_dict, settings, lower_bounds_df, upper_bounds_df)
            for w, p in zip(settings['mkwtz_ws'], settings['mkwtz_ps'])
        }



        def get_weights_df(tsw_dict, mkwtz_mean_fs, apply_opt_fun_predict_factor):

            if apply_opt_fun_predict_factor:

                # Get opt_fun_df with columns for each mktz window
                fun_df = pd.concat([tsw_dict[k].opt_fun_df for k in tsw_dict.keys()], axis=1)
                fun_df.columns = list(tsw_dict.keys())

                def get_fun_corr_factor(fun_df, w):

                    """Get Optimize Function factor when Prediction is good"""

                    # AutoCorrelation beetween current Optimize Function and previous values
                    fun_autocorrel = fun_df.rolling(window=w).corr(fun_df.shift(1))

                    #Factor calculation
                    fun_autocorrel_factor = fun_autocorrel.fillna(0).clip(upper=1, lower=-1) #limited values -1 to +1
                    fun_autocorrel_factor  = fun_autocorrel_factor.where(fun_df < 0, 1) #Keep value to 1 when portfolio fun_df is positive

                    # Factor making the mean and normalizing
                    fun_corr_factor = fun_autocorrel_factor.rolling(w).mean()
                    fun_corr_factor = fun_corr_factor / fun_corr_factor.rolling(250 * 4).mean().fillna(0.8).mean().mean()
                    fun_corr_factor = fun_corr_factor.fillna(1).clip(upper=1.2,lower=0.8) #limited values 0.8 to 1.2

                    return fun_corr_factor


                # Get Optimize Function factor when Prediction is good
                opt_fun_predict_factor = get_fun_corr_factor(fun_df, 20)

                # Apply opt_fun Predictibity factor
                weights_dict = {w: tsw_dict[w].weights_df.multiply(opt_fun_predict_factor[w], axis='index') for w in tsw_dict.keys()}

            else:

                weights_dict = {w: tsw_dict[w].weights_df for w in tsw_dict.keys()}
                fun_df = None
                opt_fun_predict_factor = None


              # Make weightged Mean
            weights_df = weighted_mean_of_dfs_dict(weights_dict, mkwtz_mean_fs)

            #weights_df = sum([df * weight for df, weight in zip(weights_dict.values(), mkwtz_mean_fs)])/ len(mkwtz_mean_fs)

            overall_f = 1.25  #1.25
            weights_df *=overall_f

            return weights_df, opt_fun_predict_factor, fun_df, weights_dict


        #Get weightged Mean with opt_fun Predictibity factor
        self.weights_df, self.opt_fun_predict_factor, self.opt_fun_df,self.weights_by_period_dict= (
            get_weights_df(self.tsw_dict,settings['mkwtz_mean_fs'],settings['apply_opt_fun_predict_factor']))

        return self.weights_df

    def ApplyStrategyWeights(self, weights_df , ind_weights):


        # Combined Weights
        w = ind_weights.copy()

        # Reindex as  weights_df index
        #w = w[w.index.isin(weights_df.index)]
        w = w.reindex(weights_df.index)[weights_df.columns]

        # Apply Pre Optimization with Combined Weights
        positions= weights_df * w

        # Softed Test Positions
        #positions = raw_weight_pct * weights_df + (1 - raw_weight_pct) * positions

        return positions


    def Returns(self,st_positions,st_tickers_returns):
        self.st_strategy_returns_by_ticker= st_tickers_returns * st_positions
        return self.st_strategy_returns_by_ticker.sum(axis=1)


class RollingMarkowitzWeights_OK:
    """
    Compute MarkowitzWeigths to get Dayly Weights pd.Dataframe with columns= Tickers Names

    """
    def __init__(self,lookback,rebalance_p,volatility_target,tickers_returns,indicators_dict,settings): #Add rolling_cagr, rolling_cov_matices for this lookback
        self.rebalance_p = rebalance_p
        self.lookback=int(lookback)
        self.volatility_target=volatility_target
        self.settings=settings
        self.tickers_returns=tickers_returns
        self.tickers=tickers_returns.columns
        self.size=len(self.tickers)
        self.indicators_dict=indicators_dict



        self.compute_RollingMarkowitzWeights()



    def compute_RollingMarkowitzWeights(self):
        """
        Calculates time series of optimal weights and optimization function values.

        This function iterates through periods defined by the `rebalance_p` frequency,
        calculates optimal weights for each period using the Markowitz model, and
        upsamples the results to daily frequency.

        Attributes:
            self.rebalance_p: Rebalance frequency (e.g., 'W-FRI' for weekly Fridays,'M').
            self.lookback: Lookback window for calculating weights.  (eg. int 44,180,360 )
            self.weights_res_df: DataFrame containing weights with start, end dates,
                                 optimization function value, and weights for each asset.
            self.train_analytics_res_df: (Optional) DataFrame containing additional
                                          training period analytics (to be implemented).
            self.tickers_returns: DataFrame containing historical asset returns.

            self.volatility_target: Target volatility for the portfolio.
            self.settings: Additional settings for the Markowitz model.
            self.indicators_dict: (Optional) Dictionary of technical indicators.
            self.weights_df: DataFrame containing daily weights for each asset.
            self.opt_fun_df: DataFrame containing daily optimization function values.
            self.size: Number of assets.
        """

        #Create df to store results
        results_by_period_df = create_results_by_period_df(self.tickers_returns,self.rebalance_p,self.lookback)

        #Get data Features for this lookback: rolling_cagr, rolling_cov_matrices

        # IMPORTANT: Clear the 'Memory' of the class for a clean run
        MarkowitzWeights.reset_state()

        #weights_prev = np.zeros(self.size)
        #x0 = np.ones([self.size, 1]) / self.size * 0.1
        x0 = np.ones(self.size) / self.size * 0.1

        def get_results_by_loop(results_by_period_df, x0):

            for index,row in results_by_period_df.iterrows():
                slice_tickers_returns = self.tickers_returns.loc[row['start']:row['end']]

                #Calculate Slice Weights
                mw = MarkowitzWeights(slice_tickers_returns, self.volatility_target, self.settings, x0)
                results_by_period_df.loc[index,['opt_fun'] + self.tickers.tolist() ] = [mw.results.fun] + list(mw.results.x)

            return results_by_period_df

        #results_by_period_df = get_results_vectorized(results_by_period_df, x0)
        results_by_period_df = get_results_by_loop(results_by_period_df, x0)

        #Drop Duplicates
        results_by_period_df.drop_duplicates(subset='end', inplace=True)

        # Upsample to daily index and fill missing values
        results_by_period_df.set_index('end', inplace=True)
        #print('results_by_period_df before reindex',results_by_period_df)
        results_dayly_df = results_by_period_df.reindex(self.tickers_returns.index).shift(1).fillna(method='ffill')

        # Separate weight and opt_fun DataFrames
        self.weights_df = results_dayly_df[self.tickers]
        self.opt_fun_df = results_dayly_df[['opt_fun']]

        #print('self.weights_df at compute_RollingMarkowitzWeights',self.weights_df)

class RollingMarkowitzWeights:
    """
    Compute MarkowitzWeigths to get Dayly Weights pd.Dataframe with columns= Tickers Names

    """
    def __init__(self, lookback, rebalance_p, volatility_target, tickers_returns, indicators_dict, settings,
                 lower_bounds_df, upper_bounds_df):
        self.rebalance_p = rebalance_p
        self.lookback = int(lookback)
        self.volatility_target = volatility_target
        self.settings = settings
        self.tickers_returns = tickers_returns
        self.tickers = tickers_returns.columns
        self.size = len(self.tickers)
        self.indicators_dict = indicators_dict

        # Precomputed daily CAGR-adjusted bounds, shared across all windows/methods
        self.lower_bounds_df = lower_bounds_df
        self.upper_bounds_df = upper_bounds_df

        self.compute_RollingMarkowitzWeights()

    def compute_RollingMarkowitzWeights(self):
        """
        Calculates time series of optimal weights and optimization function values.

        This function iterates through periods defined by the `rebalance_p` frequency,
        calculates optimal weights for each period using the Markowitz model, and
        upsamples the results to daily frequency.

        For each rebalance period, the CAGR-adjusted bounds (precomputed upstream,
        using only trailing/shifted data to avoid lookahead) are looked up for that
        period's end date and passed into MarkowitzWeights as an override of
        settings['tickers_bounds'].

        Attributes:
            self.rebalance_p: Rebalance frequency (e.g., 'W-FRI' for weekly Fridays,'M').
            self.lookback: Lookback window for calculating weights.  (eg. int 44,180,360 )
            self.tickers_returns: DataFrame containing historical asset returns.
            self.volatility_target: Target volatility for the portfolio.
            self.settings: Additional settings for the Markowitz model.
            self.indicators_dict: (Optional) Dictionary of technical indicators.
            self.lower_bounds_df: DataFrame (n_days, n_tickers) of daily lower bounds.
            self.upper_bounds_df: DataFrame (n_days, n_tickers) of daily CAGR-adjusted upper bounds.
            self.weights_df: DataFrame containing daily weights for each asset.
            self.opt_fun_df: DataFrame containing daily optimization function values.
            self.size: Number of assets.
        """

        #Create df to store results
        results_by_period_df = create_results_by_period_df(self.tickers_returns, self.rebalance_p, self.lookback)

        # IMPORTANT: Clear the 'Memory' of the class for a clean run
        MarkowitzWeights.reset_state()

        x0 = np.ones(self.size) / self.size * 0.1

        def get_results_by_loop(results_by_period_df, x0):

            for index, row in results_by_period_df.iterrows():
                slice_tickers_returns = self.tickers_returns.loc[row['start']:row['end']]

                # --- Look up this period's CAGR-adjusted bounds ---
                period_end = row['end']
                if period_end in self.upper_bounds_df.index:
                    day_upper = self.upper_bounds_df.loc[period_end]
                    day_lower = self.lower_bounds_df.loc[period_end]
                else:
                    # Fallback: nearest available prior date (handles non-trading-day rebalance dates)
                    valid_idx = self.upper_bounds_df.index[self.upper_bounds_df.index <= period_end]
                    if len(valid_idx) == 0:
                        # No data yet (before warm-up) -> fully excluded bounds
                        day_upper = pd.Series(0.0, index=self.tickers)
                        day_lower = pd.Series(0.0, index=self.tickers)
                    else:
                        nearest_idx = valid_idx[-1]
                        day_upper = self.upper_bounds_df.loc[nearest_idx]
                        day_lower = self.lower_bounds_df.loc[nearest_idx]

                period_bounds = {t: (day_lower[t], day_upper[t]) for t in self.tickers}
                # --- End bounds lookup ---

                #Calculate Slice Weights, overriding tickers_bounds with this period's adjusted bounds
                mw = MarkowitzWeights(
                    slice_tickers_returns,
                    self.volatility_target,
                    {**self.settings, 'tickers_bounds': period_bounds},
                    x0
                )
                results_by_period_df.loc[index, ['opt_fun'] + self.tickers.tolist()] = [mw.results.fun] + list(mw.results.x)

            return results_by_period_df

        results_by_period_df = get_results_by_loop(results_by_period_df, x0)

        #Drop Duplicates
        results_by_period_df.drop_duplicates(subset='end', inplace=True)

        # Upsample to daily index and fill missing values
        results_by_period_df.set_index('end', inplace=True)
        results_dayly_df = results_by_period_df.reindex(self.tickers_returns.index).shift(1).fillna(method='ffill')

        # Separate weight and opt_fun DataFrames
        self.weights_df = results_dayly_df[self.tickers]
        self.opt_fun_df = results_dayly_df[['opt_fun']]



