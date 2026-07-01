#Importing Necessary Libraries
import pandas as pd
from Data import ReadData

#Defining the Investment and Cash Protection Universe and the ETFs in the Same
INS_LIST = ['JNK', 'LQD', 'TLT', 'IEF',  #BONDS
            'EEM', 'EZU', 'EWJ', 'IWM', 'SPY','QQQ',  #EQ
            'GLD', 'DBC',                              #COM
            'VNQ', 'CASH']                             #RE

INVESTMENT_UNIVERSE = ['SPY', 'QQQ', 'IWM', 'EZU',
                       'EWJ', 'EEM', 'VNQ', 'DBC',
                       'GLD', 'JNK', 'LQD', 'TLT']

CASH_PROTECTION = ['IEF', 'CASH']

#Reading monthly data for the ETF
data = ReadData(INS_LIST)
monthly_price_series = data.get_monthly_candle()


def calculate_momentum_score(monthly_price_series: pd.DataFrame):

    investment_universe_price_series = monthly_price_series[INVESTMENT_UNIVERSE].copy()
    #Calculate momentum score as per formula in the strategy rules
    momentum_score = investment_universe_price_series / investment_universe_price_series.rolling(13).mean() - 1
    return momentum_score


def calculate_cash_protection_allocation(momentum_scores):
    #Finding assets which show positive momentum
    positive_momentum_score_count = momentum_scores.map(lambda x: 1 if x > 0 else 0).sum(axis=1) #1 is for columns
    #allocation to CP as per strategy rules
    cash_protection_allocation = positive_momentum_score_count.apply(lambda count: 1 if count <= 6 else (12-count)/6)
    return cash_protection_allocation


def calculate_invesment_univerese_allocation(momentum_scores):
    total_investment_univ_allocation = 1 - calculate_cash_protection_allocation(momentum_scores)
    wt_to_each_etf = total_investment_univ_allocation/6
    #Ranking the top 6 assets according to momentum scores
    momentum_scores_rank = momentum_scores.rank(axis=1, ascending=False)
    selected_etf = momentum_scores_rank.map(lambda rnk: 1 if rnk <= 6 else 0)

    final_alloc = selected_etf.multiply(wt_to_each_etf, axis=0)
    return final_alloc


def calculate_IEF_n_cash_alloc(monthly_price_series: pd.DataFrame, cp_allocation):
    ief_price_series = monthly_price_series[['IEF']].copy()
    ief_mom_score = ief_price_series/ief_price_series.rolling(13).mean() - 1
    ief_relative_alloc = ief_mom_score.map(lambda score: 1 if score > 0 else 0)
    ief_relative_alloc['CASH'] = 1 - ief_relative_alloc

    final_alloc = ief_relative_alloc.multiply(cp_allocation, axis=0)
    return final_alloc


def calulate_agg_allocation_df(monthly_price_series):
    invs_univ_mom_score = calculate_momentum_score(monthly_price_series)
    cp_alloc = calculate_cash_protection_allocation(invs_univ_mom_score)

    invs_univ_alloc = calculate_invesment_univerese_allocation(invs_univ_mom_score)
    cash_n_ief_alloc = calculate_IEF_n_cash_alloc(monthly_price_series, cp_alloc)
    alloc_matrix = pd.merge(invs_univ_alloc, cash_n_ief_alloc, left_index=True, right_index=True)

    for col in monthly_price_series:
        if col not in alloc_matrix:
            alloc_matrix[col] = 0
    return alloc_matrix[monthly_price_series.columns].copy()


def calculate_performance_stats(monthly_price_series: pd.DataFrame, alloc_matrix: pd.DataFrame):
    # Weights decided from price data through month t are only tradeable
    # from month t+1 onward, so alloc must be lagged one period before it's
    # multiplied by returns - otherwise the backtest uses look-ahead info.
    returns = monthly_price_series.pct_change()
    applied_weights = alloc_matrix.shift(1)
    # A 0 weight on an asset that hasn't listed yet (return is NaN) should
    # contribute 0 P&L, not poison the whole month's sum with NaN.
    contribution = (applied_weights * returns).fillna(0)
    portfolio_returns = contribution.sum(axis=1).iloc[1:]  # drop the shift(1) artifact row

    # The 12-asset momentum universe + IEF canary only becomes fully
    # populated once every real ETF has 13 months of trailing history.
    # Before that, missing tickers are (correctly) treated as "no positive
    # momentum", which forces extra cash - a genuine ramp-up effect, so it's
    # reported separately rather than folded into one headline number.
    momentum_inputs = monthly_price_series[INVESTMENT_UNIVERSE + ['IEF']]
    live_universe_start = momentum_inputs.rolling(13).mean().dropna().index.min()
    clean_returns = portfolio_returns.loc[portfolio_returns.index >= live_universe_start]

    def stats(r, label):
        n_years = len(r) / 12
        cagr = (1 + r).prod() ** (1 / n_years) - 1
        vol = r.std() * (12 ** 0.5)
        sharpe = (r.mean() * 12) / vol
        equity_curve = (1 + r).cumprod()
        drawdown = equity_curve / equity_curve.cummax() - 1
        max_dd = drawdown.min()
        calmar = cagr / abs(max_dd)
        print(f"--- {label} ({r.index[0].date()} to {r.index[-1].date()}, {len(r)} months) ---")
        print(f"CAGR: {cagr:.2%}  Vol: {vol:.2%}  Sharpe: {sharpe:.2f}  "
              f"MaxDD: {max_dd:.2%}  Calmar: {calmar:.2f}")
        return {'start': r.index[0].date(), 'end': r.index[-1].date(), 'n_months': len(r),
                'CAGR': cagr, 'Vol': vol, 'Sharpe': sharpe, 'MaxDD': max_dd, 'Calmar': calmar}

    full_stats = stats(portfolio_returns, "Full sample (incl. universe ramp-up)")
    clean_stats = stats(clean_returns, "Live universe (all 12 assets + IEF have 13mo history)")

    summary = pd.DataFrame([full_stats, clean_stats], index=['full_sample', 'live_universe'])
    return portfolio_returns, summary


if __name__ == '__main__':
    final_table = calulate_agg_allocation_df(monthly_price_series)
    final_table.to_csv("Output.csv")

    portfolio_returns, summary = calculate_performance_stats(monthly_price_series, final_table)
    portfolio_returns.to_csv("Portfolio_Returns.csv", header=['return'])
    summary.to_csv("Performance_Summary.csv")
