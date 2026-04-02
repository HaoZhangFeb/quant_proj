import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


# =========================================================
#  手动指定100只股票
# - 个别ticker未来若改名/退市，yfinance可能下载失败，代码里会自动清理
# =========================================================
TICKERS = [
    "AAPL","MSFT","NVDA","AMZN","GOOGL","GOOG","META","BRK-B","LLY","AVGO",
    "JPM","V","XOM","UNH","MA","PG","COST","JNJ","HD","MRK",
    "ABBV","CVX","ADBE","PEP","KO","BAC","WMT","TMO","MCD","CSCO",
    "CRM","ACN","NFLX","AMD","LIN","ABT","DHR","ORCL","WFC","DIS",
    "TXN","PM","VZ","INTU","CAT","AMGN","IBM","NOW","RTX","SPGI",
    "GS","BLK","INTC","HON","UNP","QCOM","GE","ISRG","BKNG","T",
    "PGR","ELV","LOW","SYK","LMT","TJX","ADP","MDT","DE","GILD",
    "AXP","AMAT","CVS","CI","MMC","VRTX","SCHW","CB","ZTS","MO",
    "EOG","SO","C","TMUS","PANW","PLD","USB","AON","DUK","CL",
    "TGT","MU","MCK","BDX","FIS","REGN","SHW","ITW","ETN","APD"
]


# =========================================================
# 2. 下载数据
# =========================================================
def download_price_data(
    tickers,
    start="2018-01-01",
    end="2025-01-01",
    auto_adjust=True
):
    """
    下载多股票日线数据，返回:
    open_df, high_df, low_df, close_df, volume_df
    index: date
    columns: ticker
    """
    data = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        progress=False,
        group_by="column",
        threads=True
    )

    if data.empty:
        raise ValueError("下载结果为空，请检查网络、ticker或日期区间。")

    required_fields = ["Open", "High", "Low", "Close", "Volume"]
    for f in required_fields:
        if f not in data.columns.get_level_values(0):
            raise ValueError(f"缺少字段 {f}，实际字段: {data.columns}")

    open_df = data["Open"].copy()
    high_df = data["High"].copy()
    low_df = data["Low"].copy()
    close_df = data["Close"].copy()
    volume_df = data["Volume"].copy()

    # 删掉完全没有数据的ticker
    valid_cols = close_df.columns[close_df.notna().sum() > 0]
    open_df = open_df[valid_cols]
    high_df = high_df[valid_cols]
    low_df = low_df[valid_cols]
    close_df = close_df[valid_cols]
    volume_df = volume_df[valid_cols]

    return open_df, high_df, low_df, close_df, volume_df


# =========================================================
# 3. 一些功能函数函数，待添加的有：计算sharpe、计算IC、winsorize（去掉极端值）等
# =========================================================
def compute_max_drawdown(nav: pd.Series) -> float:
    roll_max = nav.cummax()
    drawdown = nav / roll_max - 1.0
    return drawdown.min()

def performance_summary(portfolio_returns: pd.Series, nav: pd.Series, freq=252):
    """
    portfolio_returns: 日收益率序列
    nav: 净值序列
    """
    portfolio_returns = portfolio_returns.dropna()
    nav = nav.dropna()

    ann_return = nav.iloc[-1] ** (freq / len(nav)) - 1 if len(nav) > 0 else np.nan
    ann_vol = portfolio_returns.std() * np.sqrt(freq)
    sharpe = portfolio_returns.mean() / portfolio_returns.std() * np.sqrt(freq) if portfolio_returns.std() > 0 else np.nan
    max_dd = compute_max_drawdown(nav)

    return {
        "annual_return": ann_return,
        "annual_volatility": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "final_nav": nav.iloc[-1] if len(nav) > 0 else np.nan
    }

def cross_sectional_zscore(df: pd.DataFrame):
    """
    对每一天（横截面）做z-score标准化
    输入:
        df: [date x ticker]
    输出:
        zscore后的df
    """
    mean = df.mean(axis=1)
    std = df.std(axis=1)

    # 防止除0
    std = std.replace(0, np.nan)

    z = df.sub(mean, axis=0).div(std, axis=0)
    return z

# =========================================================
# 4. 信号仓
# 目前写的有：动量趋势、价格反转
# =========================================================
def momentum_signal(close_df: pd.DataFrame, lookback=60, skip=5):
    """
    动量分数 = t-skip 时点相对 t-lookback-skip 时点的涨幅
    避免过近数据带来的短期反转污染，可留一个skip窗口
    """
    signal = close_df.shift(skip) / close_df.shift(lookback + skip) - 1.0
    return signal

def price_reversal(close_df: pd.DataFrame, lookback=5):
    """"短期内价格反转"""
    signal = -close_df.pct_change(lookback)
    return signal

def reversal_and_momentum(close_df: pd.DataFrame, mom_lb=60,pr_lb=5,skip=5,vol_lb=20):
    """根据波动率来决定是做动量趋势还是做价格反转，在波动率高的时候做价格反转，在波动低的时候做动量趋势这里使用软组合"""
    ret = close_df.pct_change() #计算股价收益率
    vol = ret.rolling(window=vol_lb).std()#计算波动率
    mom = cross_sectional_zscore(momentum_signal(close_df, lookback=mom_lb,skip=skip))
    pr = cross_sectional_zscore(price_reversal(close_df,lookback=pr_lb))
    vol_rank = vol.rank(axis=1, pct=True)

    signal =  mom/(1+np.exp(vol_rank)) + np.exp(vol_rank) * pr /(1+np.exp(vol_rank))
    return signal
# =========================================================
# 5. 生成调仓日
# 这里用“每月最后一个交易日”调仓
# =========================================================
def get_month_end_rebalance_dates(index: pd.DatetimeIndex):
    dates = pd.Series(index=index, data=index)
    rebalance_dates = dates.groupby(index.to_period("M")).max().tolist()
    return pd.DatetimeIndex(rebalance_dates)
def get_week_end_rebalance_dates(index: pd.DatetimeIndex):
    dates = pd.Series(index=index, data=index)
    rebalance_dates = dates.groupby(index.to_period("W")).max().tolist()
    return pd.DatetimeIndex(rebalance_dates)


# =========================================================
# 6. 核心回测函数
# =========================================================
def backtest_cross_sectional_strategy(
    close_df: pd.DataFrame,
    signal_df: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    top_n=10,
    fee_rate=0.001,
):
    """
    参数
    ----
    close_df: 收盘价矩阵
    signal_df: 信号矩阵，index/columns 和 close_df 对齐
    rebalance_dates: 调仓日期列表
    top_n: 每次持有前N只股票
    fee_rate: 单边手续费，比如0.001 = 10bp

    逻辑
    ----
    - 在调仓日收盘后根据当日 signal 选股
    - 下一交易日开盘到下一次调仓前持有
    - 这里简化用“次日收盘收益近似日收益持有”，原型框架够用
    - 更严谨可扩展成 open-to-open / close-to-close / VWAP成交
    """
    close_df = close_df.sort_index()
    signal_df = signal_df.reindex_like(close_df)

    daily_ret = close_df.pct_change().fillna(0.0)
    all_dates = close_df.index

    weights = pd.DataFrame(0.0, index=all_dates, columns=close_df.columns)

    rebalance_dates = [d for d in rebalance_dates if d in all_dates]

    prev_weights = pd.Series(0.0, index=close_df.columns)

    for i, dt in enumerate(rebalance_dates):
        sig = signal_df.loc[dt].dropna()

        # 过滤掉当日没有价格的股票
        tradable = close_df.loc[dt].dropna().index
        sig = sig[sig.index.isin(tradable)]

        if len(sig) == 0:
            target_weights = pd.Series(0.0, index=close_df.columns)
        else:
            selected = sig.sort_values(ascending=False).head(top_n).index
            target_weights = pd.Series(0.0, index=close_df.columns)
            if len(selected) > 0:
                target_weights.loc[selected] = 1.0 / len(selected)

        # 持仓区间：从当前调仓日之后，到下一调仓日（含前一日）
        if i < len(rebalance_dates) - 1:
            next_dt = rebalance_dates[i + 1]
            holding_dates = all_dates[(all_dates > dt) & (all_dates <= next_dt)]
        else:
            holding_dates = all_dates[all_dates > dt]

        for hold_dt in holding_dates:
            weights.loc[hold_dt] = target_weights.values

        prev_weights = target_weights.copy()

    # 组合日收益：用前一日权重乘当日收益，避免未来函数
    shifted_weights = weights.shift(1).fillna(0.0)
    gross_portfolio_ret = (shifted_weights * daily_ret).sum(axis=1)

    # 调仓成本：权重变化的绝对值和 / 2 可视作换手的一种定义
    turnover = weights.diff().abs().sum(axis=1).fillna(0.0)
    cost = turnover * fee_rate

    net_portfolio_ret = gross_portfolio_ret - cost
    nav = (1.0 + net_portfolio_ret).cumprod()

    return {
        "weights": weights,
        "daily_returns": net_portfolio_ret,
        "gross_daily_returns": gross_portfolio_ret,
        "turnover": turnover,
        "nav": nav
    }


# =========================================================
# 7. 跑一个完整例子
# =========================================================
def run_example():
    # -------- 下载数据 --------
    open_df, high_df, low_df, close_df, volume_df = download_price_data(
        TICKERS,
        start="2018-01-01",
        end="2025-01-01",
        auto_adjust=True
    )

    print("成功下载股票数:", close_df.shape[1])
    print("数据区间:", close_df.index.min(), "->", close_df.index.max())

    # -------- 信号 --------
    sig1 = momentum_signal(close_df, lookback=60, skip=5)
    sig2 = price_reversal(close_df, lookback=5)
    sig3 = reversal_and_momentum(close_df)

    # -------- 调仓日 --------
    rebalance_dates = get_week_end_rebalance_dates(close_df.index)

    # -------- 回测 --------
    result1 = backtest_cross_sectional_strategy(
        close_df=close_df,
        signal_df=sig1,
        rebalance_dates=rebalance_dates,
        top_n=10,
        fee_rate=0.001
    )
    result2 = backtest_cross_sectional_strategy(
        close_df=close_df,
        signal_df=sig2,
        rebalance_dates=rebalance_dates,
        top_n=10,
        fee_rate=0.001
    )
    result3 = backtest_cross_sectional_strategy(
        close_df=close_df,
        signal_df=sig3,
        rebalance_dates=rebalance_dates,
        top_n=10,
        fee_rate=0.001
    )

    nav1 = result1["nav"]
    daily_returns1 = result1["daily_returns"]
    nav2 = result2["nav"]
    daily_returns2 = result2["daily_returns"]
    nav3 = result3["nav"]
    daily_returns3 = result3["daily_returns"]

    # -------- 绩效 --------
    stats1 = performance_summary(daily_returns1, nav1, freq=252)
    stats2 = performance_summary(daily_returns2, nav2, freq=252)
    print("\n绩效指标")
    for k, v in stats1.items():
        print(f"{k}: {v:.4f}")

    print(f"平均日换手: {result1['turnover'].mean():.4f}")
    print((nav1 - nav2).abs().max())

    # -------- 画图 --------
    common_index = nav1.index.intersection(nav2.index)
    #把两个策略放在同一张图上来对比改进/退化
    nav1 = nav1.loc[common_index]
    nav2 = nav2.loc[common_index]
    nav3 = nav3.loc[common_index]
    plt.figure(figsize=(11, 5))
    plt.plot(nav1.index, nav1.values,label = 'momentum')
    plt.plot(nav2.index, nav2.values,label='price_reversal')
    plt.plot(nav3.index, nav3.values,label='mom_revers')
    plt.title("Cross-sectional Momentum Backtest NAV")
    plt.xlabel("Date")
    plt.ylabel("NAV1 vs NAV2")
    plt.grid(True)
    plt.legend()
    plt.show()

    # -------- 看最后一期持仓 --------
    last_weights = result1["weights"].iloc[-1]
    last_holdings = last_weights[last_weights > 0].sort_values(ascending=False)
    print("\n最后一期持仓:")
    print(last_holdings)

    return {
        "open": open_df,
        "high": high_df,
        "low": low_df,
        "close": close_df,
        "volume": volume_df,
        "signal": sig1,
        "rebalance_dates": rebalance_dates,
        "result": result1,
        "stats": stats1
    }


if __name__ == "__main__":
    outputs = run_example()