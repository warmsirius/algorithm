# -*- coding: utf-8 -*-
# 加载 S&P 500 指数历史数据(雅虎财经,代码 ^GSPC)
# 注:原书用的 pandas.io.data 模块在 pandas 0.19(2016)已被移除,
#     现代替代方案是 yfinance 库(pip install yfinance)

import numpy as np
import pandas as pd
import yfinance as yf  # 雅虎财经数据接口的现行标准库
import matplotlib.pyplot as plt

# 下载区间:沿用原书的 2000-01-01 ~ 2014-04-14(想取最新数据把 END 改成今天即可)
START = "2000-01-01"
END = "2014-04-15" # yfinance包END默认不取值

# ^GSPC 是雅虎财经里 S&P 500 指数的代码
# auto_adjust=True(新版默认):返回的 OHLC 已按拆股/分红调整,Close 即调整后收盘价
# 返回的 DataFrame 按日期升序排列,列的语义:
#   Open   —— 开盘价:该交易日指数开盘时的水平值
#   High   —— 最高价:该交易日指数达到过的最高水平
#   Low    —— 最低价:该交易日指数达到过的最低水平
#   Close  —— 收盘价:该交易日收盘时的水平值(金融分析最常用的一列,
#             对数收益率、波动率、移动平均等通常都基于它计算)
#   Volume —— 成交量:该交易日 S&P 500 成分股的总成交股数
# 列索引是双层(价格类型, 指数代码),单代码下载时第二层恒为 ^GSPC
sp500 = yf.download("^GSPC", start=START, end=END)

sp500.info()  # 概览:行数(交易日)、各列的类型和非空计数
# print(sp500.head())  # 看前几行,确认数据形状正常
# print(sp500.tail())  # 看最后几行,确认结束日期正确

# =========画图1:收盘价时间序列=========
# 双层列索引下用元组精确取单列,得到 Series(图例不再多出 ^GSPC 一层)
close = sp500[("Close", "^GSPC")]  # 收盘价 Series(索引=交易日,值=指数水平)
close.plot(grid=True, figsize=(8, 5), title="S&P 500 index level")  # 一条线:2000-2014 走势
plt.show()

# =========趋势策略数据:42日 / 252日移动平均=========
# 思路:用短期(2个月=42个交易日)和长期(1年=252个交易日)移动平均刻画趋势,
#       短均线在上=看涨区间,短均线在上之下=看跌区间(后续据此生成交易信号)
# 注:pd.rolling_mean 旧API在 pandas 0.18(2016)已移除,现写法是 列.rolling(window).mean()
sp500["42d"] = np.round(close.rolling(window=42).mean(), 2)   # 42日均线:短趋势,前41行无值(需42个数据点)
sp500["252d"] = np.round(close.rolling(window=252).mean(), 2) # 252日均线:长趋势,前251行无值
# 42d列的语义:最近42个收盘价的简单平均;252d同理——均线值本身是"过去一段时间的典型水平"

print(sp500[["Close", "42d", "252d"]].tail())  # 查看最后5行:Close是实际价格,42d/252d是均线的当前值
# (脚本环境末尾表达式不自动显示,必须 print;notebook 里可直接写 tail())


# =========画图2:收盘价与两条均线叠加对比=========
# 三条线画进同一坐标系:价格穿过均线的变化就是趋势转变的直观信号
plt.figure(figsize=(10, 6))  # figsize 只需在建画布时给一次(后续plot传的figsize会被忽略)
sp500[("Close", "^GSPC")].plot(label="Close", legend=True, grid=True)
sp500["42d"].plot(label="42d", legend=True)
sp500["252d"].plot(label="252d", legend=True)
plt.grid(True)
plt.xlabel("date")        # x轴:交易日
plt.ylabel("index level") # y轴:指数水平
plt.show()


# ===================设计规则生成趋势信号===================
'''
规则如下(基于两条均线的差值判断市场状态/Regime):
* 买入信号(做多,+1)
    42天趋势第一次高于252天趋势 SD 点        ← 短均线明显在上,趋势向上
* 等待(空仓,0)
    42天趋势在252天趋势的 +/-SD 点范围内     ← 死叉金叉边缘的震荡区,不下注
* 卖出信号(做空,-1)
    42天趋势第一次低于252天趋势 SD 点        ← 短均线明显在下,趋势向下
注:SD 阈值的作用是"缓冲带",避免两均线纠缠时信号来回翻转(whipsaw)
'''

# 差值列:衡量两条均线的距离——为正且大=强上升趋势,为负且大=强下降趋势
# 注:两列前段 NaN 位置(<=41 / <=252 行)相减结果也是 NaN,不参与信号
sp500["42-252"] = sp500["42d"] - sp500["252d"]
print(sp500["42-252"].tail())  # 查看最近5天的均线差值(脚本环境需显式print)

# Regime 列:把连续的差值离散成三种市场状态(投资体制)
SD = 50  # 信号阈值:均线差超过 ±50 点才算"趋势确立",±50 内视为震荡
# 两步 np.where 实现三分支:先定 +1/0,再用 -1 覆盖满足空头条件的行
# (NaN > SD 恒为 False → NaN 行落入 0,即数据不足的前段视为"不交易",合理)
sp500['Regime'] = np.where(sp500['42-252'] > SD, 1, 0)          # 第1步:强上行=1,其余=0
sp500['Regime'] = np.where(sp500['42-252'] < -SD, -1, sp500["Regime"])  # 第2步:强下行覆盖为-1
print(sp500["Regime"].value_counts())  # 统计三种状态各出现多少个交易日(1=多头天数,-1=空头天数,0=观望)


# =========画图4:Regime 时间序列(阶梯图)=========
# 三种市场状态随时间的切换:+1=做多,0=观望,-1=做空;平台=一种状态持续期,跳变=信号切换
plt.figure(figsize=(8, 6))
sp500["Regime"].plot(lw=1.5)
plt.ylim([-1.1, 1.1])  # y轴留半个格子的余量,让 ±1 的平台和 0 线都完整可见
plt.show()

# =========策略回测:与买入持有基准对比=========
# 计算每日的对数收益率
# Market列:指数当日对数收益率 = log(今日收盘 / 昨日收盘)
#   用对数收益的原因:各日对数收益直接相加 = 累计总收益(log(a·b)=log a+log b),无需连乘
#   第一行 shift(1) 产生 NaN(没有"昨日"),不参与累计
sp500["Market"] = np.log(sp500["Close"] / sp500["Close"].shift(1))
# Strategy列:策略每日收益 = 昨日状态 × 今日市场收益
#   Regime.shift(1) 是关键——防"未来函数":今日收盘才能算出今日Regime,
#   它只能指导你**明天**的仓位;不shift就等于用收盘后才知道的信息赚当天的钱,回测必虚高
#   状态含义:×1=做多指数,吃当日涨跌;×-1=做空,指数跌你赚;×0=空仓,当日盈亏为0
sp500["Strategy"] = sp500["Regime"].shift(1) * sp500["Market"]
# 可视化:两列分别"逐日累加对数收益"再 exp 还原,得到 1 元本金的增长曲线
# Market线 = 买入持有基准(一直拿着指数);Strategy线 = 均线趋势策略
# 两线的最终高度差 = 趋势策略相对基准多赚(或亏掉)的倍数
sp500[["Market", "Strategy"]].cumsum().apply(np.exp).plot(grid=True, figsize=(8, 5))
