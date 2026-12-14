# -*- coding: utf-8 -*-
# VSTOXX 指数期权隐含波动率计算
# 思路:对每个期权,用与其到期日相同的期货价格作 forward,
# 筛选行权价在 forward ±tol 范围内的期权,再用 BSM 公式反解隐含波动率。

# 标的不是股价,而是 VSTOXX 波动率指数 2014-03-31 的收盘价
V0 = 17.6639
r = 0.01  # 无风险利率(定价折现用)

# 其他所有输入参数(T、K),都由期权数据给出
# 任何时刻都有8种可交易的VSTOXX期货,到期日是下8个月的第三个周五
# futures_data:
#         DATE   MATURITY  PRICE    TTM  EXP_YEAR  EXP_MONTH
# 0 2014-03-31 2014-04-18  17.85  0.049    2014.0        4.0
# 1 2014-03-31 2014-05-16  19.55  0.126    2014.0        5.0
# 2 2014-03-31 2014-06-20  19.95  0.222    2014.0        6.0
# 3 2014-03-31 2014-07-18  20.40  0.299    2014.0        7.0
# 4 2014-03-31 2014-08-15  20.70  0.375    2014.0        8.0
# 5 2014-03-31 2014-09-19  20.95  0.471    2014.0        9.0
# 6 2014-03-31 2014-10-17  21.05  0.548    2014.0       10.0
# 7 2014-03-31 2014-11-21  21.25  0.644    2014.0       11.0

# options_data.info(): 395种看涨期权
# <class 'pandas.DataFrame'>
# Index: 395 entries, 0 to 394
# Data columns (total 8 columns):
#  #   Column     Non-Null Count  Dtype
# ---  ------     --------------  -----
#  0   DATE       395 non-null    datetime64[ns]
#  1   MATURITY   395 non-null    datetime64[ns]
#  2   STRIKE     395 non-null    float64
#  3   PRICE      395 non-null    float64
#  4   TTM        395 non-null    float64
#  5   EXP_YEAR   395 non-null    int64
#  6   EXP_MONTH  395 non-null    int64
#  7   TYPE       395 non-null    str
# dtypes: datetime64[ns](2), float64(3), int64(2), str(1)
# memory usage: 28.2 KB

import pandas as pd

# 读取 HDF5 文件,with 块结束时自动关闭
with pd.HDFStore('./dataset/vstoxx_data_new.h5') as h5:
    futures_data = h5['futures_data']   # 8 个期货:DATE, MATURITY, PRICE, TTM, ...
    options_data = h5['options_data']   # 395 个看涨期权:DATE, MATURITY, STRIKE, PRICE, ...

futures_data.info()
options_data.info()


from bsm_function import bsm_call_imp_vol  # 导入隐含波动率求解函数(牛顿迭代)
tol = 0.5  # 行权价筛选容差:只处理 forward*(1-tol) < K < forward*(1+tol) 的期权

options_data["IMP_VOL"] = 0.0  # 先显式建列,未处理的行保持 0(可改为 NaN)

for option in options_data.index:  # 逐行遍历 395 个期权(行号 0~394)
    # 找到与该期权到期日相同的期货价格作为 forward:
    # 布尔筛选期货表 -> 取 PRICE 列 -> .values[0] 取第一个值
    forward = futures_data[futures_data["MATURITY"] == options_data.loc[option]["MATURITY"]]["PRICE"].values[0]
    # 跳过行权价偏离 forward 太远的深度虚值/实值期权(反解不出有意义的波动率)
    if (forward * (1 - tol) < options_data.loc[option]["STRIKE"] < forward * (1 + tol)):
        # BSM 反解:已知 V0、K、TTM、r、期权市价 PRICE,从 sigma_est=2.0 开始迭代 100 次
        imp_vol = bsm_call_imp_vol(
        V0,
        options_data.loc[option]["STRIKE"],
        options_data.loc[option]["TTM"],
        r,
        options_data.loc[option]["PRICE"],
        sigma_est=2.,
        it=100)
        # 结果写回 IMP_VOL 列(单步 .loc[行, 列] 赋值,兼容新版 pandas 的 Copy-on-Write)
        options_data.loc[option, "IMP_VOL"] = imp_vol

# =========画图=========
# 只保留算出了隐含波动率的期权(IMP_VOL > 0),其余深度期权反解无意义,不画
plot_data = options_data[options_data["IMP_VOL"] > 0]

# ---------- 旧版画图(保留备用):布尔筛选逐个到期日取数据 ----------
# maturities = sorted(set(options_data["MATURITY"]))
# import matplotlib.pyplot as plt
# plt.figure(figsize=(8, 6))
# for maturity in maturities:
#     data = plot_data[plot_data["MATURITY"] == maturity]
#     plt.plot(data["STRIKE"], data["IMP_VOL"], label=maturity.date(), lw=0.5)
#     plt.plot(data["STRIKE"], data["IMP_VOL"], 'r.')
# plt.grid(True); plt.xlabel("strike")
# plt.ylabel("implied volatility of volatility"); plt.legend(); plt.show()

# ---------- 新版画图:groupby 清洗重复点 + 按到期日迭代 ----------
# 数据清洗:按(到期日, 行权价)两列分组,把曲线上的重复点合并成一行
# 组内只有一行时 sum() 原值通过;有重复行时自动合并;reset_index 把两个键还原成普通列
clean = (plot_data.groupby(["MATURITY", "STRIKE"])["IMP_VOL"]
         .sum().reset_index())

import matplotlib.pyplot as plt
plt.figure(figsize=(8, 6))  # 画布 8x6 英寸
for maturity, data in clean.groupby("MATURITY"):  # 每个到期日一条曲线,组内是该到期日的所有点
    # 第1层:细线连出波动率随行权价变化的轮廓(lw=0.5 控制线宽),label 进图例
    plt.plot(data["STRIKE"], data["IMP_VOL"], label=maturity.date(), lw=0.5)
    # 第2层:'r.' = 红色点标记、不连线,叠在上面标出真实数据点位置;
    # 数据点行权价分布不均,线段稀疏处只是视觉近似,红点用于区分真数据与连线
    plt.plot(data["STRIKE"], data["IMP_VOL"], 'r.')
plt.grid(True)       # 网格便于读数
plt.xlabel("strike")
plt.ylabel("implied volatility of volatility")
plt.legend()         # 图例显示各条曲线对应的到期日
plt.show()
