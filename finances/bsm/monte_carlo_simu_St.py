"""
蒙特卡洛模拟: 欧式期权估值
3种方式实现(目前完成方式1、2、3):
    -1.纯Python
    -2.向量化Numpy
    -3.全向量化Numpy
"""

# ======================1.纯Python======================
from time import time                # 计时用
from math import exp, sqrt, log      # exp/sqrt 用于模拟步;log 本版未用到(BSM公式才需要)
from random import gauss, seed       # gauss:抽标准正态随机数;seed:固定随机种子

seed(20000)   # 固定随机种子,保证每次运行生成同一批随机数,结果可复现
t0 = time()  # 记录开始时刻,末尾算耗时

# 参数
S0 = 100.     # 初始股票指数
K = 105.      # 行权价
T = 1.0       # 到期时间1年
r = 0.05      # 无风险利率
sigma = 0.2   # 波动率
M = 50        # 时间步数:把到期时间 T 切成 50 步
dt = T / M    # 每步时长 = 1/50 年 = 0.02
I = 250000    # 模拟路径条数(25万条)

S = []                            # 装 I 条路径,每条是长度 M+1=51 的价格序列
for i in range(I):                # 逐条路径
    path = []                     # 本条路径的时间序列
    for t in range(M + 1):        # t = 0..50 共 51 个时点
        if t == 0:
            path.append(S0)       # 起点 = 初始价格 S0,无随机性
        else:
            z = gauss(0.0, 1.0)   # 抽一个标准正态随机数作为本步随机冲击
            # GBM 离散精确解: S(t) = S(t-1)*exp[(r - σ²/2)dt + σ·√dt·z]
            # 漂移项 (r-0.5σ²)dt 确定性(风险中性世界用 r);波动项 σ√dt·z 随机
            St = path[t-1] * exp((r - 0.5 * sigma ** 2) * dt + sigma * sqrt(dt) * z)
            path.append(St)
    S.append(path)

# 估值:看涨到期收益 max(S_T - K, 0) 对 I 条路径取均值,再按 exp(-r*T) 贴现回今天
# 即 蒙特卡洛定价原理:期权价 ≈ 风险中性测度下到期收益期望的贴现
C0 = exp(-r * T) * sum([max(path[-1] - K, 0) for path in S]) / I

# 纯Python版结果
tpy = time() - t0                                # 纯Python版总耗时
print("=== 1.纯Python ===")                      # 打印区分方法
print("European Option Value: %7.3f" % C0)       # 期权价格估计值
print("Duration in Seconds: %7.3f" % tpy)        # 耗时(纯Python双循环较慢,是向量化版本要改进的点)


# ======================2.Numpy向量化======================
# 与方式1的区别:不再逐路径逐时点循环,外层只剩时间步一个循环,
# 将伪随机数以向量化方式、然后利用np的矩形结构，存储m+1 x I，每个时间点(行)的I个路径(列)
# I 条路径的随机数与更新用 numpy 向量一次算完
import math
import numpy as np
from time import time

rng = np.random.default_rng(20000)   # Generator 对象写法(新版API):固定种子保证可复现;与方式1的 random.seed(20000) 是两套独立系统,不共享状态
t0 = time()

# 参数(与方式1完全相同)
S0 = 100.     # 初始股票指数
K = 105.      # 行权价
T = 1.0       # 到期时间1年
r = 0.05      # 无风险利率
sigma = 0.2   # 波动率
M = 50        # 时间步数:把到期时间 T 切成 50 步
dt = T / M    # 每步时长 = 1/50 年 = 0.02
I = 250000    # 模拟路径条数(25万条)

# 矩阵布局改为 (M+1) 行 × I 列:每行是一个时点,每列是一条路径
S = np.zeros((M+1, I))
S[0] = S0     # 第0行(t=0时点)全部设为初始价格 S0;方式1的 path.append(S0) 等价于此步
for t in range(1, M+1):
    # z = np.random.standard_normal(I)   # 一次性抽 I 个标准正态数(对应 I 条路径)【旧代码:建议更新为下列代码】
    z = rng.standard_normal(I)
    # 同一公式向量化:S[t] = S[t-1]*exp[(r-σ²/2)dt + σ√dt·z],对整行 I 条路径同时更新
    S[t] = S[t-1] * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * math.sqrt(dt) * z)

# 估值与方式1等价,只是"对每条路径"换成了对整个终值行 S[-1] 向量化:
# np.maximum(...,0) 逐元素取 max;np.sum 对 I 条路径求和;math.exp 贴现
C0 = math.exp(-r * T) * np.sum(np.maximum(S[-1] - K, 0)) / I

tnp2 = time() - t0                                    # NumPy向量化版总耗时
print("=== 2.Numpy向量化 ===")                        # 打印区分方法
print("European Option Value: %7.3f" % C0)            # 期权价格估计值
print("Duration in Seconds: %7.3f" % tnp2)            # 耗时


# ======================3.Numpy全向量化======================
# "全向量化":连方式2剩的"时间步循环"也去掉——
# 一次性生成 (M, I) 全部随机数,再用 np.cumsum 沿时间轴(axis=0)把每步对数收益累加,
# 一步得到 t=1..M 各时点、I 条路径。数学上仍是 GBM 对数离散(精确解,非近似欧拉):
# log S(t) = log S(t-1) + (r - σ²/2)dt + σ·√dt·z
import math
import numpy as np
from time import time

rng = np.random.default_rng(20000)   # 同方式2:Generator 对象固定种子,保证可复现
t0 = time()

# 参数(与方式1完全相同)
S0 = 100.     # 初始股票指数
K = 105.      # 行权价
T = 1.0       # 到期时间1年
r = 0.05      # 无风险利率
sigma = 0.2   # 波动率
M = 50        # 时间步数:把到期时间 T 切成 50 步
dt = T / M    # 每步时长 = 1/50 年 = 0.02
I = 250000    # 模拟路径条数(25万条)

# 一次性生成 (M+1, I) 全部随机冲击
rn = rng.standard_normal((M+1, I))
# 对数增量矩阵:每格 = 路径 i 从 t-1 到 t 的对数价格变化 = 漂移(确定) + σ√dt·rn(随机)
log_increments = (r - 0.5 * sigma ** 2) * dt + sigma * math.sqrt(dt) * rn
log_increments[0] = 0.0   # 纠偏施加在增量层面:t=0 没有时间流逝——无漂移、无冲击
                          # (书上原版只在价格层 S[0]=S0 覆盖,z₀和漂移仍被 cumsum 带入后续行)
# 增量沿时间轴(axis=0)累加 = 各时点总对数变化;exp 还原成价格倍数;×S0 得绝对价格
log_prices = np.cumsum(log_increments, axis=0)
S = S0 * np.exp(log_prices)
S[0] = S0   # t=0 行 = 初始价(此时第0行增量为0,cumsum后本来就是S0,此行仅为保险/与书上写法对齐)

# 估值同前两版;用 np.sum 而非内置 sum(内置 sum 对 ndarray 逐元素 Python 循环,慢一个量级)
C0 = math.exp(-r * T) * np.sum(np.maximum(S[-1] - K, 0)) / I

tnp3 = time() - t0                                    # NumPy全向量化版总耗时
print("=== 3.Numpy全向量化 ===")                      # 打印区分方法
print("European Option Value: %7.3f" % C0)            # 期权价格估计值
print("Duration in Seconds: %7.3f" % tnp3)            # 耗时



# =========画图1:前10条模拟路径=========
import matplotlib.pyplot as plt
plt.plot(S[:, :10])        # S[:, :10]:冒号给时间维(全部51个时点),:10取前10条路径;每列是一条曲线
plt.grid(True)             # 网格便于读数
plt.xlabel("time step")    # x轴:时间步编号 0~50(未传x数据时matplotlib自动用行号)
plt.ylabel("index level")  # y轴:指数水平值(初始100点,随GBM漂移+波动演化)
plt.show()

# =========画图2:到期时刻指数水平的频率分布直方图=========
# S[-1] 是 (I,) 向量:25万条路径在到期(t=50)时刻的指数水平;直方图展示其分布形状
# 对数正态:右偏、无负值——正是GBM到期价格的理论分布形态
plt.figure(figsize=(8, 6))       # 新建 8x6 英寸画布(注意 figure(8,6) 的 8 是画布编号,不是尺寸)
plt.hist(S[-1], bins=50)         # bins=50:把取值范围(约40~244)切成50个等宽桶,数每桶落多少条路径
plt.grid(True)
plt.xlabel("index level")        # x轴:到期指数水平(不是期权价值!期权价值是 max(S_T-K,0),另算的量)
plt.ylabel("frequency")          # y轴:落在该区间的路径条数
plt.ylim(0, 25000)               # y轴上限25000:最高柱约2万,留出余量不裁剪(默认上限约2.2万会更贴顶)
plt.show()


# =========画图3:期末期权内在价值的频率分布直方图=========
# 内在价值 = max(S_T - K, 0):看涨期权在到期日的价值下限
# 与画图2同一条 S[-1],只是把每个指数水平换成对应期权价值后画分布
plt.figure(figsize=(8, 6))
plt.hist(np.maximum(S[-1]-K, 0), bins=50)
plt.grid(True)
plt.xlabel("option inner value")     # x轴:期权内在价值(这次标签和数据终于对上了)
plt.ylabel("frequency")              # y轴:落在该区间的路径条数
plt.ylim(0, 50000)
# 注意不设 ylim:约54%的路径到期时 S_T<K,内在价值为0,零值柱高达~14.7万;
plt.show()