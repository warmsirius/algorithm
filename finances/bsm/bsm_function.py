# -*- coding: utf-8 -*-
"""
Black-Scholes Model的欧洲看涨期权价值

"""


def bsm_call_value(S0, K, T, r, sigma):
    """
    BSM模型的欧洲看涨期权价值的分析公式。

    Parameters
    ----------
    S0 : float
        初始股票/指数价格(即标的资产/现价).
    K : float
        行权价格.
    T : float
        到期时间.(以年为单位)
    r : float
        固定的无风险短期利率.
    sigma : TYPE
        波动率.

    Returns
    -------
    value : float
        欧洲看涨期权的现价
    """
    from math import log, sqrt, exp
    from scipy import stats
    
    S0 = float(S0)
    d1 = (log(S0 / K) + (r + 0.5 * sigma ** 2 * T)) / (sigma * sqrt(T))
    d2 = (log(S0 / K) + (r - 0.5 * sigma ** 2 * T)) / (sigma * sqrt(T))
    value = (S0 * stats.norm.cdf(d1, 0.0, 1.0) - K * exp(-r * T) * stats.norm.cdf(d2, 0.0, 1.0))
    return value


def bsm_vega(S0, K, T, r, sigma):
    """
    BSM模型中欧式期权的Vega.

    Parameters
    ----------
    S0 : float
        初始股票/指数价格(即标的资产/现价).
    K : float
        行权价格.
    T : float
        到期时间.(以年为单位)
    r : float
        固定的无风险短期利率.
    sigma : TYPE
        波动率.

    Returns
    -------
    vega : float
        BSM期权定价公式对sigma的偏导数.
    """
    from math import log, sqrt
    from scipy import stats
    
    S0 = float(S0)
    d1 = (log(S0 / K) + (r + 0.5 * sigma ** 2 * T)) / (sigma * sqrt(T))
    vega = S0 * stats.norm.pdf(d1, 0.0, 1.0) * sqrt(T)
    return vega


def bsm_call_imp_vol(S0, K, T, r, C0, sigma_est, it=100):
    """
    BSM模型下欧式看涨期权的隐含波动率.

    Parameters
    ----------
    S0 : float
        初始股票/指数价格(即标的资产/现价).
    K : float
        行权价格.
    T : float
        到期时间.(以年为单位)
    r : float
        固定的无风险短期利率.
    C0 : float
        期权市场价格.
    sigma_est : TYPE
        隐含波动率的初始估计值.
    it : integer
        迭代次数.

    Returns
    -------
    sigma_est: float
        数值方法求解得到的隐含波动率估计值
    """
    for i in range(it):
        if not 0.0001 < sigma_est < 100:  # 发散保护
            break
        sigma_old = sigma_est
        sigma_est -= ((bsm_call_value(S0, K, T, r, sigma_est) - C0) / bsm_vega(S0, K, T, r, sigma_est))
        if abs(sigma_est - sigma_old) < 1e-8:  # 已收敛,提前结束
            break
    return sigma_est


