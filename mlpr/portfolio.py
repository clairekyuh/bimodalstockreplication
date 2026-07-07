import numpy as np
import pandas as pd

from mlpr.globals import *


class SPortfolio:
    def __init__(self, r: dict=None, v: dict=None):
        self.property: pd.DataFrame = None
        if r is not None: self.__set_positions(r, v)

    def __set_positions(self, r: dict, v: dict=None):
        ret = np.zeros(len(r))
        val = np.ones(len(r))

        for i, month in enumerate(r):
            if len(r[month]) == 0: continue  # no positions in the month

            if v is None or not v:
                ret[i] = np.average(r[month])
            else:
                ret[i] = np.average(r[month], weights=v[month])
                val[i] = np.sum(v[month])

            if ret[i] <= -1:
                raise Exception(f"Invalid return in month {month}: {ret[i]}.")

        self.property = pd.DataFrame(index=list(r.keys()))  # initialize with 0
        self.property['ret'] = ret
        self.property['val'] = val

    # def __getattr__(self, item):
    #     """item: ret: return, val: value
    #     """
    #     return self.property[item]

    def copy(self, start_month=None, end_month=None):
        pf = SPortfolio()
        if start_month is None:
            pf.property = self.property.copy()
        else:
            pf.property = self.property[self.property.index >= start_month & self.property.index < end_month].copy()
        return pf

    def period(self):
        return [self.property.index[0], self.property.index[-1]+1]

    def return_series(self, start_month=None, end_month=None): # start_month <= m < end_month
        if start_month is None:
            return self.property.ret.values
        else:
            return self.property.ret.loc[start_month:end_month-1].values

    def cum_return_series(self, start_month=None, end_month=None, zero_start=False): # start_month <= m < end_month
        r = self.return_series(start_month, end_month)
        cum_r = np.log(1+r).cumsum()  # assume log-return
        if zero_start: cum_r = cum_r-cum_r[0]
        return cum_r

    def mean_return(self, start_month=None, end_month=None): # start_month <= m < end_month
        r = self.return_series(start_month, end_month)
        return r.mean()

    def std_return(self, start_month=None, end_month=None): # start_month <= m < end_month
        r = self.return_series(start_month, end_month)
        return r.std()

    def cum_return(self, start_month=None, end_month=None): # start_month <= m < end_month
        r = self.return_series(start_month, end_month)
        return np.log(1+r).sum()  # assume log-return

    def sharpe_ratio(self, start_month=None, end_month=None): # start_month <= m < end_month
        r = self.return_series(start_month, end_month)
        return r.mean()/r.std()

    def succdown(self, start_month=None, end_month=None): # start_month <= m < end_month
        cum_r = self.cum_return_series(start_month, end_month)

        succdown = np.zeros_like(cum_r)
        duration = np.zeros_like(cum_r)
        base = 0
        for t in range(len(cum_r)):
            if cum_r[t] > 0:
                base = cum_r[t]
            succdown[t] = base - cum_r[t]
            if succdown[t] == 0:
                duration[t] = 0
            else:
                duration[t] = duration[t-1]+1  if t > 0 else 1

        return succdown, duration

    def max_succdown(self, start_month=None, end_month=None): # start_month <= m < end_month
        succdown, duration = self.succdown(start_month, end_month)
        t =succdown.argmax()
        month = start_month+t if start_month else self.property.index[0]+t
        return succdown[t], duration[t], month
        # i = np.argmax(np.maximum.accumulate(cum_r) - cum_r)  # end of the period
        # j = np.argmax(cum_r[:i])  # start of period

    def drawdown(self, start_month=None, end_month=None): # start_month <= m < end_month
        cum_r = self.cum_return_series(start_month, end_month)

        drawdown = np.zeros_like(cum_r)
        duration = np.zeros_like(cum_r).astype(int)
        pre_max = 0
        for t in range(len(cum_r)):
            pre_max = max(pre_max, cum_r[t])
            drawdown[t] = pre_max - cum_r[t]
            if drawdown[t] == 0:
                duration[t] = 0
            else:
                duration[t] = duration[t-1]+1  if t > 0 else 1

        return drawdown, duration

    def max_drawdown(self, start_month=None, end_month=None): # start_month <= m < end_month
        drawdown, duration = self.drawdown(start_month, end_month)
        t = drawdown.argmax()
        emonth = start_month+t if start_month else self.property.index[0]+t # mdd start month
        return drawdown[t], duration[t], emonth

    def performance(self, start_month=None, end_month=None, annualized=True): # start_month <= m < end_month
        r = self.return_series(start_month, end_month)
        cum_r = np.log(1+r).sum()
        mean_r = r.mean()
        std_r = r.std()
        sharpe = mean_r/std_r
        if annualized:
            mean_r *= 12
            std_r *= np.sqrt(12)
            sharpe *= np.sqrt(12)
        return cum_r, mean_r, std_r, sharpe


def long_short_lportfolio(l_port: SPortfolio(), s_port: SPortfolio(), w_s=1):
    ls_port = SPortfolio()
    ls_port.property = l_port.property - np.multiply(w_s, s_port.property)

    # check return < -1
    ni = ls_port.property.ret <= -1
    if any(ni):
        log(f"WARNING: Portfolio returns <= -1 replaced by -0.99\n {ls_port.property.ret[ni]}")
        ls_port.property.ret.loc[ni] = -0.99
    return ls_port


def create_quantile_portfolios(ret, classes, num_class, val=None, period=None, ls=True, w_s=1):
    portfolios = []  # quantile portfolios

    if period is None:
        months = ret.keys()
    else:
        months = range(*period)

    for cls in range(num_class):
        ret_c = {}
        val_c = {}
        for m in months:
            idx = classes[m] == cls
            ret_c[m] = ret[m][idx]
            if val is not None: val_c[m] = val[m][idx]

        portfolios.append(SPortfolio(ret_c, val_c))

    if ls: portfolios.append(long_short_lportfolio(portfolios[0], portfolios[-1], w_s))
    return portfolios
