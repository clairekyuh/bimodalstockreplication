import numpy as np
import pandas as pd

from .globals import *

EW = 'ew'
VW = 'vw'

def add_sold_position(position):
    # Fill sold positions: when a stock is excluded from the portfolio, a position with val1=0 should be added for
    # correct transaction cost calculation.
    dates = position.index.unique()
    dates = pd.DataFrame(dates, columns=['date'])
    dates['date0'] = dates.date.shift(1)
    past_position = position.merge(dates, left_on='date', right_on='date0')
    past_position = past_position.drop(columns=['date0']).set_index('date')
    position = position.merge(past_position['permno'], 'outer', on=['date', 'permno'],
                              sort=True)  # .sort_values(['date','permno'])
    position = position.fillna(0)
    return position

def add_transaction_cost(portfolio, position, fposition, costfcn=None):
    position['val0'] = position.groupby('permno').val1.shift(1).fillna(0)
    # Set the cost of the first date = 0
    date0 = portfolio.index.min()
    position.loc[date0, 'val0'] = position.loc[date0, 'val']
    position['dval'] = np.abs(position.val - position.val0)

    if costfcn is None:
        position['cost'] = 0
    elif costfcn == TransactionCost:
        position['cost'] = costfcn.get_cost(position)
    elif callable(costfcn):
        vcostfcn = np.vectorize(costfcn)
        position['cost'] = vcostfcn(position.val, position.val0)
    else:  # constant transaction cost
        position['cost'] = costfcn * position.dval
    portfolio[['cost', 'tover']] = position.groupby('date')[['cost', 'dval']].sum()
    portfolio.tover = portfolio.tover / portfolio.val

    portfolio['netret'] = portfolio.ret - portfolio.cost / portfolio.val
    portfolio['grossret'] = portfolio.ret

    return portfolio, position, fposition


def make_portfolio_from_weight(position, fposition=None, val=1):
    """
    portfolio value = rf value + long position value
    Args:
        position: must have columns=[permno, wgt, ret]
        fposition: must have columns=[ret]

    Returns:

    """
    # elapsed_time('1')
    # Initialize risk-free position and portfolio.
    dates = position.index.unique()
    if fposition is None:
        fposition = pd.DataFrame(0., columns=['ret', 'wgt', 'val1', 'val'], index=dates)
    portfolio = pd.DataFrame(0., columns=['ret', 'val1', 'val'], index=dates)

    position['pwgt'] = position.wgt
    position.loc[position.pwgt < 0, 'pwgt'] = 0.
    position['wgtret'] = position.wgt * position.ret

    gbd = position.groupby('date')
    fposition.wgt = 1 - gbd.pwgt.sum()
    portfolio.ret = gbd.wgtret.sum() + fposition.wgt * fposition.ret
    position.drop(columns=['pwgt', 'wgtret'], inplace=True)
    portfolio.val1 = val * (1 + portfolio.ret).cumprod()
    portfolio.val = portfolio.val1.shift(1)
    portfolio.val.values[0] = val
    portfolio = portfolio.fillna(0)

    portfolio['lposition'] = gbd.wgt.apply(lambda x: x.count() - np.sum(x <= 0) )
    portfolio['sposition'] = gbd.wgt.apply(lambda x: x.count() - np.sum(x >= 0) )

    position['val'] = portfolio.val * position.wgt
    position['val1'] = position.val * (1 + position.ret)
    fposition.val = fposition.wgt * portfolio.val
    fposition.val1 = fposition.val * (1 + fposition.ret)
    fposition = fposition.fillna(0)

    position = add_sold_position(position)
    return portfolio, position, fposition


def make_portfolio_from_value(position, fposition=None):
    """
    Args:
        position: must have columns=[permno, val, ret]
        fposition: must have columns=[ret, val]

    Returns:

    """
    # elapsed_time('1')
    # Initialize risk-free position and portfolio.
    dates = position.index.unique()
    if fposition is None:
        fposition = pd.DataFrame(0., columns=['ret', 'wgt', 'val1', 'val'], index=dates)
    portfolio = pd.DataFrame(0., columns=['ret', 'val1', 'val'], index=dates)

    position['pval0'] = position.val
    position.loc[position.pval0 < 0, 'pval0'] = 0.
    portfolio.val = position.groupby('date').pval0.sum() + fposition.val

    position['wgt'] = position.val / portfolio.val
    fposition.wgt = fposition.val / portfolio.val
    position['wgtret'] = position.wgt * position.ret

    portfolio.ret = position.groupby('date').wgtret.sum() + fposition.wgt * fposition.ret

    val = portfolio.val.values[0]
    portfolio.val1 = val * (1 + portfolio.ret).cumprod()
    portfolio.val = portfolio.val1.shift(1)
    portfolio.val.values[0] = val
    # portfolio = portfolio.fillna(0)

    # portfolio.val1 = portfolio.val * (1+portfolio.ret)
    position['val1'] = position.val * (1 + position.ret)
    fposition.val1 = fposition.val * (1 + fposition.ret)
    position.drop(columns=['pval0', 'wgtret'], inplace=True)

    position = add_sold_position(position)
    return portfolio, position, fposition


def get_succdown(cumret):
    ret = np.diff(np.insert(cumret, 0, 0))
    succdown = np.zeros_like(cumret)
    duration = np.zeros_like(cumret)
    cumret0 = 0
    t0 = -1
    for t in range(len(cumret)):
        if ret[t] > 0:
            cumret0 = cumret[t]
            t0 = t
        succdown[t] = cumret0 - cumret[t]
        duration[t] = t - t0
    return succdown, duration


def get_drawdown(cumret):
    drawdown = np.zeros_like(cumret)
    duration = np.zeros_like(cumret)
    cumret0 = 0
    t0 = -1
    for t in range(len(cumret)):
        if cumret[t] >= cumret0:
            cumret0 = cumret[t]
            t0 = t
        drawdown[t] = cumret0 - cumret[t]
        duration[t] = t - t0
    return drawdown, duration


class Portfolio:
    def __init__(self, name=None, position=None, fposition=None, val=1, costfcn=None, keep_position=False):
        self.name = name
        self.position = None  # pd.DataFrame(columns=['permno', 'ret', 'wgt', 'val1', 'val', 'prc', 'shrcnt'])
        self.fposition = None  # pd.DataFrame(columns=['ret', 'wgt', 'val1', 'val'])
        self.value = None  # pd.DataFrame(columns=['ret', 'val1', 'val'])
        self.performance = None  # pd.DataFrame(columns=['name']). Portfolio performance during the entire period.
        self.costfcn = costfcn
        self.frequency = 12  # position data frequency. 12: monthly, 52: weekly, 250: daily
        if position is not None:
            self.set_position(position, fposition, val, keep_position)

    def from_portfolo_return(self, pfret, val=1):
        """

        Args:
            pfret: DataFrame with index=date and columns=ret

        Returns:

        """
        pfval = pfret
        pfval['val1'] = val * (1 + pfval.ret).cumprod()
        pfval['val'] = pfval.val1.shift(1)
        pfval.val.values[0] = val
        pfval['cost'] = 0
        pfval['tover'] = 0
        pfval['netret'] = pfval.ret
        pfval['grossret'] = pfval.ret

        self.value = pfval
        self.eval()
        return self

    def from_position_return(self, posret, weight_scheme=EW, keep_position=False):
        """

        Args:
            posret: DataFrame with index=date, columns=[permno, ret, mcap]
            weight_scheme:
            keep_position:

        Returns:

        """
        position = posret[['permno', 'ret']].copy()
        if weight_scheme == EW:
            position['wgt'] = 1.
        elif weight_scheme == VW:
            position['wgt'] = posret['mcap']
        position['wgt'] = position.wgt / position.groupby('date').wgt.sum()

        self.set_position(position, keep_position=keep_position)
        return self

    def set_position(self, position, fposition=None, val=1, keep_position=False):
        """
        NOTE: This adds columns to position.
        Args:
            position:
            fposition:
            val:

        Returns:

        """
        # elapsed_time('set pos start')
        if 'wgt' in position.columns:
            self.value, self.position, self.fposition = make_portfolio_from_weight(position, fposition, val)
        elif 'val' in position.columns:
            self.value, self.position, self.fposition = make_portfolio_from_value(position, fposition)

        add_transaction_cost(self.value, self.position, self.fposition, self.costfcn)

        # self.value['logret'] = np.log(1 + self.value.ret)
        self.eval()
        if not keep_position: self.position = None
        # elapsed_time('set pos end')

    def add_position(self, position, fposition=None):
        """
        This assumes positions are added in order of time. All positions of a given date must be added together.
        Args:
            position:
            fposition:

        Returns:

        """
        if self.position is None:
            self.set_position(position, fposition, keep_position=True)
            return

        if 'wgt' in position.columns:
            val = self.value.val1[-1]  # val = val1 of last time
            portfolio, position, fposition = make_portfolio_from_weight(position, fposition, val)
        else:  # 'val' in position.columns:
            portfolio, position, fposition = make_portfolio_from_value(position, fposition)

        date0 = self.position.index[-1]
        portfolio = pd.concat([self.value.loc[[date0]], portfolio], sort=False)
        position = pd.concat([self.position.loc[[date0]], position], sort=False)
        fposition = pd.concat([self.fposition.loc[[date0]], fposition], sort=False)
        portfolio, position, fposition = add_transaction_cost(portfolio, position,
                                                              fposition, self.costfcn)
        self.value = pd.concat([self.value, portfolio[portfolio.index > date0]])
        self.position = pd.concat([self.position, position[position.index > date0]])
        self.fposition = pd.concat([self.fposition, fposition[fposition.index > date0]])
        self.eval()

    def copy(self, sdate=None, edate=None):
        pf = Portfolio()
        pf.name = self.name
        pf.value = self.value[sdate:edate].copy()
        pf.position = self.position[sdate:edate].copy()
        pf.fposition = self.fposition[sdate:edate].copy()
        pf.costfcn = self.costfcn
        pf.frequency = self.frequency
        return pf

    def set_return_type(self, consider_cost=True):
        if 'netret' not in self.value.columns: return  # only grossret in ret.
        if consider_cost:
            self.value.ret = self.value.netret
        else:
            self.value.ret = self.value.grossret

    def returns(self, sdate=None, edate=None):  # sdate <= m <= edate
        """

        Args:
            sdate:
            edate:

        Returns:
            return Series.
        """
        return self.value[sdate:edate].ret

    def cum_returns(self, sdate=None, edate=None, logscale=True, zero_start=False):
        """

        Args:
            sdate:
            edate:
            zero_start:

        Returns:
            Cumulative return Series.
        """
        return self.cum_returns_(self.value[sdate:edate].ret, logscale, zero_start)

    @staticmethod
    def cum_returns_(ret, logscale=True, zero_start=False):
        cumret = np.log(1 + ret).cumsum()
        if zero_start: cumret = cumret - cumret.iloc[0]
        if not logscale: cumret = np.exp(cumret) - 1
        return cumret

    def mean_return(self, sdate=None, edate=None):  # sdate <= m <= edate
        return self.value[sdate:edate].ret.mean()

    def std_return(self, sdate=None, edate=None):  # sdate <= m <= edate
        return self.value[sdate:edate].ret.std()

    def cum_return(self, sdate=None, edate=None, logscale=True):  # sdate <= m <= edate
        # cumret = self.value[sdate:edate].ret.values.sum()
        cumret = np.log(1 + self.value[sdate:edate].ret.values).sum()  # assume log-return
        if not logscale: cumret = np.exp(cumret) - 1
        return cumret

    def sharpe_ratio(self, sdate=None, edate=None):  # sdate <= m <= edate
        r = self.value[sdate:edate].ret.values
        return r.mean() / r.std()

    def succdown(self, sdate=None, edate=None, logscale=True):
        return self.succdown_(self.cum_returns(sdate, edate), logscale)

    @staticmethod
    def succdown_(cumret, logscale=True):
        value, duration = get_succdown(cumret.values)
        if not logscale: value = 1 - np.exp(-value)
        succdown = pd.DataFrame(np.transpose([value, duration]), columns=['value', 'duration'], index=cumret.index)
        idx = np.arange(len(duration)) - duration.astype(int)
        idx[idx < 0] = 0  # to prevent negative index (can happen when ret < 0 in the first month)
        succdown['start'] = cumret.index[idx]
        return succdown

    def max_succdown(self, sdate=None, edate=None, logscale=True):
        succdown = self.succdown(sdate, edate, logscale)
        return succdown.reset_index()[succdown.value.idxmax()]

    def drawdown(self, sdate=None, edate=None, logscale=True):
        return self.drawdown_(self.cum_returns(sdate, edate), logscale)

    @staticmethod
    def drawdown_(cumret, logscale=True):
        value, duration = get_drawdown(cumret.values)
        if not logscale: value = 1 - np.exp(-value)
        drawdown = pd.DataFrame(np.transpose([value, duration]), columns=['value', 'duration'], index=cumret.index)
        idx = np.arange(len(duration)) - duration.astype(int)
        idx[idx < 0] = 0  # to prevent negative index (can happen when ret < 0 in the first month)
        drawdown['start'] = cumret.index[idx]
        return drawdown

    def max_drawdown(self, sdate=None, edate=None, logscale=True):
        drawdown = self.drawdown(sdate, edate, logscale)
        return drawdown.reset_index()[drawdown.value.idxmax()]

    def eval(self, sdate=None, edate=None, logscale=True, annualized=True, consider_cost=True, percentage=False):
        """
        Evaluate portfolio during [sdate, edate].
        Return portfolio value and performance.
        """
        # if (sdate and pd.Timestamp(sdate) < self.value.index[0]) or (edate and pd.Timestamp(edate) > self.value.index[-1]):
        #     print(f'Eval period ({sdate}, {edate}) is out of the range ({self.value.index[0]},{self.value.index[-1]}).')

        self.set_return_type(consider_cost)

        cumret = self.cum_returns(sdate, edate, logscale)
        drawdown = self.drawdown_(cumret, logscale=False)
        succdown = self.succdown_(cumret, logscale=False)
        self.value['cumret'] = cumret
        self.value[['drawdown', 'drawdur', 'drawstart']] = drawdown
        self.value[['succdown', 'succdur', 'succstart']] = succdown

        portfolio = self.value[sdate:edate]
        r = portfolio.ret.values
        if self.fposition is not None:
            r -= self.fposition[sdate:edate].ret.values
        mean = r.mean()
        std = r.std()
        sharpe = mean / std if std != 0 else 0
        cum = cumret[-1]

        mdd = drawdown.loc[drawdown.value.idxmax()]
        msd = succdown.loc[succdown.value.idxmax()]
        dates = np.datetime_as_string(pd.to_datetime([mdd.start, mdd.name, msd.start, msd.name]), 'D')

        tover = portfolio.tover.mean()

        lposition = portfolio.lposition.mean()
        sposition = portfolio.sposition.mean()

        if annualized:
            mean *= self.frequency
            std *= np.sqrt(self.frequency)
            sharpe *= np.sqrt(self.frequency)
            tover *= self.frequency

        values = [mean, std, sharpe, cum, mdd.value, dates[0], dates[1], msd.value, dates[2], dates[3],
                  tover, lposition, sposition]
        index = ['mean', 'std', 'sharpe', 'cum', 'mdd', 'mdd start', 'mdd end', 'msd', 'msd start', 'msd end',
                 'turnover', 'lposition', 'sposition']
        self.performance = pd.DataFrame(values, index=index, columns=[self.name])
        if percentage:
            self.performance.loc[['mean', 'std', 'cum', 'mdd', 'msd', 'turnover']] *= 100
        return self.performance, self.value[sdate:edate]

    def eval_series(self, sdate=None, edate=None, logscale=True, annualized=True, consider_cost=True, percentage=False):
        if sdate is None: sdate = self.value.index[0]
        if edate is None: edate = self.value.index[-1]
        perf_list = {}
        for date in self.value.index:
            if date <= sdate: continue
            if date > edate: break
            perf_list[date], _ = self.eval(sdate, date, logscale, annualized, consider_cost, percentage)
        perf_list = pd.concat(perf_list, axis=1).transpose()
        return perf_list.droplevel(axis=0, level=1)  # drop portfolio name and keep dates only

    def diff(self, bm):
        pfdiff = Portfolio()
        pfdiff.name = self.name + '-' + bm.name
        pfdiff.value = (self.value.ret - bm.value.ret).to_frame()
        return pfdiff

    # def evalrel(self, sdate=None, edate=None, logscale=True, annualized=True, consider_cost=True, bm=None):
    #     self.set_return_type(consider_cost)
    #     bm.set_return_type(consider_cost)
    #
    #     er = self.value[sdate:edate].ret.values - bm.value[sdate:edate].ret.values
    #
    #     cumret = self.cum_returns_(er, logscale)
    #     drawdown = self.drawdown_(cumret, logscale)
    #     succdown = self.succdown_(cumret, logscale)
    #     self.value['cumret'] = cumret
    #     self.value[['drawdown', 'drawdur', 'drawstart']] = drawdown
    #     self.value[['succdown', 'succdur', 'succstart']] = succdown
    #
    #     mean = er.mean()
    #     std = er.std()
    #     if annualized:
    #         mean *= self.frequency
    #         std *= np.sqrt(self.frequency)
    #     information = mean/std
    #     cum = cumret[-1]
    #
    #     mdd = drawdown.loc[drawdown.value.idxmax()]
    #     msd = succdown.loc[succdown.value.idxmax()]
    #     dates = np.datetime_as_string(pd.to_datetime([mdd.start, mdd.name, msd.start, msd.name]), DT_RESOLUTION)
    #
    #     values = [mean, std, information, cum, mdd.value, dates[0], dates[1], msd.value, dates[2], dates[3]]
    #     index = ['mean excess', 'tracking err', 'information', 'cum excess', 'mdd', 'mdd start', 'mdd end', 'msd', 'msd start', 'msd end']
    #     self.performance = pd.DataFrame(values, index=index, columns=[self.name])
    #     return self.value[sdate:edate], self.performance


class Portfolios():
    def __init__(self, portfolios=None):
        self.members = {}
        self.value = None
        self.performance = None
        if portfolios:
            self.set(portfolios)

    def add(self, portfolio: Portfolio, alias=None):
        key = alias if alias else portfolio.name
        self.members[key] = portfolio
        pfval = portfolio.value.copy()
        pfval.columns = pd.MultiIndex.from_product([pfval.columns, [key]])
        self.value = pd.concat([self.value, pfval], axis=1)
        self.performance = pd.concat([self.performance, portfolio.performance.rename(columns={portfolio.name: key})],
                                     axis=1)

    def set(self, portfolios):
        if isinstance(portfolios, dict):
            self.members = portfolios
        elif isinstance(portfolios, list):
            self.members = {pf.name: pf for pf in portfolios}
        pfvals = []
        pfperf = []
        for portfolio in self.members.values():
            pfvals.append(portfolio.value)
            pfperf.append(portfolio.performance)
        self.value = pd.concat(pfvals, axis=1, keys=self.members.keys()).swaplevel(0, 1, axis=1)
        if not any(perf is None for perf in pfperf):
            self.performance = pd.concat(pfperf, axis=1)
            self.performance.columns = self.members.keys()

    def eval(self, sdate=None, edate=None, logscale=True, annualized=True, consider_cost=True, percentage=False):
        # elapsed_time('eval start')
        for portfolio in self.members.values():
            portfolio.eval(sdate, edate, logscale, annualized, consider_cost, percentage)
        self.set(self.members)
        # elapsed_time('eval end')
        return self.performance, self.value[sdate:edate]


def compare_portfolios(portfolio, benchmark, sdate=None, edate=None, logscale=True, annualized=True,
                       consider_cost=True):
    diff = portfolio.diff(benchmark)
    portfolios = Portfolios([portfolio, benchmark, diff])
    return portfolios.eval(sdate, edate, logscale, annualized, consider_cost)


def make_position(prediction, weight_scheme=None, dates=None):
    position = prediction[['permno', 'ret']].copy()
    if 'wgt' in prediction.columns:
        position['wgt'] = prediction['wgt']
    else:
        if weight_scheme == EW:
            position['wgt'] = 1.
        elif weight_scheme == VW:
            position['wgt'] = prediction['mcap']
        position['wgt'] = position.wgt / position.groupby('date').wgt.sum()

    position_dates = position.index.unique()
    if dates is not None and (len(dates) != len(position_dates)):  # create null positions on missing dates.
        missing_dates = [date for date in dates if date not in position_dates]
        # print(f'Missing dates in class {cls}: {missing_dates}')
        null_position = pd.DataFrame(0., columns=position.columns, index=pd.Index(missing_dates, name=position.index.name))
        position = pd.concat([position, null_position]).reset_index().sort_values(['date', 'permno']).set_index('date')
    return position


def make_portfolio_(position, costfcn=None, keep_position=True, name=''):
    portfolio = Portfolio(name, costfcn=costfcn)
    portfolio.set_position(position, keep_position=keep_position)
    return portfolio


def make_portfolio(prediction, weight_scheme=None, costfcn=None, keep_position=True, name=''):
    position = make_position(prediction, weight_scheme)
    return make_portfolio_(position, costfcn, keep_position, name)


def make_long_short_portfolio_(lposition, sposition, ls_wgt=(1, -1), costfcn=None, keep_position=True, name='H-L'):
    lposition.wgt = ls_wgt[0] * lposition.wgt
    sposition.wgt = ls_wgt[1] * sposition.wgt
    position = pd.concat([lposition, sposition]).sort_index()
    portfolio = Portfolio(name, costfcn=costfcn)
    portfolio.set_position(position, keep_position=keep_position)
    return portfolio


def make_long_short_portfolio(lprediction, sprediction, weight_scheme=None, ls_wgt=(1,-1), costfcn=None, keep_position=True, name='H-L'):
    lposition = make_position(lprediction, weight_scheme)
    sposition = make_position(sprediction, weight_scheme)
    return make_long_short_portfolio_(lposition, sposition, ls_wgt, costfcn, keep_position, name)


# don't rely on prediction for num_class as class_prob is not necessary in prediction.
# add num_class argument.
def make_quantile_portfolios(prediction, criterion, weight_scheme=EW, ls_wgt=(1, -1), costfcn=None, classes=None,
                             keep_position=False, num_class=None):
    elapsed_time(f'Making quantile portfolios for {criterion}...')
    if not num_class: num_class = 10
    portfolios = Portfolios()
    if classes is None: classes = list(range(num_class + 1))  # all classes
    if isinstance(classes, list):
        multi_portfolio = True
    else:
        classes = [classes]
        multi_portfolio = False

    dates = prediction.index.unique()
    for cls in range(num_class):
        pf_name = class_name(cls, num_class)
        if cls not in classes and pf_name not in classes: continue
        position = make_position(prediction[prediction[criterion] == cls], weight_scheme, dates)
        portfolio = make_portfolio_(position, costfcn, keep_position, pf_name)
        portfolios.add(portfolio)
        if cls == 0:
            lposition = position[['permno', 'ret', 'wgt']].copy()
        elif cls == num_class - 1:
            sposition = position[['permno', 'ret', 'wgt']].copy()

    # H-L
    pf_name = class_name(num_class, num_class)
    if num_class in classes or pf_name in classes:
        try:
            lposition
        except:
            lposition = make_position(prediction[prediction[criterion] == 0], weight_scheme, dates)
        try:
            sposition
        except:
            sposition = make_position(prediction[prediction[criterion] == num_class - 1], weight_scheme, dates)

        portfolio = make_long_short_portfolio_(lposition, sposition, ls_wgt, costfcn, keep_position, pf_name)
        portfolios.add(portfolio)

    elapsed_time('Quantile portfolios created...')
    return portfolios if multi_portfolio else portfolios.members[max(portfolios.members)]


class TransactionCost:
    cost = None

    @staticmethod
    def set_param(prediction):
        cost = prediction[['permno', 'mcap']].copy()
        cost = cost.sort_values(['date','mcap'])
        cost['rmcap'] = cost.groupby('date').mcap.transform(lambda x: x.rank())
        cost['nmcap'] = cost.groupby('date').rmcap.transform(lambda x: (x - x.min()) / (x.max() - x.min()))
        # cost['nmcap'] = cost.groupby('date').mcap.transform(lambda x: (x - x.min()) / (x.max() - x.min()))
        cost['y'] = 1 + (3.3-1)*(pd.Timestamp('2002-01-01') - cost.index) / (pd.Timestamp('2002-01-01') - pd.Timestamp('1980-01-01'))
        cost.loc[cost.index <'1980-01', 'y'] = 3.3
        cost.loc[cost.index > '2002-01', 'y'] = 1.0
        cost['cost'] = (0.006-0.0025*cost['nmcap'])*cost['y']
        TransactionCost.cost = cost

    @staticmethod
    def get_cost_(val, val0, cost):
        if val0 > val:  # long
            return cost.buy_fixed + cost.buy_float * (val0 - val)
        else:
            return cost.sell_fixed + cost.sell_float * (val - val0)

    @staticmethod
    def get_cost(position):
        tmp = pd.merge(position[['permno', 'val', 'val0']], TransactionCost.cost[['permno','cost','nmcap']], how='left', on=['date', 'permno'])
        tmp['cost'] = tmp['cost'] * np.abs(tmp.val - tmp.val0)
        return tmp.cost.values


class TransactionCost2:
    params = None

    @staticmethod
    def set_param(buy_fixed=0, buy_float=0, sell_fixed=0, sell_float=0, permno=None):
        if permno is None:
            TransactionCost.params = dict(permno=permno,
                                          buy_fixed=buy_fixed, buy_float=buy_float,
                                          sell_fixed=sell_fixed, sell_float=sell_float)
        else:
            TransactionCost.params = pd.DataFrame(permno, columns=['permno'])
            TransactionCost.params['buy_fixed'] = buy_fixed
            TransactionCost.params['buy_float'] = buy_float
            TransactionCost.params['sell_fixed'] = sell_fixed
            TransactionCost.params['sell_float'] = sell_float

    @staticmethod
    def get_cost_(val, val0, cost):
        if val0 > val:  # long
            return cost.buy_fixed + cost.buy_float * (val0 - val)
        else:
            return cost.sell_fixed + cost.sell_float * (val - val0)

    @staticmethod
    def get_cost(position):
        if TransactionCost.params is None:
            return 0
        elif isinstance(TransactionCost.params, dict):
            vcostfcn = np.vectorize(TransactionCost.get_cost_)
            return vcostfcn(position.val, position.val0, TransactionCost.params)
        else:
            tmp = pd.merge(position[['permno', 'val', 'val0']], TransactionCost.params, how='left', on='permno')
            tmp['cost'] = 0
            idx = tmp.val > tmp.val0
            tmp1 = tmp[idx]
            tmp.loc[idx, 'cost'] = tmp1.buy_fixed + tmp1.buy_float * (tmp1.val - tmp1.val0)
            idx = tmp.val < tmp.val0
            tmp1 = tmp[idx]
            tmp.loc[idx, 'cost'] = tmp1.sell_fixed + tmp1.sell_float * (tmp1.val0 - tmp1.val)
            return tmp.cost.values

    # def get_cost2(self, val, val0, permno=None):
    #     if permno is None or isinstance(self.cost, dict):
    #         cost = self.cost
    #     else:
    #         cost = self.cost[self.cost.permno==permno]
    #     if val0 > val:  # long
    #         return cost.buy_fixed + cost.buy_float*(val0-val)
    #     else:
    #         return cost.sell_fixed + cost.sell_float*(val-val0)
