import numpy as np
import pandas as pd
import concurrent.futures
from numba import jit, njit, prange

from mlpr.globals import *
from .tools import *
from .taskmanager import *
from .classifier import Classifier
# from .evaluator import Evaluator


class Reclassifier():
    def __init__(self, model: Classifier=None):
        if model is not None:
            if model.test_period is None:
                raise Exception(f'test_id: {model.test_id}. Prediction results does not exist.')

            self.model = model

            # prediction results
            self.class_probs: dict = model.class_probs
            self.tru_classes: dict = model.tru_classes
            self.num_class = model.model_option.num_class

        # reclassification results (only the following attributes are loaded by load()).
        self.criteria: list = []
        self.pre_classes = {}   # [criterion]: predicted classes for criterion
        self.portfolios_ew = {}
        self.portfolios_vw = {}
        # self.eval = {}

    def reclassify(self, ret, mcap, class_mean, class_std, ret12, split=None, w_s=1, save=True):

        self.add_criterion(ON_ORG)
        self.add_criterion(ON_RANK, split=split)
        self.add_criterion(ON_PROB, split=split)
        self.add_criterion(ON_PROB_DIFF, 1, split, 'PrDf1')
        self.add_criterion(ON_PROB_DIFF, 5, split, 'PrDf5')
        self.add_criterion(ON_RETURN, class_mean, split)
        self.add_criterion(ON_SHARPE, (class_mean, class_std), split)
        self.add_criterion(ON_EXTERNAL, ret12, split, 'JT')  # by criterion
        self.make_portfolios(ret, mcap, w_s)
        # self.evaluate()

        if save: self.save()

        return self

    def add_criterion(self, criterion, optarg=None, split=None, alias=None):
        if alias is None: alias = criterion

        self.criteria.append(alias)
        log(f'Reclassifying {alias}...')
        # new_classes = reclassify_period(self.class_probs, criterion, optarg)

        new_classes = {}
        for m, class_prob in self.class_probs.items():
            if criterion in (ON_RETURN, ON_EXTERNAL):
                new_classes[m] = reclassify(class_prob, criterion, optarg[m], split)
            elif criterion == ON_SHARPE:
                new_classes[m] = reclassify(class_prob, criterion, (optarg[0][m], optarg[1][m]), split)
            else:
                new_classes[m] = reclassify(class_prob, criterion, optarg, split)

        self.pre_classes[alias] = new_classes

    def make_portfolios(self, ret, val, w_s=1):
        for criterion in self.criteria:
            self.portfolios_ew[criterion] = create_quantile_portfolios(ret, self.pre_classes[criterion],
                                                                       self.num_class, w_s=w_s)
            self.portfolios_vw[criterion] = create_quantile_portfolios(ret, self.pre_classes[criterion],
                                                                       self.num_class, val, w_s=w_s)

    # def evaluate(self):
    #     for criterion in self.criteria:
    #         self.eval[criterion] = Evaluator(self.tru_classes, self.class_probs, y_pre=self.pre_classes[criterion])

    def save(self):
        output = {}
        output['criteria'] = self.criteria
        output['pre_classes'] = self.pre_classes

        fdir = get_test_output_dir(self.model.test_id, self.model.test_period, self.model.train_frequency)
        with open(fdir +'reclassification.pickle', 'wb') as fh:
            pickle.dump(output, fh, True)

        pf_properties_agg = []
        for criterion in self.criteria:
            pf_properties = [pf.property for pf in self.portfolios_ew[criterion]]
            pf_properties_agg.append(pd.concat(pf_properties, keys=[*range(len(pf_properties))]))
        pf_properties_df = pd.concat(pf_properties_agg, keys=self.criteria)
        pf_properties_df.to_csv(fdir+'portfolios_ew.csv')

        pf_properties_agg = []
        for criterion in self.criteria:
            pf_properties = [pf.property for pf in self.portfolios_vw[criterion]]
            pf_properties_agg.append(pd.concat(pf_properties, keys=[*range(len(pf_properties))]))
        pf_properties_df = pd.concat(pf_properties_agg, keys=self.criteria)
        pf_properties_df.to_csv(fdir+'portfolios_vw.csv')

        # for criterion, portfolios in self.portfolios_ew.items():
        #     pf_properties = {}
        #     for i, pf in enumerate(portfolios):
        #         pf_properties[i] = pf.property
        #     pf_properties_agg[criterion] = pd.concat(pf_properties)
        # pf_properties_df = pd.concat(pf_properties_agg)
        # pf_properties_df.to_csv(fdir+'portfolios_ew.csv')
        #
        # pf_properties_agg = {}
        # for criterion, portfolios in self.portfolios_vw.items():
        #     pf_properties = {}
        #     for i, pf in enumerate(portfolios):
        #         pf_properties[i] = pf.property
        #     pf_properties_agg[criterion] = pd.concat(pf_properties)
        # pf_properties_df = pd.concat(pf_properties_agg)
        # pf_properties_df.to_csv(fdir + 'portfolios_vw.csv')

    def load(self, test_id, test_period=None, train_frequency=None, fdir=None):
        log(f'Loading reclassification...', test_id)
        if test_period is None: test_period = default_test_period(Task(test_id).load().train_option)
        if fdir is None:
            fdir = get_test_output_dir(test_id, test_period, train_frequency)
        try:
            with open(fdir + 'reclassification.pickle', 'rb') as fh:
                output = pickle.load(fh)
                self.criteria = output['criteria']
                self.pre_classes = output['pre_classes']

                self.portfolios_ew = {}
                pf_properties_df = pd.read_csv(fdir + 'portfolios_ew.csv', index_col=[0,1,2])
                for criterion in self.criteria:
                    portfolios = []
                    pf_properties = pf_properties_df.loc[criterion]
                    for i in pf_properties.index.levels[0]:
                        portfolios.append(SPortfolio())
                        portfolios[i].property = pf_properties.loc[i]
                    self.portfolios_ew[criterion] = portfolios

                self.portfolios_vw = {}
                pf_properties_df = pd.read_csv(fdir + 'portfolios_vw.csv', index_col=[0,1,2])
                for criterion in self.criteria:
                    portfolios = []
                    pf_properties = pf_properties_df.loc[criterion]
                    for i in pf_properties.index.levels[0]:
                        portfolios.append(SPortfolio())
                        portfolios[i].property = pf_properties.loc[i]
                    self.portfolios_vw[criterion] = portfolios

        except Exception as exce:
            print(exce)
            raise

        return self


# def reclassify_period(class_probs: dict, criterion, optarg=None, split=None):
#     """Reclassify for an array (dict) of class_prob's.
#
#     Args:
#         class_probs (dict):
#         criterion:
#         optarg:
#
#     Returns:
#         new_classes (dict): array of new_class
#     """
#     new_classes = {}
#
#     for m, class_prob in class_probs.items():
#         # if isinstance(optarg, dict):
#         if criterion in (ON_RETURN, ON_EXTERNAL):
#             new_classes[m] = reclassify(class_prob, criterion, optarg[m], split)
#         elif criterion == ON_SHARPE:
#             new_classes[m] = reclassify(class_prob, criterion, (optarg[0][m], optarg[1][m]), split)
#         else:
#             new_classes[m] = reclassify(class_prob, criterion, optarg, split)
#
#     return new_classes


def reclassify(class_prob: np.array, criterion, optarg=None, split=None):
    if criterion is None or criterion == ON_ORG:
        return class_prob.argmax(axis=-1)
    elif criterion == ON_RANK:
        new_class = reclassify_on_rank(class_prob)
        if split is not None:
            new_class = adjust_split(class_prob, split, new_class)
        return new_class
    elif criterion == ON_PROB:
        new_class = reclassify_on_prob(class_prob)
        if split is not None:
            new_class = adjust_split(class_prob, split, new_class)
        return new_class
    elif criterion == ON_PROB_DIFF:
        return reclassify_on_prob_diff(class_prob, optarg, split)
    elif criterion == ON_RETURN:
        return reclassify_on_return(class_prob, optarg, split)
    elif criterion == ON_SHARPE:
        return reclassify_on_sharpe(class_prob, optarg[0], optarg[1], split)
    elif criterion == ON_EXTERNAL:
        if split is None: split = class_prob.shape[1]
        return classify_array(optarg, split)
    else:  # original classification
        raise Exception(f"Undefined reclassification criterion: {criterion}.")


def adjust_split(class_prob, split, new_class):
    """Choose top split[0] and bottom 1-split[-2] based on class_prob.
    inner splits are ignored. percentiles (split[0] and 1-split[-2]) should be smaller than 1/num_class.
    """
    split = np.array(split) * new_class.shape[-1]  # percentage to index
    split = split.astype(int)

    cls = 0  # first class
    criterion = class_prob[new_class==cls, 0]
    class_split = classify_array(criterion, [split[0], split[-1]])
    new_class[new_class==cls] = class_split

    cls = class_prob.shape[-1]-1 # last class
    criterion = class_prob[new_class==cls, 0]
    class_split = classify_array(criterion, [split[-1]-split[-2], split[-1]])
    class_split[class_split==0] = cls
    class_split[class_split==1] = cls-1
    new_class[new_class==cls] = class_split

    return new_class


@jit
def inner_rank(left_stocks, left_classes, rank, num_to_fill, class_prob_, new_class, num_filled):
    for s, stock in enumerate(left_stocks):
        # Among the classes where the stock's rank is within the num of unfilled spaces, choose the class for
        # which the stock has the highest prob.
        # valid_classes = self_left_classes[self_rank.loc[stock, :] < num_to_fill]
        # if len(valid_classes) == 0: continue
        # new_cls = self_class_prob_.loc[stock, valid_classes].idxmax()
        # __add_to_class(stock, new_cls)

        new_cls = -1
        maxpr = 0
        for c, cls in enumerate(left_classes):
            if rank[s, c] < num_to_fill[cls]:  # rank <= num unfilled
                pr = class_prob_[s, c]
                if pr > maxpr: new_cls = cls; maxpr = pr
        if new_cls >= 0:
            new_class[stock] = new_cls
            num_filled[new_cls] += 1

def update(stocks, new_class, classes, num_filled, threshold, class_prob):

    left_classes = classes[num_filled < threshold]
    left_stocks = stocks[new_class == -1]
    if len(left_stocks) == 0 or len(left_classes) == 0:  # job done
        return left_classes, left_stocks, None, None

    class_prob_ = np.copy(class_prob)
    # Distribute the prob of filled classes to the nearest class(es)
    # Restart from all classes not from the previous one to prevent carrying probs to far classes.
    if len(left_classes) > 1:
        for cls in classes[num_filled >= threshold]: # among filled classes
            tmp = left_classes[left_classes < cls]  # classes on the LHS
            lc = max(tmp) if len(tmp) else -1  # nearest LHS class
            tmp = left_classes[left_classes > cls]  # classes on the RHS
            rc = min(tmp) if len(tmp) else -1  # nearest RHS class
            if lc < 0:
                class_prob_[:,rc] += class_prob[:, cls]
            elif rc < 0:
                class_prob_[:,lc] += class_prob[:, cls]
            else: # lc >= 0 and rc >= 0
                if cls - lc > rc - cls:
                    class_prob_[:,rc] += class_prob[:, cls]
                elif cls - lc < rc - cls:
                    class_prob_[:,lc] += class_prob[:, cls]
                else:
                    class_prob_[:,lc] += .5 * class_prob[:, cls]
                    class_prob_[:,rc] += .5 * class_prob[:, cls]

    class_prob_ = class_prob_[np.ix_(new_class == -1, num_filled < threshold)]
    rankidx = np.argsort(class_prob_, axis=0)[::-1]  # rank of stocks within each class
    rank = np.empty_like(rankidx)
    rank_label = np.arange(len(left_stocks))
    for j in range(rankidx.shape[1]): rank[rankidx[:, j], j] = rank_label

    return left_classes, left_stocks, class_prob_, rank


def reclassify_on_rank(class_prob: np.array):
    # classify on the ranks of stocks within each class
    num_stock, num_class = class_prob.shape
    pre_class = class_prob.argmax(axis=-1)  # predicted class
    stocks = np.arange(num_stock)  # list of stocks
    classes = np.arange(num_class)  # list of classes

    threshold = int(num_stock / num_class)  # minimum stocks in each class

    # Variables updated throughout iterations
    class_prob_ = class_prob  # class_prob for left stocks and classes
    left_stocks = stocks  # unclassified stocks
    left_classes = classes  # unfilled classes
    num_filled = np.zeros(num_class, dtype=int)

    rankidx = np.argsort(class_prob, axis=0)[::-1]  # rank of stocks within each class
    rank = np.empty_like(rankidx)
    for cls in classes: rank[rankidx[:, cls], cls] = np.arange(num_stock)

    # OUTPUT
    # num_stocks 1D array of new classes. new_class[s] = new class of stock s
    new_class = np.array([-1]*num_stock)

    i = 0
    while i < 100:
        num_to_fill = threshold - num_filled
        inner_rank(left_stocks, left_classes, rank, num_to_fill, class_prob_, new_class, num_filled)
        left_classes, left_stocks, class_prob_, rank = update(stocks, new_class, classes, num_filled, threshold, class_prob)
        if rank is None: break
        i += 1

    # print('{} reclassify_by_rank() finished after {} iterations.'.format(logheader(self), i))
    for stock in left_stocks:
        new_class[stock] = pre_class[stock]

    return new_class


def inner_prob(class_prob, pre_class, cls, cls1, stocks0, left_stocks, threshold, new_class, num_filled):
    num_to_fill = max(threshold - num_filled[cls], 0)
    stocks = left_stocks[pre_class[left_stocks] == cls1]  # get stocks in cls1
    if cls == cls1: stocks = np.append(stocks0, stocks)  # join stocks from the previous class

    if len(stocks) == 0:
        return stocks0
    elif len(stocks) > num_to_fill:  # choose stocks with the highest probs.
        prob = class_prob[stocks, cls1]
        prob[:len(stocks0)] = 1  # give priority to the previous stocks.
        sorted_stocks = stocks[np.argsort(-prob)]
        stocks = sorted_stocks[:num_to_fill]
        stocks0 = sorted_stocks[num_to_fill:] if cls == cls1 else np.array([], dtype=int)
    else:
        stocks0 = np.array([], dtype=int)

    new_class[stocks] = cls
    num_filled[cls] += len(stocks)
    return stocks0

def reclassify_on_prob(class_prob: np.array):
    # classify on the prob across classes (same as the usual classification but balanced)
    # classify on the ranks of stocks within each class
    num_stock, num_class = class_prob.shape
    pre_class = class_prob.argmax(axis=-1)  # predicted class
    stocks = np.arange(num_stock)  # list of stocks
    threshold = int(num_stock / num_class)  # minimum stocks in each class

    # Variables updated throughout iterations
    left_stocks = stocks  # unclassified stocks
    num_filled = np.zeros(num_class, dtype=int)

    # OUTPUT
    # num_stocks 1D array of new classes. new_class[s] = new class of stock s
    new_class = np.array([-1]*num_stock)

    mloc = int(num_class / 2)
    stocks0 = np.array([], dtype=int) # stocks from the previous class
    for cls in range(0, mloc):
        for cls1 in range(cls, num_class):
            stocks0 = inner_prob(class_prob, pre_class, cls, cls1, stocks0, left_stocks, threshold, new_class, num_filled)

            left_stocks = stocks[new_class == -1]
            if threshold == num_filled[cls]: break

    stocks0 = np.array([], dtype=int) # stocks from the previous class
    for cls in range(num_class-1, mloc-1, -1):
        for cls1 in range(cls, -1, -1):
            stocks0 = inner_prob(class_prob, pre_class, cls, cls1, stocks0, left_stocks, threshold, new_class, num_filled)

            left_stocks = stocks[new_class == -1]
            if threshold == num_filled[cls]: break

    for stock in left_stocks:
        new_class[stock] = pre_class[stock]  # to the class with the max prob.

    return new_class


def reclassify_on_prob_diff(class_prob: np.array, ncls=None, split=None):
    # classify on P(first half classes) - P(last half classes)
    # If the number of classes is odd, the middle class is ignored.

    num_class = class_prob.shape[1]
    if split is None: split = num_class
    if ncls is None: ncls = int(num_class / 2)

    criterion = np.sum(class_prob[:, :ncls], axis=-1) - np.sum(class_prob[:, -ncls:], axis=-1)
    return classify_array(criterion, split)


def reclassify_on_return(class_prob: np.array, class_mean: np.array, split=None):
    # classify on sum(P(class)*Return(class))
    # class_return: num_class 1D array of expected returns of classes

    criterion = np.dot(class_prob, class_mean)
    if split is None: split = class_prob.shape[1]
    return classify_array(criterion, split)


def reclassify_on_sharpe(class_prob: np.array, class_mean: np.array, class_std: np.array, split=None):
    # classify on sum(P(class)*Return(class))
    # class_return: num_class 1D array of expected returns of classes

    mean = np.dot(class_prob, class_mean)
    std = np.sqrt(np.dot(class_prob, class_mean ** 2 + class_std ** 2) - mean ** 2)
    criterion = mean / std
    if split is None: split = class_prob.shape[1]
    return classify_array(criterion, split)


# class Reclassifier:
#
#     # @staticmethod
#     # def reclassify_by_external_criterion(class_prob: np.array, criterion: np.array):
#     #     # classify on criterion.
#     #     # stocks with a higher criterion mcap get lower classes
#     #
#     #     return classify_array(criterion, class_prob.shape[1])
#
#     def __init(self, class_prob):
#         num_stock, num_class = class_prob.shape
#         self.class_prob = class_prob
#         self.pre_class = class_prob.argmax(axis=-1)  # predicted class
#         self.stocks = np.arange(num_stock)  # list of stocks
#         self.classes = np.arange(num_class)  # list of classes
#
#         self.threshold = int(num_stock / num_class)  # minimum stocks in each class
#
#         # Variables updated throughout iterations
#         self.class_prob_ = self.class_prob  # class_prob for left stocks and classes
#         self.pre_class_ = self.pre_class  # predicted class for left stocks and classes
#         self.left_stocks = self.stocks  # unclassified stocks
#         self.left_classes = self.classes  # unfilled classes
#         self.num_filled = np.zeros(num_class, dtype=int)
#
#         rankidx = np.argsort(class_prob, axis=0)[::-1]  # rank of stocks within each class
#         rank = np.empty_like(rankidx)
#         for cls in self.classes: rank[rankidx[:, cls], cls] = np.arange(num_stock)
#         self.rank = rank
#
#         # OUTPUT
#         # num_stocks 1D array of new classes. new_class[s] = new class of stock s
#         self.new_class = -np.ones(num_stock, dtype=int)
#
#     def __add_to_class(self, stocks, cls):
#         self.new_class[stocks] = cls
#         self.num_filled[cls] += 1 if np.isscalar(stocks) else len(stocks)
#
#     def __update(self):
#         self.left_stocks = self.stocks[self.new_class == -1]
#         self.left_classes = self.classes[self.num_filled < self.threshold]
#         if len(self.left_stocks) == 0 or len(self.left_classes) == 0: return 1  # job done
#
#         left_stocks = self.left_stocks
#         left_classes = self.left_classes
#
#         class_prob_ = np.copy(self.class_prob)
#
#         # Distribute the prob of filled classes to the nearest class(es)
#         # Restart from all classes not from the previous one to prevent carrying probs to far classes.
#         if len(left_classes) > 1:
#             for cls in self.classes[self.num_filled >= self.threshold]: # among filled classes
#                 tmp = left_classes[left_classes < cls]  # classes on the LHS
#                 lc = max(tmp) if len(tmp) else -1  # nearest LHS class
#                 tmp = left_classes[left_classes > cls]  # classes on the RHS
#                 rc = min(tmp) if len(tmp) else -1  # nearest RHS class
#                 if lc < 0:
#                     class_prob_[:,rc] += self.class_prob[:,cls]
#                 elif rc < 0:
#                     class_prob_[:,lc] += self.class_prob[:,cls]
#                 else: # lc >= 0 and rc >= 0
#                     if cls - lc > rc - cls:
#                         class_prob_[:,rc] += self.class_prob[:,cls]
#                     elif cls - lc < rc - cls:
#                         class_prob_[:,lc] += self.class_prob[:,cls]
#                     else:
#                         class_prob_[:,lc] += .5 * self.class_prob[:,cls]
#                         class_prob_[:,rc] += .5 * self.class_prob[:,cls]
#
#         self.class_prob_ = class_prob_[np.ix_(self.new_class == -1, self.num_filled < self.threshold)]
#         self.pre_class_ = left_classes[self.class_prob_.argmax(axis=-1)]
#         rankidx = np.argsort(self.class_prob_, axis=0)[::-1]  # rank of stocks within each class
#         rank = np.empty_like(rankidx)
#         rank_label = np.arange(len(left_stocks))
#         for j in range(rankidx.shape[1]): rank[rankidx[:, j], j] = rank_label
#         self.rank = rank
#         return 0
#
#     def reclassify_by_rank(self, class_prob: np.array):
#         # classify on the ranks of stocks within each class
#         self.__init(class_prob)
#
#         i = 0
#         while i < 100:
#             num_to_fill = self.threshold - self.num_filled
#             # num_to_fill = num_to_fill[np.nonzero(num_to_fill)]
#             for s, stock in enumerate(self.left_stocks):
#                 # Among the classes where the stock's rank is within the num of unfilled spaces, choose the class for
#                 # which the stock has the highest prob.
#                 # valid_classes = self.left_classes[self.rank.loc[stock, :] < num_to_fill]
#                 # if len(valid_classes) == 0: continue
#                 # new_cls = self.class_prob_.loc[stock, valid_classes].idxmax()
#                 # self.__add_to_class(stock, new_cls)
#
#                 new_cls = -1
#                 maxpr = 0
#                 for c, cls in enumerate(self.left_classes):
#                     if self.rank[s, c] < num_to_fill[cls]:  # rank <= num unfilled
#                         pr = self.class_prob_[s, c]
#                         if pr > maxpr: new_cls = cls; maxpr = pr
#
#                 if new_cls >= 0:
#                     self.__add_to_class(stock, new_cls)
#             if self.__update(): break
#             i += 1
#
#         # print('{} reclassify_by_rank() finished after {} iterations.'.format(logheader(self), i))
#         for stock in self.left_stocks:
#             self.__add_to_class(stock, self.pre_class[stock])  # to the class with the max prob.
#
#         return self.new_class.copy()
#
#     def __num_to_fill(self, cls):
#         return max(self.threshold - self.num_filled[cls], 0)
#
#     def reclassify_by_prob(self, class_prob: np.array):
#         # classify on the prob across classes (same as the usual classification but balanced)
#         self.__init(class_prob)
#         no_stock = np.array([], dtype=int)
#
#         num_class = len(self.classes)
#         mloc = int(num_class / 2)
#         stocks0 = no_stock # stocks from the previous class
#         for cls in range(0, mloc):
#             for cls1 in range(cls, num_class):
#                 stocks = self.left_stocks[self.pre_class[self.left_stocks] == cls1] # get stocks in cls1
#                 # print('cls {} {} {} {} {}'.format(cls, cls1, len(stocks), len(self.left_stocks[self.pre_class[self.left_stocks] == cls1+1]), len(stocks0)))
#                 if cls == cls1: stocks = np.append(stocks0, stocks) # join stocks from the previous class
#                 if len(stocks) == 0: continue
#                 elif len(stocks) > self.__num_to_fill(cls): # choose stocks with the highest probs.
#                     prob = self.class_prob[stocks, cls1]
#                     prob[:len(stocks0)] = 1 # give priority to the previous stocks.
#                     sorted_stocks = stocks[np.argsort(-prob)]
#                     stocks = sorted_stocks[:self.__num_to_fill(cls)]
#                     stocks0 = sorted_stocks[self.__num_to_fill(cls):] if cls == cls1 else no_stock
#                 else:
#                     stocks0 = no_stock
#
#                 self.__add_to_class(stocks, cls)
#                 self.__update()
#
#                 if self.__num_to_fill(cls) == 0:
#                     break
#
#         stocks0 = no_stock # stocks from the previous class
#         for cls in range(num_class-1, mloc-1, -1):
#             for cls1 in range(cls, -1, -1):
#                 stocks = self.left_stocks[self.pre_class[self.left_stocks] == cls1] # get stocks in cls1
#                 # print('cls {} {} {} {} {}'.format(cls, cls1, len(stocks), len(self.left_stocks[self.pre_class[self.left_stocks] == cls1-1]), len(stocks0)))
#                 if cls == cls1: stocks = np.append(stocks0, stocks) # join stocks from the previous class
#                 if len(stocks) == 0: continue
#                 elif len(stocks) > self.__num_to_fill(cls):
#                     prob = self.class_prob[stocks, cls1]
#                     prob[:len(stocks0)] = 1 # give priority to the previous stocks.
#                     sorted_stocks = stocks[np.argsort(-prob)]
#                     stocks = sorted_stocks[:self.__num_to_fill(cls)]
#                     stocks0 = sorted_stocks[self.__num_to_fill(cls):] if cls == cls1 else no_stock
#                 else:
#                     stocks0 = no_stock
#
#                 self.__add_to_class(stocks, cls)
#                 self.__update()
#
#                 if self.__num_to_fill(cls) == 0:
#                     break
#
#         for stock in self.left_stocks:
#             self.__add_to_class(stock, self.pre_class[stock])  # to the class with the max prob.
#
#         return self.new_class.copy()

