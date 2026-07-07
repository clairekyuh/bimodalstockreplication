import pickle
import json
import numpy as np
import pandas as pd
import os
import mlpr as mp
import matplotlib.pyplot as plt

from mlpr.portfolio import *
from mlpr.scls import *
from mlpr.globals import *
from datetime import datetime
from .classifier import *


# Procedure
# Follow the steps
# test_period = [mp.to_month('1974-12'), mp.to_month('1999-12')]  # analysis_start_month, analysis_end_month
# analyzer = ReclsAnalyzer(test_id, test_period)
# analyzer.set_prediction_result(class_probs, pre_classes) # You can also use load_prediction_result method
# analyzer.set_positions(ret1m, mcap) # to make quantile portfolios
# analyzer.make_report1(class_returns)
# analyzer.make_report2()
# analyzer.save('test')
# analyzer.load('test')

class Analyzer:
    def __init__(self, test_id, analysis_period):
        self.test_id = test_id
        self.analysis_period = analysis_period

        # prediction results
        self.num_class = 0
        self.class_probs: dict = {}
        self.pre_classes: dict = {}

        # positions
        self.ret1m = {}
        self.value = {}

        # Output
        self.report = {}
        # self.new_classes : dict = {}
        # self.portfolios : list(LPortfolio) = []
        # sharpe ratio, cum return, mean return, std return
        # self.report_vw : pd.DataFrame = []
        # self.report_ew : pd.DataFrame = []

    def load_prediction_result(self, test_period, train_step=1):
        if self.analysis_period[0] < test_period[0] or self.analysis_period[1] > test_period[1]:
            raise Exception(
                'Analysis period [{}] should be within the test period [{}]'.format(self.analysis_period, test_period))

        self.class_probs, self.pre_classes = mp.load_prediction_results(self.test_id, test_period, train_step)
        self.num_class = self.class_probs[test_period[0]].shape[1]

    def set_prediction_result(self, class_probs: dict, pre_classes: dict):
        test_period = [min(class_probs), max(class_probs) + 1]
        if self.analysis_period[0] < test_period[0] or self.analysis_period[1] > test_period[1]:
            raise Exception(
                'Analysis period [{}] should be within the test period [{}]'.format(self.analysis_period, test_period))

        self.class_probs = class_probs
        self.pre_classes = pre_classes
        self.num_class = self.class_probs[test_period[0]].shape[1]

    def set_positions(self, ret1m: dict, value: dict):
        months = list(range(*self.analysis_period))
        self.ret1m = {k: ret1m[k] for k in months}
        self.value = {k: value[k] for k in months}

        # self.ret1m = ret1m
        # self.mcap = mcap

    def reclassify(self, recls_method, optarg=None):
        def reclassify_fcn(class_prob, recls_method, optarg, month):
            reclassifier = Reclassifier(class_prob)
            new_class = reclassifier.reclassify(recls_method, optarg)
            return new_class, month

        print('{} Reclassifying {}'.format(logheader(self), recls_method))
        months = range(self.analysis_period[0], self.analysis_period[1])
        new_classes = dict.fromkeys(list(months))
        with concurrent.futures.ThreadPoolExecutor() as executor:
            if optarg is None:
                futures = [executor.submit(reclassify_fcn, self.class_probs[m], recls_method, None, m) for m in months]
            else:
                futures = [executor.submit(reclassify_fcn, self.class_probs[m], recls_method, optarg[m], m) for m in
                           months]

            for future in concurrent.futures.as_completed(futures):
                try:
                    new_class, month = future.result()
                    new_classes[month] = new_class
                    # print('{} Reclassified for month [{}]'.format(logheader(self), to_date(month)))

                except Exception as exc:
                    print('Futures generated an exception: {}'.format(exc))

        return new_classes

    def create_quantile_ls_portfolios(self, classes):
        portfolios = create_quantile_portfolios(self.ret1m, self.value, self.num_class, classes, *self.analysis_period)
        portfolios.append(long_short_lportfolio(portfolios[0], portfolios[-1]))
        return portfolios

        # portfolios = [LPortfolio() for _ in range(self.num_class+1)]  # quantile portfolios + long-short portfolio
        #
        # months = range(self.test_period[0], self.test_period[1])
        # for m in months:
        #     for cls in range(self.num_class):
        #         idx = classes[m] == cls
        #         if any(idx):
        #             portfolios[cls].set_positions(m, self.ret1m[m].values[idx], self.mcap[m].values[idx])
        #
        # portfolios[-1] = long_short_lportfolio(portfolios[0], portfolios[-2])
        #
        # return portfolios

    def save(self, extension: str):
        fpath = get_output_dir(self.test_id) + 'report_{}_{}_{}.pickle'.format(*(self.analysis_period), extension)
        print('{} Saving results to {}'.format(logheader(self), fpath))
        pickle.dump(self.report, open(fpath, 'wb'), True)

    def load(self, extension: str):
        fpath = get_output_dir(self.test_id) + 'report_{}_{}_{}.pickle'.format(*(self.analysis_period), extension)
        print('{} Saving results from {}'.format(logheader(self), fpath))
        self.report = pickle.load(open(fpath, 'rb'))


# Inheritance example
class ReclsAnalyzer(Analyzer):
    def __init__(self, test_id, analysis_period):
        Analyzer.__init__(self, test_id, analysis_period)
        self.ret_dict_ew: dict = {}
        self.ret_dict_vw: dict = {}
        self.criteria: list = []

    def make_report1(self, class_returns, class_cls, criteria, ret12m=None):
        report_vw_sr = pd.DataFrame()  # value-weighted sharp ratio
        report_vw_mr = pd.DataFrame()  # value-weighted mean return
        report_ew_sr = pd.DataFrame()  # equal-weighted sharp ratio
        report_ew_mr = pd.DataFrame()  # equal-weighted mean return

        vw_sr = np.empty(self.num_class + 1)
        vw_mr = np.empty(self.num_class + 1)
        ew_sr = np.empty(self.num_class + 1)
        ew_mr = np.empty(self.num_class + 1)

        pre_classes_dict = {}
        ret_df_dict_ew = {}
        ret_df_dict_vw = {}

        for criterion in criteria:
            if criterion == "by_cumprob_diff_3":
                new_classes = self.reclassify(BY_CUMPROB_DIFF, class_cls)
            elif criterion == ON_RETURN:
                new_classes = self.reclassify(criterion, class_returns)
            elif criterion == "original":
                new_classes = self.pre_classes
            elif criterion == ON_SHARPE:
                new_classes = self.reclassify(criterion, class_returns)
            elif criterion == 'JT':
                new_classes = self.reclassify(ON_EXTERNAL, ret12m)
            else:
                new_classes = self.reclassify(criterion)
            pre_classes_dict[criterion] = new_classes
            portfolios = self.create_quantile_ls_portfolios(new_classes)

            ret_df_ew = pd.DataFrame(
                index=range(self.analysis_period[0], self.analysis_period[1]))  # value-weighted sharp ratio
            ret_df_vw = pd.DataFrame(
                index=range(self.analysis_period[0], self.analysis_period[1]))  # value-weighted sharp ratio
            for i, pf in enumerate(portfolios):
                ret_df_ew[i] = pf.get_return(*(self.analysis_period), EW)
                ret_df_vw[i] = pf.get_return(*(self.analysis_period), VW)
            ret_df_dict_ew[criterion] = ret_df_ew
            ret_df_dict_vw[criterion] = ret_df_vw

            for i, pf in enumerate(portfolios):
                sharpe, cum_ret, mean, std = pf.get_performance(*(self.analysis_period), VW)
                vw_sr[i] = sharpe * np.sqrt(12)
                vw_mr[i] = mean * 12
                sharpe, cum_ret, mean, std = pf.get_performance(*(self.analysis_period), EW)
                ew_sr[i] = sharpe * np.sqrt(12)
                ew_mr[i] = mean * 12

            report_vw_sr[criterion] = vw_sr
            report_vw_mr[criterion] = vw_mr
            report_ew_sr[criterion] = ew_sr
            report_ew_mr[criterion] = ew_mr

        # print(report_vw_sr)
        # print(report_vw_mr)
        # print(report_ew_sr)
        # print(report_ew_mr)

        self.ret_dict_ew = ret_df_dict_ew
        self.ret_dict_vw = ret_df_dict_vw
        self.report['vw_sr'] = report_vw_sr
        self.report['vw_mr'] = report_vw_mr
        self.report['ew_sr'] = report_ew_sr
        self.report['ew_mr'] = report_ew_mr

        return pre_classes_dict

    def make_report2(self):

        report_vw = np.empty([self.num_class + 1, 4])
        report_ew = np.empty([self.num_class + 1, 4])

        new_classes = self.reclassify(ON_PROB)
        portfolios = self.create_quantile_ls_portfolios(new_classes)

        for i, pf in enumerate(portfolios):
            report_vw[i, :] = np.array([pf.get_performance(self.analysis_period[0], self.analysis_period[1], VW)])
            report_ew[i, :] = np.array([pf.get_performance(self.analysis_period[0], self.analysis_period[1], EW)])

        column_names = ['Sharpe', 'Cum Ret', 'Mean Ret', 'Std Ret']
        index_names = list(range(self.num_class + 1))
        report_vw = pd.DataFrame(report_vw, columns=column_names, index=index_names)
        report_ew = pd.DataFrame(report_ew, columns=column_names, index=index_names)
        # print(report_vw)
        # print(report_ew)

        self.report['vw'] = report_vw
        self.report['ew'] = report_ew

    def make_extreme_report(self):
        criterion = 'extremely'
        report_vw_sr = pd.DataFrame()  # value-weighted sharp ratio
        report_vw_mr = pd.DataFrame()  # value-weighted mean return
        report_ew_sr = pd.DataFrame()  # equal-weighted sharp ratio
        report_ew_mr = pd.DataFrame()  # equal-weighted mean return

        vw_sr = np.empty(self.num_class + 1)
        vw_mr = np.empty(self.num_class + 1)
        ew_sr = np.empty(self.num_class + 1)
        ew_mr = np.empty(self.num_class + 1)

        ret_df_dict_ew = {}
        ret_df_dict_vw = {}
        portfolios = self.create_quantile_ls_portfolios(self.pre_classes)
        ret_df_ew = pd.DataFrame(
            index=range(self.analysis_period[0], self.analysis_period[1]))  # value-weighted sharp ratio
        ret_df_vw = pd.DataFrame(
            index=range(self.analysis_period[0], self.analysis_period[1]))  # value-weighted sharp ratio
        for i, pf in enumerate(portfolios):
            ret_df_ew[i] = pf.get_return(*(self.analysis_period), EW)
            ret_df_vw[i] = pf.get_return(*(self.analysis_period), VW)
        ret_df_dict_ew[criterion] = ret_df_ew
        ret_df_dict_vw[criterion] = ret_df_vw

        for i, pf in enumerate(portfolios):
            sharpe, cum_ret, mean, std = pf.get_performance(*(self.analysis_period), VW)
            vw_sr[i] = sharpe * np.sqrt(12)
            vw_mr[i] = mean * 12
            sharpe, cum_ret, mean, std = pf.get_performance(*(self.analysis_period), EW)
            ew_sr[i] = sharpe * np.sqrt(12)
            ew_mr[i] = mean * 12

        report_vw_sr[criterion] = vw_sr
        report_vw_mr[criterion] = vw_mr
        report_ew_sr[criterion] = ew_sr
        report_ew_mr[criterion] = ew_mr

        self.ret_dict_ew = ret_df_dict_ew
        self.ret_dict_vw = ret_df_dict_vw
        self.report['vw_sr'] = report_vw_sr
        self.report['vw_mr'] = report_vw_mr
        self.report['ew_sr'] = report_ew_sr
        self.report['ew_mr'] = report_ew_mr

    def get_pf_cum_ret(self, class_returns, class_cls, criteria, ret12m=None):

        ret_df_dict_ew = {}
        ret_df_dict_vw = {}

        for criterion in criteria:
            if criterion == "by_cumprob_diff_3":
                new_classes = self.reclassify(BY_CUMPROB_DIFF, class_cls)
            elif criterion == ON_RETURN:
                new_classes = self.reclassify(criterion, class_returns)
            elif criterion == "original":
                new_classes = self.pre_classes
            elif criterion == ON_SHARPE:
                new_classes = self.reclassify(criterion, class_returns)
            elif criterion == 'JT':
                new_classes = self.reclassify(ON_EXTERNAL, ret12m)
            else:
                new_classes = self.reclassify(criterion)
            portfolios = self.create_quantile_ls_portfolios(new_classes)
            ret_df_ew = pd.DataFrame(
                index=range(self.analysis_period[0], self.analysis_period[1]))  # value-weighted sharp ratio
            ret_df_vw = pd.DataFrame(
                index=range(self.analysis_period[0], self.analysis_period[1]))  # value-weighted sharp ratio
            for i, pf in enumerate(portfolios):
                ret_df_ew[i] = pf.get_return(*(self.analysis_period), EW)
                ret_df_vw[i] = pf.get_return(*(self.analysis_period), VW)
            ret_df_dict_ew[criterion] = ret_df_ew
            ret_df_dict_vw[criterion] = ret_df_vw
        return ret_df_dict_ew, ret_df_dict_vw

    def true_predict_matrix(self, y, ):
        true_predict_dict = {}
        mat = 0
        for t in self.pre_classes.keys():
            true_predict_pd = pd.DataFrame()
            for cls in range(self.num_class):
                ratio = np.zeros(self.num_class)
                pre_cls = self.pre_classes[t][y[t] == cls]
                for i in range(self.num_class):
                    ratio[i] = sum(pre_cls == i) / len(pre_cls)
                true_predict_pd[cls] = ratio
            true_predict_dict[t] = true_predict_pd
            mat += true_predict_pd.values
        return pd.DataFrame(data=mat / len(self.pre_classes), columns=range(self.num_class))

    def save(self, extension: str):
        fpath = mp.get_output_dir(self.test_id) + 'report_{}_{}_{}.pickle'.format(*(self.analysis_period), extension)
        fpath2 = mp.get_output_dir(self.test_id) + 'monthly_returns_{}_{}_{}.pickle'.format(*(self.analysis_period),
                                                                                         extension)
        print('{} Saving results to {}'.format(logheader(self), fpath))
        pickle.dump(self.report, open(fpath, 'wb'), True)
        pickle.dump([self.ret_dict_ew, self.ret_dict_vw], open(fpath2, 'wb'), True)

    def load(self, extension: str):
        fpath = mp.get_output_dir(self.test_id) + 'report_{}_{}_{}.pickle'.format(*(self.analysis_period), extension)
        fpath2 = mp.get_output_dir(self.test_id) + 'monthly_returns_{}_{}_{}.pickle'.format(*(self.analysis_period),
                                                                                         extension)
        print('{} Saving results from {}'.format(logheader(self), fpath))
        self.report = pickle.load(open(fpath, 'rb'))
        ret = pickle.load(open(fpath2, 'rb'))
        self.ret_dict_ew = ret[0]
        self.ret_dict_vw = ret[1]

    def plot_cul_ret_long_short(self, legend, criteria=None):
        color_list = ['m', 'r', 'g', 'b', 'c', 'y', 'k']
        axis_x = []
        for x in range(self.analysis_period[0], self.analysis_period[1]):
            axis_x.append(datetime.strptime(mp.to_date(x), "%Y-%m"))
        if criteria is None: criteria = self.criteria

        plt.figure('{}_ew_long_short'.format(self.test_id))
        num = 0
        for criterion, label in zip(criteria, legend):
            if criterion != 'JT':
                plt.plot(axis_x, np.log(1 + self.ret_dict_ew[criterion][0]).cumsum(), color=color_list[num], label=label)
                plt.plot(axis_x, np.log(1 + self.ret_dict_ew[criterion][9]).cumsum(), color=color_list[num], linestyle='--',
                         label='_nolegend_')
            num += 1

        plt.figure('{}_ev_long_short'.format(self.test_id))
        num = 0
        for criterion, label in zip(criteria, legend):
            if criterion != 'JT':
                plt.plot(axis_x, np.log(1 + self.ret_dict_vw[criterion][0]).cumsum(), color=color_list[num], label=label)
                plt.plot(axis_x, np.log(1 + self.ret_dict_vw[criterion][9]).cumsum(), color=color_list[num], linestyle='--',
                         label='_nolegend_')
            num += 1
        plt.legend(loc='upper left', prop={'size': 24})

    def plot_cul_ret(self, legend, criteria=None):
        color_list = ['m', 'r', 'g', 'b', 'c', 'y', 'k']
        axis_x = []
        for x in range(self.analysis_period[0], self.analysis_period[1]):
            axis_x.append(datetime.strptime(mp.to_date(x), "%Y-%m"))

        if criteria is None: criteria = self.criteria

        plt.figure('{}_ew'.format(self.test_id))
        num = 0
        for criterion, label in zip(criteria, legend):
            if criterion != 'JT':
                plt.plot(axis_x, np.log(1 + self.ret_dict_ew[criterion][10]).cumsum(), color=color_list[num],
                         label=label)
            num += 1
        plt.legend(loc='upper left', prop={'size': 24})

        plt.figure('{}_vw'.format(self.test_id))
        num = 0
        for criterion, label in zip(criteria, legend):
            if criterion != 'JT':
                plt.plot(axis_x, np.log(1 + self.ret_dict_vw[criterion][10]).cumsum(), color=color_list[num],
                         label=label)
            num += 1
        plt.legend(loc='upper left', prop={'size': 24})

    def plot_acc(self, y):
        loss, acc = mp.evaluate_period_array(self.analysis_period, y, self.class_probs)
        plt.figure('{}_acc'.format(self.test_id))
        axis_x = []
        for x in range(self.analysis_period[0], self.analysis_period[1]):
            axis_x.append(datetime.strptime(mp.to_date(x), "%Y-%m"))
        plt.plot(axis_x, acc)
        plt.plot(axis_x, np.ones(len(axis_x)) * np.mean(acc))


    def print_factor_explain(self):
        fffs = mp.load_risk_factors()

        ls_df_ew = pd.DataFrame(index=range(self.analysis_period[0], self.analysis_period[1]))
        ls_df_vw = pd.DataFrame(index=range(self.analysis_period[0], self.analysis_period[1]))
        for criterion in self.ret_dict_ew.keys():
            ls_df_ew[criterion] = self.ret_dict_ew[criterion][10].values
            ls_df_vw[criterion] = self.ret_dict_vw[criterion][10].values
        print('######################################################################')
        print('The factors analysis of ew portfolios: {}'.format(self.test_id))
        df_ew = mp.get_performance(self.test_id, ls_df_ew, fffs)
        print(df_ew)

        print('######################################################################')
        print('The factors analysis of vw portfolios: {}'.format(self.test_id))
        df_vw = mp.get_performance(self.test_id, ls_df_vw, fffs)
        print(df_vw)
    #