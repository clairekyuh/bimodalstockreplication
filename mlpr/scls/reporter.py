import numpy as np
import pandas as pd
import os, glob
import ast

from mlpr.globals import *
from .classifier import *
from .reclassifier import *
from .plot_tools import *

pd.set_option('display.max_columns', 1000, 'display.float_format', '{:.3f}'.format, 'display.width', 320)


def read_csv(fpath):
    df = pd.read_csv(fpath, nrows=10)  # read a piece to get index and columns

    nheader = 1 + np.sum(df.iloc[:, -1].str.isalpha()) if df.iloc[:,
                                                          -1].dtype == 'object' else 1  # num of alphabetic rows
    index_col = [j for j, col in enumerate(df.columns) if 'Unnamed' in col]

    return pd.read_csv(fpath, header=[*range(nheader)], index_col=index_col)


########################################################################################################################
# Reporter
#
########################################################################################################################
class Reporter:
    def __init__(self, name=None, fdir='./'):
        self.name = name if name is not None else self.__class__.__name__
        self.fdir = fdir
        self.fpath = None if fdir is None else self.fdir + self.name

        # Output
        self.reports = {}
        self.figures = {}

    def __str__(self):
        return self.to_string()

    def to_string(self):
        text = ''
        for name, report in self.reports.items():
            text += f'\n\n{self.name}: {name}\n'
            text += report.to_string()
        return text

    def to_csv(self, fpath=None):
        """Save reports as csv files. reports[name] => 'fpath_name.csv'
        """
        if fpath is None: fpath = self.fpath
        if fpath[-4:] == '.csv': fpath = fpath[:-4]
        for name, report in self.reports.items():
            report.to_csv(fpath + f'_{name}.csv')

    def read_csv(self, fpath=None):
        """Get reports from all csv files in fpath: 'fpath_name.csv' => reports[name]
        """
        if fpath is None: fpath = self.fpath
        if fpath[-4:] == '.csv': fpath = fpath[:-4]
        fdir, fname = os.path.split(fpath)
        for file in os.listdir(fdir):
            if fname == file[:len(fname)] and file[-3:] == 'csv':
                self.reports[file[len(fname) + 1:-4]] = read_csv(fdir + '/' + file)
        if len(self.reports) == 0: raise Exception(f'No csv file found: {fpath}')

    def to_latex(self, buf=None):
        fh = open(self.fpath + '.tex', 'w') if buf is None else buf
        for name, report in self.reports.items():
            fh.write(f'\n\n{self.name}: {name}\n')
            report.to_latex(fh, float_format='%.2f', na_rep='')
        if buf is None: fh.close()

    def save(self):
        log(f'Saving reports to {self.fpath}...')
        os.makedirs(self.fdir, exist_ok=True)
        if self.reports:
            with open(self.fpath + '.txt', 'w') as fh:
                self.savereport(fh)
        self.savefig()

    def savereport(self, fh):
        fh.write(self.to_string())

    def savefig(self, fpath=None):
        if fpath is None: fpath = self.fpath
        for name, fig in self.figures.items():
            if fpath[-1] == '/':
                fig.savefig(fpath + f'{name}.pdf', bbox_inches='tight')
            else:
                fig.savefig(fpath + f'_{name}.pdf', bbox_inches='tight')

    def close_figs(self):
        for _, fig in self.figures.items():
            plt.close(fig)


########################################################################################################################
# IndReporter
#
########################################################################################################################
class IndReporter(Reporter):
    """Individual task reporter.
    """
    def __init__(self, task: Task, test_period, weight_scheme=EW, suffix=''):
        super().__init__(f'Report_{task.test_id}_{to_datef(test_period)}_{weight_scheme}{suffix}',
                         get_output_dir(task.test_id))

        self.task = task
        self.test_period = test_period
        self.weight_scheme = weight_scheme

        self.model = None

        # prediction results
        self.num_class = self.task.model_option.num_class
        self.tru_classes = None
        self.class_probs = None

        # per-criterion variables
        self.criteria = None
        self.pre_classes = {}
        self.portfolios = {}

        self.tru_hists = {}  # hist[criterion] = [hist_cls0, ..., hist_cls9] of the criterion
        self.pre_hists = {}  # hist[criterion] = [hist_cls0, ..., hist_cls9] of the criterion

    def set_model(self, model: Classifier, reclassifier: Reclassifier):
        if model.test_period is None:
            raise Exception(f'test_id: {model.test_id}. Prediction results does not exist.')
        if (self.test_period[0] < model.test_period[0]) or (self.test_period[1] > model.test_period[1]):
            raise Exception(f'test_id: {model.test_id}. '
                            f'test_period {to_dates(self.test_period)} should be within {to_dates(model.test_period)}')

        self.model = model

        # prediction results
        self.tru_classes = flatten(model.tru_classes, self.test_period)
        self.class_probs = flatten(model.class_probs, self.test_period)
        self.criteria = reclassifier.criteria
        self.pre_classes = {criterion: flatten(reclassifier.pre_classes[criterion], self.test_period)
                            for criterion in self.criteria}

        # portfolios have data for the default_test_period. So be careful when test_period != default_test_period.
        if self.weight_scheme == EW:
            self.portfolios = reclassifier.portfolios_ew
        else:
            self.portfolios = reclassifier.portfolios_vw

        self.gen_histogram()

    def gen_histogram(self):
        bins = np.linspace(-0.5, self.num_class - 0.5, self.num_class + 1)
        for criterion in self.criteria:
            tru_hist = []  # [hist_cls0, ..., hist_cls9]
            pre_hist = []  # [hist_cls0, ..., hist_cls9]
            for cls in range(self.num_class):
                pre_tru = self.tru_classes[self.pre_classes[criterion] == cls]
                hist_cls, _ = np.histogram(pre_tru, bins=bins, density=True)
                tru_hist.append(hist_cls)
                if criterion == BY_JT:
                    pre_hist.append(np.zeros(self.num_class))
                    pre_hist[cls][cls] = 1
                else:
                    pre_prob = self.class_probs[self.pre_classes[criterion] == cls]
                    pre_hist.append(pre_prob.mean(axis=0))
            self.tru_hists[criterion] = tru_hist
            self.pre_hists[criterion] = pre_hist

        # self.tru_classes = reclassifier.tru_classes
        # self.criteria = reclassifier.criteria
        # self.pre_classes = reclassifier.pre_classes
        # self.class_probs = reclassifier.class_probs
        #
        # self.portfolios = reclassifier.portfolios_ew if self.weight_scheme == EW else reclassifier.portfolios_vw
        #
        # tru_classes = np.concatenate([self.tru_classes[m] for m in range(*self.test_period)])
        # class_probs = np.concatenate([self.class_probs[m] for m in range(*self.test_period)])
        # bins = np.linspace(-0.5, self.num_class - 0.5, self.num_class + 1)
        # for criterion in self.criteria:
        #     tru_hist = []  # [hist_cls0, ..., hist_cls9]
        #     pre_hist = []  # [hist_cls0, ..., hist_cls9]
        #     pre_classes = np.concatenate([self.pre_classes[criterion][m] for m in range(*self.test_period)])
        #     for cls in range(self.num_class):
        #         pre_tru = tru_classes[pre_classes == cls]
        #         hist_cls, _ = np.histogram(pre_tru, bins=bins, density=True)
        #         tru_hist.append(hist_cls)
        #         pre_prob = class_probs[pre_classes == cls]
        #         pre_hist.append(pre_prob.mean(axis=0))
        #     self.tru_hists[criterion] = tru_hist
        #     self.pre_hists[criterion] = pre_hist
        #

    def release_memory(self):
        self.model = None
        self.tru_classes = None
        self.pre_classes = None  # this takes up a 100+mb memory per task if not deleted.
        self.class_probs = None

    def to_string(self):
        return self.task.__str__() + super().to_string()

    def to_csv(self, fpath=None):
        pf_properties_agg = []
        tru_hists = []
        pre_hists = []
        for criterion in self.criteria:
            pf_properties = [pf.property for pf in self.portfolios[criterion]]
            pf_properties_agg.append(pd.concat(pf_properties, keys=[*range(len(pf_properties))]))
            tru_hists.append(pd.DataFrame(np.array(self.tru_hists[criterion])))
            pre_hists.append(pd.DataFrame(np.array(self.pre_hists[criterion])))

        self.reports['tmp_portfolios'] = pd.concat(pf_properties_agg, keys=self.criteria)
        self.reports['tmp_tru_hists'] = pd.concat(tru_hists, keys=self.criteria)
        self.reports['tmp_pre_hists'] = pd.concat(pre_hists, keys=self.criteria)
        super().to_csv(fpath)
        self.reports.pop('tmp_portfolios')
        self.reports.pop('tmp_tru_hists')
        self.reports.pop('tmp_pre_hists')

    def read_csv(self, fpath=None):
        super().read_csv(fpath)
        # self.reports['class_metrics_train'].rename(columns={'msep':'MSEP', 'mser':'MSER', 'maep':'MAEP', 'maer':'MAER'}, inplace=True)
        # self.reports['class_metrics_valid'].rename(columns={'msep':'MSEP', 'mser':'MSER', 'maep':'MAEP', 'maer':'MAER'}, inplace=True)
        # self.reports['class_metrics_test'].rename(columns={'msep':'MSEP', 'mser':'MSER', 'maep':'MAEP', 'maer':'MAER'}, inplace=True)
        # super().to_csv()
        self.portfolios = {}
        pf_properties_df = self.reports.pop('tmp_portfolios')
        tru_hists = self.reports.pop('tmp_tru_hists')
        pre_hists = self.reports.pop('tmp_pre_hists')

        self.criteria = list(self.reports['mean_return'].columns)
        # self.criteria = pf_properties_df.index.levels[0]
        for criterion in self.criteria:
            portfolios = []
            pf_properties = pf_properties_df.loc[criterion]
            for i in pf_properties.index.levels[0]:
                portfolios.append(SPortfolio())
                portfolios[i].property = pf_properties.loc[i]
            self.portfolios[criterion] = portfolios

            self.tru_hists[criterion] = tru_hists.loc[criterion].values
            self.pre_hists[criterion] = pre_hists.loc[criterion].values

    def make_all(self, reports=True, figures=True):
        self.make_all_cls(reports, figures)
        self.make_all_fin(reports, figures)

    ##################################
    # Classification reports
    ##################################
    def make_all_cls(self, reports=True, figures=True):
        if reports:
            self.make_rp_class_performance()
            self.make_rp_reclass_performance()
        if figures:
            self.plot_cond_dist()
            self.plot_cond_dist_all()

    def make_rp_class_performance(self):
        if self.test_period == self.model.test_period:
            eval_test = self.model.eval_test
        else:
            eval_test = Evaluator(self.tru_classes, self.class_probs, self.test_period)

        metrics = pd.concat([self.model.eval_tra_mean.metrics, self.model.eval_val_mean.metrics, eval_test.metrics],
                            axis=1, sort=False)
        metrics.columns = ['Train', 'Valid', 'Test']
        self.reports['metrics'] = metrics

        index = pd.Index([*class_names(self.num_class), *eval_test.class_metrics.index[self.num_class:]])
        self.reports['class_metrics_train'] = self.model.eval_tra_mean.class_metrics.set_index(index)
        self.reports['class_metrics_valid'] = self.model.eval_val_mean.class_metrics.set_index(index)
        self.reports['class_metrics_test'] = eval_test.class_metrics.set_index(index)

    def make_rp_reclass_performance(self):
        criteria = [criterion for criterion in self.criteria if criterion != BY_JT]  # exclude JT
        rp_metrics = []
        rp_recls_metrics = []
        for criterion in criteria:
            eval_test = Evaluator(self.tru_classes, self.class_probs, self.test_period, self.pre_classes[criterion])
            # pre_classes = self.pre_classes[criterion]
            # if criterion == BY_JT:
            #     class_probs = np.zeros_like(self.class_probs)
            #     class_probs[np.arange(self.class_probs.shape[0]), pre_classes] = 1
            #     eval_test = Evaluator(self.tru_classes, class_probs, self.test_period, pre_classes)
            # else:
            #     eval_test = Evaluator(self.tru_classes, self.class_probs, self.test_period, pre_classes)

            rp_metrics.append(eval_test.metrics)
            rp_recls_metrics.append(eval_test.class_metrics)

        self.reports['metrics_recls'] = pd.concat(rp_metrics, axis=1)
        self.reports['metrics_recls'].columns = criteria
        self.reports['class_metrics_recls'] = pd.concat(rp_recls_metrics, keys=criteria)

    def plot_cond_dist(self, criteria=None):
        if criteria is None: criteria = self.criteria

        for criterion in criteria:
            if criterion == BY_JT: continue
            cd = CondDistFig(self.num_class, name=f'{self.name}_{criterion}')
            # cd.plot_all_classes_bar(self.tru_hists[criterion])
            cd.plot_all_classes_bar(self.pre_hists[criterion], self.tru_hists[criterion])

            # cd = CondDistFig(self.num_class, name=f'{self.name}_{criterion}')
            # pre_classes = self.pre_classes[criterion]
            # cd.plot_all_classes(pre_classes, self.tru_classes, self.test_period)

            self.figures[f'cond_dist_{criterion}'] = cd.fig

    def plot_cond_dist_all(self, criteria=None):
        if criteria is None: criteria = self.criteria

        cd = CondDistFig(self.num_class, len(criteria), f'{self.name}_cond_dist_all_criteria')
        for i, criterion in enumerate(criteria):
            # cd.plot_ls_classes_bar(self.tru_hists, i, criterion)  # only realized
            cd.plot_ls_classes_bar(self.pre_hists[criterion], i, criterion, hist_list2=self.tru_hists[criterion])

        # for i, criterion in enumerate(criteria):
        #     pre_classes = self.pre_classes[criterion]
        #     cd.plot_ls_classes(pre_classes, self.tru_classes, self.test_period, i, criterion)
        self.figures['cond_dist_all'] = cd.fig

    ##################################
    # Financial performance
    ##################################
    def make_all_fin(self, reports=True, figures=True):
        if reports:
            self.make_rp_mean_sharpe()
            self.make_rp_performance()
        if figures:
            self.plot_long_short(ls=False)
            self.plot_long_short(l=False, s=False)

    def make_rp_mean_sharpe(self, criteria=None):
        if criteria is None: criteria = self.criteria

        class_index = [*class_names(self.num_class), 'H-L']
        report_mr = pd.DataFrame(index=class_index)  # mean return
        report_sr = pd.DataFrame(index=class_index)  # sharp ratio
        report_md = pd.DataFrame(index=class_index)  # maximum drawdown
        report_md_dur = pd.DataFrame(index=class_index)  # mdd duration

        sr = np.empty(self.num_class + 1)
        mr = np.empty(self.num_class + 1)
        md = np.empty(self.num_class + 1)

        for criterion in criteria:
            md_dur = []
            for i, pf in enumerate(self.portfolios[criterion]):
                cum_ret, mr[i], std, sr[i] = pf.performance(*self.test_period)
                md[i], duration, emonth = pf.max_drawdown(*self.test_period)
                md_dur.append(to_dates([emonth-duration, emonth]))

            report_mr[criterion] = mr
            report_sr[criterion] = sr
            report_md[criterion] = md
            report_md_dur[criterion] = md_dur

        self.reports['mean_return'] = report_mr
        self.reports['sharpe_ratio'] = report_sr
        self.reports['max_drawdown'] = report_md
        self.reports['mdd_duration'] = report_md_dur

    def make_rp_performance(self):
        report_performance_all = []
        for criterion in self.criteria:
            columns = ['Cum Ret', 'Mean Ret', 'Std Ret', 'Sharpe']
            class_index = [*class_names(self.num_class), 'H-L']

            report_performance = np.array([pf.performance(*self.test_period) for pf in self.portfolios[criterion]])
            report_performance = pd.DataFrame(report_performance, columns=columns, index=class_index)

            # self.reports[f'peprformance_{criterion}'] = report_performance
            report_performance_all.append(report_performance)

        df = pd.concat(report_performance_all, axis=1, keys=self.criteria)
        self.reports['performance'] = df
        # columns0 = df.columns.levels[0]  # criteria
        # idx = pd.IndexSlice
        # i = 0
        # while True:
        #     if 4*i + 4 < len(columns0):
        #         self.reports[f'performance_{i}'] = df.loc[:, idx[columns0[4*i:4*i + 4], :]]
        #         # print(df.loc[:, idx[columns0[i:i+4], :]])
        #     else:
        #         self.reports[f'performance_{i}'] = df.loc[:, idx[columns0[4*i:4*i + len(columns0)], :]]
        #         # print(df.loc[:, idx[columns0[i:i+len(columns0)], :]])
        #         break
        #     i += 1

    def plot_long_short(self, criteria=None, ls=True, l=True, s=True):
        if criteria is None: criteria = self.criteria
        fig, ax = plot_long_short_multi(self.portfolios, criteria, self.test_period, ls, l, s, self.name)
        plot_name = 'cum_ret_'
        if ls: plot_name += 'ls_'
        if l:  plot_name += 'l_'
        if s:  plot_name += 's_'
        plot_name = plot_name[:-1]
        self.figures[plot_name] = fig

    def plot_long_short_single(self, criterion):
        fig, ax = plot_long_short_single(self.portfolios[criterion], self.test_period, name=self.name)
        self.figures[f'cum_ret_{criterion}'] = fig


########################################################################################################################
# AggReporter
#
########################################################################################################################
class AggReporter(Reporter):
    index1 = ['H', 'L', 'avg', 'wavg']  # long, short, average, weighted average (stat reports)
    index2 = ['H', 'L', 'H-L']  # long, short, l-s (fin reports)

    def __init__(self, name=None, fdir=None):
        if fdir is None: fdir = './reports/'
        super().__init__(name, fdir)

        self.raw_reports = {}  # simple concatenated reports of all tasks.

        self.test_ids = []
        self.aliases = []
        self.reporters = []

    def to_string(self):
        text = '\n\n'
        for alias, test_id, reporter in zip(self.aliases, self.test_ids, self.reporters):
            text += f'{alias} ({test_id}): {reporter.task.name}\n'
        text += super().to_string()
        return text

    def save(self, details=False, fig_details=False):
        super().save()
        if details:
            with open(self.fpath + '.txt', 'a') as fh:
                for test_id, name, reporter in zip(self.test_ids, self.aliases, self.reporters):
                    fh.write(f'\n\n{RULE1}\n{test_id}: {name}\n{RULE1}\n')
                    reporter.savereport(fh)

        if fig_details:
            for reporter in self.reporters:
                reporter.savefig(self.fdir + reporter.name)

    def to_latex(self, details=False):
        with open(self.fpath + '.tex', 'a') as fh:
            super().to_latex(fh)
            if details:
                for test_id, name, reporter in zip(self.test_ids, self.aliases, self.reporters):
                    fh.write(f'\n\n{RULE1}\n{test_id}: {name}\n{RULE1}')
                    reporter.to_latex(fh)

    def add_reporters(self, reporter: IndReporter, alias=None):
        reports = ('metrics', 'class_metrics_train', 'class_metrics_valid', 'class_metrics_test',
                   'class_metrics_recls', 'mean_return', 'sharpe_ratio', 'performance')  # reports to aggregate
        if alias is None: alias = reporter.task.test_id

        self.test_ids.append(reporter.task.test_id)
        self.aliases.append(alias)
        self.reporters.append(reporter)

        for rp_name in reports:
            if rp_name not in reporter.reports: continue
            rp = reporter.reports[rp_name]
            rp = rp.set_index([pd.Index([alias] * rp.shape[0]), rp.index])  # add alias to index
            if rp_name == 'metrics':
                rp = rp.unstack().reindex(['Loss','Acc','MSE','MAE'], axis=1, level=1)  # unstack sort values
            if rp_name not in self.raw_reports:  # first time
                self.raw_reports[rp_name] = rp
            else:
                self.raw_reports[rp_name] = pd.concat([self.raw_reports[rp_name], rp], sort=False)

    def make_all(self, classification=True, financial=True, reports=True, figures=True, rank=False, stat=False):
        if classification:
            if reports:
                self.make_rp_metrics()
                self.make_rp_class_metrics()
                self.make_rp_reclass_metrics()
            if figures:
                self.plot_cond_dist()
        if financial:
            if reports:
                self.make_rp_mean_return()
                self.make_rp_sharpe_ratio()
                self.make_rp_performance()
        if rank:
            self.make_rank_reports()
        if stat:
            self.make_stat_reports()

    def make_rp(self, rp_name, index=None):
        if rp_name not in self.raw_reports: return

        if index is None: index = self.index2
        names = [k for k in self.reports if rp_name in k]  # if there exist reports with the same name, add sequence.
        rp_name2 = rp_name if not names else f'{rp_name}_{len(names)}'
        idx = pd.IndexSlice
        nlevels = self.raw_reports[rp_name].index.nlevels
        if nlevels == 2:
            self.reports[rp_name2] = self.raw_reports[rp_name].loc[idx[:, index], :]
        elif nlevels == 3:
            self.reports[rp_name2] = self.raw_reports[rp_name].loc[idx[:, :, index], :]
        elif nlevels == 4:
            self.reports[rp_name2] = self.raw_reports[rp_name].loc[idx[:, :, :, index], :]
        return self.reports[rp_name2]

    def make_rp_metrics(self):
        if 'metrics' not in self.raw_reports: return
        self.reports['metrics'] = self.raw_reports['metrics']
        # self.reports['metrics'] = rp.unstack()

    def make_rp_class_metrics(self, index=None):
        if index is None: index = self.index1
        return self.make_rp('class_metrics_train', index), \
               self.make_rp('class_metrics_valid', index), \
               self.make_rp('class_metrics_test', index)

    def make_rp_reclass_metrics(self, index=None):
        if 'class_metrics_recls' not in self.raw_reports: return
        if index is None: index = self.index1
        rp_name = 'class_metrics_recls'
        # return self.make_rp('class_metrics_recls', index)

        reports = []
        for criterion in self.raw_reports[rp_name].index.get_level_values(1):
            rp_name2 = f'{rp_name}_{criterion}'
            idx = pd.IndexSlice
            self.reports[rp_name2] = self.raw_reports[rp_name].loc[idx[:, criterion, index], :].reset_index(1, True)
            reports.append(self.reports[rp_name2])
        return reports

    def make_rp_mean_return(self, index=None):
        return self.make_rp('mean_return', index)

    def make_rp_sharpe_ratio(self, index=None):
        return self.make_rp('sharpe_ratio', index)

    def make_rp_performance(self, index=None):
        return self.make_rp('performance', index)

    def make_rank_reports(self):
        nrank = min(max(int(len(self.test_ids) / 10), 1), 10)  # 10%
        ascending_cols = [
            'LOSS', 'MAE', 'MSE',  # metrics
            'MSEP', 'MSER', 'MAEP', 'MAER',  # class_metrics
            'STD RET',  # performance
        ]
        for rp_name, rp in self.raw_reports.items():
            self.reports[f'{rp_name}_rank'] = self.rank_report(rp, nrank, ascending_cols)

    @staticmethod
    def rank_report(rp: pd.DataFrame, nrank=1, ascending_cols=()):
        columns = rp.columns.copy()
        rp.columns = [*range(rp.shape[1])]
        nlevels = rp.index.nlevels
        if nlevels > 1:
            gb = rp.groupby(level=[*range(1, nlevels)], sort=False)
            gblen = len(gb)
        else:
            gb = rp
            gblen = 1
        rank = gb[rp.columns[0]].nlargest(nrank)
        rank = rank.reset_index(level=[*range(-nlevels, 0)])
        rank = rank.set_index(pd.Index([*range(nrank)] * gblen), append=True)  # append rank index
        rp_rank = pd.DataFrame(0, index=rank.index, columns=columns)
        for col, col2 in zip(rp.columns, columns):
            col2u = list(map(lambda x: x.upper(), col2)) if type(col2) == tuple else [col2.upper()]  # to upper
            rank = gb[col].nsmallest(nrank) if len(intersect(col2u, ascending_cols)) > 0 else gb[col].nlargest(nrank)
            rp_rank[col2] = rank.index.get_level_values(nlevels - 1)
        rp.columns = columns
        return rp_rank

    # def rank_report_singleindex(self, rp: pd.DataFrame, nrank, ascending_cols):
    #     test_ids = rp.index.values
    #     index = [*range(nrank)]
    #     rp_rank = pd.DataFrame(0, dtype=int, index=index, columns=rp.columns)
    #     for j, col in enumerate(rp.columns):
    #         rank = rp.loc[:, col].argsort()
    #         if rp.columns.get_level_values(-1)[j] not in ascending_cols: rank = rank[::-1]
    #         rp_rank.loc[:, col] = test_ids[rank[:nrank]]
    #     return rp_rank
    #
    # def rank_report_multiindex(self, rp: pd.DataFrame, nrank, ascending_cols):
    #     test_ids = rp.index.levels[0]
    #     levels = [l.tolist() for l in rp.index.levels[1:]]
    #     levels2 = levels.copy()
    #     levels2.append(list(range(nrank)))
    #     index = pd.MultiIndex.from_product(levels2, sortorder=0)
    #     rp_rank = pd.DataFrame(0, dtype=int, index=index, columns=rp.columns)
    #
    #     idx = pd.IndexSlice
    #     for i in pd.MultiIndex.from_product(levels):
    #         for j, col in enumerate(rp.columns):
    #             if len(i) == 1:
    #                 idx1 = idx[:, i[0]]
    #                 idx2 = idx[i[0], :]
    #             elif len(i) == 2:
    #                 idx1 = idx[:, i[0], i[1]]
    #                 idx2 = idx[i[0], i[1], :]
    #             elif len(i) == 3:
    #                 idx1 = idx[:, i[0], i[1], i[2]]
    #                 idx2 = idx[i[0], i[1], i[2], :]
    #             else:
    #                 raise Exception(f'Too many index levels {len(i)}')
    #
    #             rank = rp.loc[idx1, col].argsort()
    #             if rp.columns.get_level_values(-1)[j] not in ascending_cols: rank = rank[::-1]
    #             rp_rank.loc[idx2, col] = test_ids[rank[:nrank]]
    #     return rp_rank

    def make_stat_reports(self):
        for rp_name, rp in self.raw_reports.items():
            if rp.index.nlevels > 1:
                level = [*range(1, rp.index.nlevels)]  # exclude test_id index (0)
                gb = rp.groupby(level=level, sort=False)
                self.reports[rp_name + '_mean'] = gb.mean()
                self.reports[rp_name + '_std'] = gb.std()
                self.reports[rp_name + '_max'] = gb.max()
                self.reports[rp_name + '_min'] = gb.min()
            else:
                self.reports[rp_name + '_mean'] = rp.mean(axis=0).unstack(level=0)
                self.reports[rp_name + '_std'] = rp.std(axis=0).unstack(level=0)
                self.reports[rp_name + '_max'] = rp.max(axis=0).unstack(level=0)
                self.reports[rp_name + '_min'] = rp.min(axis=0).unstack(level=0)

    def plot_cond_dist(self):
        criteria = self.reporters[0].criteria
        for criterion in criteria:
            if criterion == BY_JT: continue
            self.plot_cond_dist_(criterion)

    def plot_cond_dist_(self, criterion):
        num_class = self.reporters[0].num_class
        nrow = len(self.reporters)
        cd = CondDistFig(num_class, nrow, f'{self.name}_cond_dist_{criterion}')
        for i, reporter in enumerate(self.reporters):
            cd.plot_ls_classes_bar(reporter.pre_hists[criterion], i, self.aliases[i],
                                   hist_list2=reporter.tru_hists[criterion])
            # pre_classes = reporter.pre_classes[criterion]
            # cd.plot_ls_classes(pre_classes, reporter.tru_classes, reporter.test_period, i, self.aliases[i])

        self.figures[f'cond_dist_{criterion}'] = cd.fig

    def make_stat_reporter(self, task_id=None, type='mean'):
        log(f'Making {type} reporter...')
        reporter0 = self.reporters[0]
        task0 = reporter0.task
        name = f'{task0.name}_{task0.test_id}_{self.reporters[-1].task.test_id}_{type}'
        task = Task(task_id).create(task0.train_option, task0.model_option, task0.features, task0.equity_filter,
                                  name=name)
        mreporter = IndReporter(task, reporter0.test_period, reporter0.weight_scheme)

        # copy reports
        for rp_name in self.raw_reports:
            mreporter.reports[rp_name] = self.reports[f'{rp_name}_{type}']

        if type == 'mean':
            mreporter.criteria = reporter0.criteria
            for criterion in mreporter.criteria:
                # mreporter.pre_classes[criterion] \
                #     = np.mean([reporter.pre_classes[criterion] for reporter in self.reporters], axis=0)

                nportfolios = len(reporter0.portfolios[criterion])
                mreporter.portfolios[criterion] = [SPortfolio() for _ in range(nportfolios)]
                for i in range(nportfolios):
                    mreporter.portfolios[criterion][i].property = pd.concat(
                        [reporter.portfolios[criterion][i].property for reporter in self.reporters]).groupby(
                        level=0).mean()

                mreporter.tru_hists[criterion] \
                    = np.mean([reporter.tru_hists[criterion] for reporter in self.reporters], axis=0)
                mreporter.pre_hists[criterion] \
                    = np.mean([reporter.pre_hists[criterion] for reporter in self.reporters], axis=0)

            mreporter.make_all(reports=False, figures=True)

        mreporter.save()
        mreporter.to_csv()
        # print(mreporter)
        log(f'{type} reporter saved with test_id:{task.test_id}')
        return mreporter


def make_reporter(test_id, test_period=None, weight_scheme=EW, make_fig=True, remake=False):
    task = Task(test_id).load()

    if not test_period: test_period = default_test_period(task.train_option)
    print(RULE2)
    log(f"Test ID: {test_id}, Test Period: {to_dates(test_period)}")
    print(RULE2)

    reporter = IndReporter(task, test_period, weight_scheme)

    if not remake:
        try:
            log('Loading reports...', test_id)
            reporter.read_csv()
            reporter.make_all(reports=False, figures=make_fig)
        except Exception as exce:
            print(exce)
            remake = True
    if remake:
        log('Making reports...', test_id)
        # road model
        model = Classifier(task)
        model.load_eval()
        model.load_prediction()
        reclassifier = Reclassifier().load(test_id)

        # try:
        #     reclassifier = Reclassifier(model).load()
        # except:
        #     reclassifier = make_reclassifier(task, model)
        # elapsed_time("Reclassifier loading complete")
        reporter.set_model(model, reclassifier)
        reporter.make_all(reports=True, figures=make_fig)
        #reporter.make_all_fin(reports=True, figures=make_fig)

        reporter.save()
        reporter.to_csv()
        log("Reports generated.", test_id)

    reporter.release_memory()
    return reporter


jt_test_id = 10001
def make_jt_reporter(test_id, test_period=None, weight_scheme=EW, make_fig=True, remake=False):
    print(RULE2)
    log(f"Test ID: {jt_test_id}")
    print(RULE2)

    if not remake:
        try:
            log('Loading reports...', jt_test_id)
            task = Task(jt_test_id).load()
            if not test_period: test_period = default_test_period(task.train_option)
            reporter = IndReporter(task, test_period, weight_scheme)

            reporter.read_csv()
            reporter.make_all(reports=False, figures=make_fig)
        except Exception as exce:
            print(exce)
            remake = True
    if remake:
        log('Making reports...', test_id)
        task = Task(test_id).load()
        if not test_period: test_period = default_test_period(task.train_option)

        # Load a reporter to copy.
        model = Classifier(task)
        model.load_eval()
        model.load_prediction()
        reclassifier = Reclassifier().load(test_id, test_period)

        task.test_id = jt_test_id
        task.name = 'JT'
        reporter = IndReporter(task, test_period, weight_scheme)

        reporter.set_model(model, reclassifier)
        reporter.class_probs = np.zeros_like(reporter.class_probs)
        reporter.class_probs[np.arange(reporter.class_probs.shape[0]), reporter.pre_classes[BY_JT]] = 1
        reporter.gen_histogram()
        reporter.model.eval_test = Evaluator(reporter.tru_classes, reporter.class_probs, reporter.test_period)

        for criterion in reporter.criteria:
            if criterion == BY_JT: continue
            reporter.pre_classes[criterion] = reporter.pre_classes[BY_JT]
            reporter.portfolios[criterion] = reporter.portfolios[BY_JT]
            reporter.tru_hists[criterion] = reporter.tru_hists[BY_JT]
            reporter.pre_hists[criterion] = reporter.pre_hists[BY_JT]

        reporter.make_all()
        reporter.reports['metrics'].loc[:, 'Train'] = np.nan
        reporter.reports['metrics'].loc[:, 'Valid'] = np.nan
        reporter.reports.pop('class_metrics_train')
        reporter.reports.pop('class_metrics_valid')

        task.resetdir()
        reporter.save()
        reporter.to_csv()

    return reporter
    # eval_test = Evaluator(jt_reporter.tru_classes, jt_reporter.class_probs, jt_reporter.test_period)
    # metrics = pd.DataFrame(index=eval_test.metrics.index, columns=['Train', 'Valid', 'Test'])
    # metrics['Test'] = eval_test.metrics
    # jt_reporter.reports['metrics'] = metrics
    # jt_reporter.reports['class_metrics_test'] = eval_test.class_metrics
    #
    # jt_reporter.make_rp_mean_sharpe()
    # jt_reporter.make_rp_performance()
    # jt_reporter.plot_cond_dist()
    # jt_reporter.plot_cond_dist_all()
    # jt_reporter.plot_long_short(ls=False)
    # jt_reporter.plot_long_short(l=False, s=False)


def make_aggreporter(test_ids, test_period=None, weight_scheme=EW, aliases=None,
                     make_fig=False, make_rank=False, make_stat=False,
                     make_task_fig=False, remake=False, remake_task=False):
    # if len(test_ids) == 1:
    #     return make_reporter(test_ids[0], test_period, weight_scheme, make_task_fig, remake_task)

    if test_period:
        name = f'AggReport_{test_ids[0]}_{test_ids[-1]}_{to_datef(test_period)}_{weight_scheme}'
    else:
        name = f'AggReport_{test_ids[0]}_{test_ids[-1]}_{weight_scheme}'
    aggreporter = AggReporter(name)

    if not remake:
        try:
            log(f'Loading aggreporter from {aggreporter.fpath}...')
            aggreporter.read_csv()
            aggreporter.make_all(reports=False, figures=make_fig, rank=make_rank, stat=make_stat)
        except Exception as exce:
            print(exce)
            remake = True
    if remake:
        log('Making aggreporter...')
        if aliases is None: aliases = test_ids
        for test_id, alias in zip(test_ids, aliases):
            if test_id == jt_test_id:
                reporter = make_jt_reporter(test_ids[0], test_period, weight_scheme, make_task_fig, remake_task)
            else:
                reporter = make_reporter(test_id, test_period, weight_scheme, make_task_fig, remake_task)

            reporter.close_figs()  # there could be too many unshown figures.
            aggreporter.add_reporters(reporter, alias=alias)

        aggreporter.make_all(reports=True, figures=make_fig, rank=make_rank, stat=make_stat)

    return aggreporter

    # def plot_acc(self, y):
    #     loss, acc = mp.evaluate_period_array(self.test_period, y, self.class_probs)
    #     plt.figure('{}_acc'.format(self.test_id))
    #     axis_x = []
    #     for x in range(self.test_period[0], self.analysis_period[1]):
    #         axis_x.append(datetime.strptime(mp.to_date(x), "%Y-%m"))
    #     plt.plot(axis_x, acc)
    #     plt.plot(axis_x, np.ones(len(axis_x)) * np.mean(acc))

# def print_factor_explain(self):
#     fffs = mp.load_risk_factors()
#
#     ls_df_ew = pd.DataFrame(index=range(self.test_period[0], self.analysis_period[1]))
#     ls_df_vw = pd.DataFrame(index=range(self.test_period[0], self.analysis_period[1]))
#     for criterion in self.ret_dict_ew.keys():
#         ls_df_ew[criterion] = self.ret_dict_ew[criterion][10].values
#         ls_df_vw[criterion] = self.ret_dict_vw[criterion][10].values
#     print('######################################################################')
#     print('The factors analysis of ew portfolios: {}'.format(self.test_id))
#     df_ew = mp.get_performance(self.test_id, ls_df_ew, fffs)
#     print(df_ew)
#
#     print('######################################################################')
#     print('The factors analysis of vw portfolios: {}'.format(self.test_id))
#     df_vw = mp.get_performance(self.test_id, ls_df_vw, fffs)
#     print(df_vw)


# class AggReporter2(Reporter):
#     index1 = [0, -3, -2, -1]  # long, short, average, weighted average (stat reports)
#     index2 = [0, -2, -1]  # long, short, l-s (fin reports)
#
#     def __init__(self, name=None, fdir=None):
#         if fdir is None: fdir = './reports/'
#         super().__init__(name, fdir)
#
#         self.stat_reports = {}  # statistics reports across tasks.
#
#         self.test_ids = []
#         self.names = []
#         self.reporter1_list = []
#         self.reporter2_list = []
#
#     def to_string(self):
#         # text = '\n\n'+RULE1+'\n' + f"{self.name}{ext}\n" + RULE1
#         text = '\n\n'
#         for test_id, name in zip(self.test_ids, self.names):
#             text += f'{test_id}: {name}\n'
#         text += super().to_string()
#         return text
#
#     def save(self, details=False):
#         super().save()
#         if details:
#             with open(self.fpath + '.txt', 'a') as fh:
#                 for test_id, name, rp1, rp2 in zip(self.test_ids, self.names, self.reporter1_list, self.reporter2_list):
#                     fh.write(f'\n\n{RULE1}\n{test_id}: {name}\n{RULE1}')
#                     rp1.savereport(fh)
#                     rp2.savereport(fh)
#
#             for test_id, rp1, rp2 in zip(self.test_ids, self.reporter1_list, self.reporter2_list):
#                 rp1.savefig(self.fpath + f'_{test_id}')
#                 rp2.savefig(self.fpath + f'_{test_id}')
#
#     def to_latex(self, details=False):
#         super().to_latex()
#         if details:
#             with open(self.fpath + '.csv', 'a') as fh:
#                 for test_id, name, rp1, rp2 in zip(self.test_ids, self.names, self.reporter1_list, self.reporter2_list):
#                     fh.write(f'\n\n{RULE1}\n{test_id}: {name}\n{RULE1}')
#                     rp1.to_latex(fh)
#                     rp2.to_latex(fh)
#
#     def add_reporters(self, reporter1: Reporter1, reporter2: Reporter2, name=None):
#         if name is None: name = reporter1.model.test_id
#
#         self.test_ids.append(reporter1.model.test_id)
#         self.names.append(name)
#         self.reporter1_list.append(reporter1)
#         self.reporter2_list.append(reporter2)
#
#     def make_all(self, reporter1=True, reporter2=True, reports=True, figures=True):
#         if reporter1:
#             if reports:
#                 self.make_rp_metrics()
#                 self.make_rp_class_metrics()
#             if figures:
#                 self.plot_cond_dist()
#
#         if reporter2:
#             if reports:
#                 self.make_rp_mean_return()
#                 self.make_rp_sharpe_ratio()
#                 self.make_rp_performance()
#
#     def make_rp_metrics(self):
#         rp_metrics = [reporter.reports['metrics'] for reporter in self.reporter1_list]
#         df = pd.concat(rp_metrics, keys=self.names)
#         df = df.unstack()
#         self.reports['metrics'] = df
#
#     def make_rp_class_metrics(self):
#         index = self.index1
#         rp_class_metrics = []
#         for reporter in self.reporter1_list:
#             df = pd.concat([reporter.reports['class_metrics_Train'].iloc[index],
#                             reporter.reports['class_metrics_Valid'].iloc[index],
#                             reporter.reports['class_metrics_Test'].iloc[index]],
#                            keys=['Train', 'Valid', 'Test'])
#             rp_class_metrics.append(df)
#
#         df = pd.concat(rp_class_metrics, keys=self.names)
#         self.reports['class_metrics'] = df
#
#     def plot_cond_dist(self):
#         criteria = self.reporter1_list[0].criteria
#         for criterion in criteria:
#             self.plot_cond_dist_(criterion)
#
#     def plot_cond_dist_(self, criterion):
#         num_class = self.reporter1_list[0].num_class
#         nrow = len(self.reporter1_list)
#         cd = CondDistFig(num_class, nrow, f'{self.name}_cond_dist_{criterion}')
#         for i, rp1 in enumerate(self.reporter1_list):
#             pre_classes = rp1.pre_classes[criterion]
#             cd.plot_ls_classes(pre_classes, rp1.tru_classes, rp1.test_period, i, str(self.test_ids[i]))
#
#         self.figures[f'cond_dist_{criterion}'] = cd.fig
#
#     def make_rp_mean_return(self):
#         index = self.index2
#         rp_mean_return = [reporter.reports['mean_return'].iloc[index] for reporter in self.reporter2_list]
#
#         df = pd.concat(rp_mean_return, keys=self.names)
#         self.reports['mean_return'] = df
#
#     def make_rp_sharpe_ratio(self):
#         index = self.index2
#         rp_sharpe_ratio = [reporter.reports['sharpe_ratio'].iloc[index] for reporter in self.reporter2_list]
#
#         df = pd.concat(rp_sharpe_ratio, keys=self.names)
#         self.reports['sharpe_ratio'] = df
#
#     def make_rp_performance(self):
#         index = self.index2
#         for rp_name in self.reporter2_list[0].reports:
#             if 'performance' not in rp_name: continue
#             rp_performance = [reporter.reports[rp_name].iloc[index] for reporter in self.reporter2_list]
#
#             df = pd.concat(rp_performance, keys=self.names)
#             self.reports[rp_name] = df
#         # # index = [0, -2, -1]  # long, short, l-s
#         # index = self.index
#         # rp_performance = []
#         # for rp in self.reporter2_list:
#         #     rp_performance_list = [rp.reports[f'peprformance_{criterion}'].iloc[index] for criterion in rp.criteria]
#         #     rp_performance.append(pd.concat(rp_performance_list, axis=1, keys=rp.criteria))
#         #
#         # df = pd.concat(rp_performance, keys=self.names)
#         # # self.reports['performance'] = df
#         # columns0 = df.columns.levels[0]  # criteria
#         # idx = pd.IndexSlice
#         # i = 0
#         # while True:
#         #     if i+4 < len(columns0):
#         #         self.reports[f'performance_{i}'] = df.loc[:, idx[columns0[i:i+4], :]]
#         #         # print(df.loc[:, idx[columns0[i:i+4], :]])
#         #     else:
#         #         self.reports[f'performance_{i}'] = df.loc[:, idx[columns0[i:i+len(columns0)], :]]
#         #         # print(df.loc[:, idx[columns0[i:i+len(columns0)], :]])
#         #         break
#         #     i += 4
#
#     def make_rank_reports(self):
#         nrank = min(max(int(len(self.test_ids) / 10), 1), 10)
#         rp_names = ['metrics', 'class_metrics', 'mean_return', 'sharpe_ratio', 'performance']  # reports to rank
#
#         ascending_cols = {
#             'metrics': ['Loss', 'MAE', 'MSE'],
#             'class_metrics': ['pre', 'rec', 'maep', 'maer'],
#             'mean_return': [],
#             'sharpe_ratio': [],
#             'performance': ['Std Ret'],
#             # 'performance_0': ['Std Ret'],
#             # 'performance_1': ['Std Ret']
#         }
#         for rp_name in rp_names:
#             if self.reports[rp_name].index.nlevels == 1:
#                 rp_rank = self.rank_report_singleindex(rp_name, self.reports[rp_name], nrank, ascending_cols[rp_name])
#             else:
#                 rp_rank = self.rank_report_multiindex(rp_name, self.reports[rp_name], nrank, ascending_cols[rp_name])
#             self.reports[f'{rp_name}_rank'] = rp_rank
#
#     def rank_report_singleindex(self, rp_name, rp: pd.DataFrame, nrank, ascending_cols):
#         test_ids = rp.index.values
#         index = list(range(nrank))
#         rp_rank = pd.DataFrame(0, dtype=int, index=index, columns=rp.columns)
#         for j, col in enumerate(rp.columns):
#             rank = rp.loc[:, col].argsort()
#             if rp.columns.get_level_values(-1)[j] not in ascending_cols: rank = rank[::-1]
#             rp_rank.loc[:, col] = test_ids[rank[:nrank]]
#         return rp_rank
#
#     def rank_report_multiindex(self, rp_name, rp: pd.DataFrame, nrank, ascending_cols):
#         test_ids = rp.index.levels[0]
#         levels = [l.tolist() for l in rp.index.levels[1:]]
#         levels2 = levels.copy()
#         levels2.append(list(range(nrank)))
#         index = pd.MultiIndex.from_product(levels2)
#         rp_rank = pd.DataFrame(0, dtype=int, index=index, columns=rp.columns)
#
#         idx = pd.IndexSlice
#         for i in pd.MultiIndex.from_product(levels):
#             for j, col in enumerate(rp.columns):
#                 if len(i) == 1:
#                     idx1 = idx[:, i[0]]
#                     idx2 = idx[i[0], :]
#                 elif len(i) == 2:
#                     idx1 = idx[:, i[0], i[1]]
#                     idx2 = idx[i[0], i[1], :]
#                 elif len(i) == 3:
#                     idx1 = idx[:, i[0], i[1], i[2]]
#                     idx2 = idx[i[0], i[1], i[2], :]
#                 else:
#                     raise Exception(f'Too many index levels {len(i)}')
#
#                 rank = rp.loc[idx1, col].argsort()
#                 if rp.columns.get_level_values(-1)[j] not in ascending_cols: rank = rank[::-1]
#                 rp_rank.loc[idx2, col] = test_ids[rank[:nrank]]
#         return rp_rank
#
#     def make_stat_reports(self):
#         for rp_name in self.reporter1_list[0].reports:
#             rp_list = [reporter.reports[rp_name] for reporter in self.reporter1_list]
#             rp = pd.concat(rp_list)
#             level = list(range(1, rp.index.nlevels))  # exclude test_id index (0)
#             gp = rp.groupby(level=level)
#             self.reports[f'{rp_name}_mean'] = gp.mean()
#             self.reports[f'{rp_name}_std'] = gp.std()
#             self.reports[f'{rp_name}_min'] = gp.min()
#             self.reports[f'{rp_name}_max'] = gp.max()
#
