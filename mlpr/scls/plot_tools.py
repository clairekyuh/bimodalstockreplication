import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from pandas.plotting import register_matplotlib_converters

from mlpr.globals import *

register_matplotlib_converters()
# plt.rc('text', usetex=True)
# plt.rc('font', family='serif', size=10)


class CondDistFig:
    def __init__(self, num_class, nrow=None, name=None):
        self.num_class = num_class
        self.nrow = nrow if nrow is not None else np.ceil(num_class / 2).astype(int)
        self.fig, self.axes = plt.subplots(self.nrow, 2, figsize=(6.4, 1.05 * self.nrow+0.25), sharey='all')
        # self.fig, self.axes = plt.subplots(self.nrow, 2, figsize=(6.4, 0.75 * self.nrow+0.25), sharey='all')
        self.fig.tight_layout()
        self.fig.subplots_adjust(hspace=0.4)
        for i in range(self.nrow):
            self.axes[i,0].set_ylim(0,.275)
            self.axes[i,1].set_ylim(0,.275)
            # self.axes[i,0].set_ylim(0,.22)
            # self.axes[i,1].set_ylim(0,.22)

        if name: self.fig.canvas.set_window_title(f'Fig{self.fig.number}. {name}')

    def plot_all_classes_bar(self, hist_list, hist_list2=None):
        num_class = self.num_class
        for cls in range(num_class):
            xticks = False if cls < num_class-2 else True
            if hist_list2 is None:
                self.plot_bar(divmod(cls, 2), hist_list[cls], class_name(cls, num_class), xticks=xticks)
            else:
                self.plot_double_bar(divmod(cls, 2), [hist_list[cls], hist_list2[cls]],
                                     title=class_name(cls, num_class), xticks=xticks)

    def plot_ls_classes_bar(self, hist_list, row, title=None, color=None, hist_list2=None):
        num_class = self.num_class
        xticks = False if row < self.nrow-1 else True
        if hist_list2 is None:
            self.plot_bar((row, 0), hist_list[0], f'{title} (H)', color, xticks)
            self.plot_bar((row, 1), hist_list[num_class-1], f'{title} (L)', color, xticks)
        else:
            self.plot_double_bar((row, 0), [hist_list[0], hist_list2[0]],
                                 f'{title} (H)', color, xticks)
            self.plot_double_bar((row, 1), [hist_list[num_class-1], hist_list2[num_class-1]],
                                 f'{title} (L)', color, xticks)

    def plot_bar(self, loc, hist, title=None, color=None, xticks=False):
        if color is None: color = COLOR10[0]
        ax = self.axes[loc[0], loc[1]]
        num_class = self.num_class
        x = np.arange(num_class)
        ax.bar(x, hist, width=0.8, color=color, alpha=0.8)
        # ax.set_xlabel(cls)
        ax.set_ylabel('')
        ax.axvline(np.dot(x,hist), color=color, linestyle='dashed', linewidth=1.5, alpha=1)  # add mean line
        if title: self.set_title(ax, title)
        if xticks:
            ax.set_xticks(x)
            ax.set_xticklabels(class_names(num_class))
        else:
            ax.set_xticks([])
        return ax

    def plot_double_bar(self, loc, hist, title=None, color=None, xticks=False, label=None):
        if color is None: color = (COLOR10[1], COLOR10[0])
        if label is None: label = (None, None)

        ax = self.axes[loc[0], loc[1]]
        num_class = self.num_class
        x = np.arange(num_class)
        ax.bar(x - 0.2, hist[0], width=0.4, color=color[0], alpha=0.8, label=label[0])
        ax.bar(x + 0.2, hist[1], width=0.4, color=color[1], alpha=0.8, label=label[1])
        # ax.set_xlabel(cls)
        ax.set_ylabel('')
        ax.axvline(np.dot(x, hist[0]), color=color[0], linestyle='dashed', linewidth=1., alpha=1)  # add mean line
        ax.axvline(np.dot(x, hist[1]), color=color[1], linestyle='dashed', linewidth=1., alpha=1)  # add mean line
        if label[0]: ax.legend(loc='upper left', prop={'size': 10})
        if title: self.set_title(ax, title)
        if xticks:
            ax.set_xticks(x)
            ax.set_xticklabels(class_names(num_class))
        else:
            ax.set_xticks([])
        return ax

    def plot_all_classes(self, pre_classes, tru_classes, period):
        num_class = self.num_class
        for cls in range(num_class):
            xticks = False if cls < num_class-2 else True
            self.plot_class(divmod(cls, 2), pre_classes, tru_classes, period, cls, class_name(cls, num_class), xticks=xticks)

    def plot_ls_classes(self, pre_classes, tru_classes, period, row, title=None, color=None):
        num_class = self.num_class
        xticks = False if row < self.nrow-1 else True
        self.plot_class((row, 0), pre_classes, tru_classes, period, 0, f'{title} (H)', color, xticks)
        self.plot_class((row, 1), pre_classes, tru_classes, period, num_class-1, f'{title} (L)', color, xticks)

    def plot_class(self, loc, pre_classes, tru_classes, period, cls, title=None, color=None, xticks=False):
        pre_tru = np.concatenate([tru_classes[m][pre_classes[m] == cls] for m in range(*period)])
        self.plot_hist(loc, pre_tru, title, color, xticks)

    def plot_hist(self, loc, array, title=None, color=None, xticks=False):
        if color is None: color = COLOR10[0]
        ax = self.axes[loc[0], loc[1]]
        num_class = self.num_class
        bins = np.linspace(-0.5, num_class - 0.5, num_class + 1)
        ax.hist(array, bins=bins, density=True, rwidth=0.8, color=color, alpha=0.8)
        # ax.set_xlabel(cls)
        ax.set_ylabel('')
        ax.axvline(array.mean(), color=color, linestyle='dashed', linewidth=1.5, alpha=1.0)  # add mean line
        if title: self.set_title(ax, title)
        if xticks:
            ax.set_xticks(range(num_class))
            ax.set_xticklabels(class_names(num_class))
        else:
            ax.set_xticks([])
        return ax

    def set_title(self, ax, title):
        ax.set_title(title, {'fontsize': 10}, pad=4)


def plot_long_short_multi(portfolios, criteria, period=None, ls=True, l=True, s=True, name=''):
    fig, ax = plt.subplots()
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

    if criteria is None: criteria = portfolios.keys()
    if period is None: period = portfolios[min(portfolios)][0].period()
    x = [datetime.strptime(to_date(m), "%Y%m") for m in range(*period)]

    for i, criterion in enumerate(criteria):
        portfolio = portfolios[criterion]
        linestyles = ['-', ':', '--']
        labels = [criterion, '_nolegend_', '_nolegend_']
        j = 0
        if ls:
            ax.plot(x, portfolio[-1].cum_return_series(*period, zero_start=True), color=COLOR10[i],
                    linestyle=linestyles[j], label=labels[j])
            j += 1
        if l:
            ax.plot(x, portfolio[0].cum_return_series(*period, zero_start=True), color=COLOR10[i],
                    linestyle=linestyles[j], label=labels[j])
            j += 1
        if s:
            ax.plot(x, portfolio[-2].cum_return_series(*period, zero_start=True), color=COLOR10[i],
                    linestyle=linestyles[j], label=labels[j])
            j += 1

    ax.legend(loc='upper left', prop={'size': 10})
    fig.tight_layout()
    fig.canvas.set_window_title(f'Fig{fig.number}. {name}')
    return fig, ax


def plot_long_short_single(portfolio, period=None, ls=True, l=True, s=True, name=''):
    fig, ax = plt.subplots()
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

    if period is None: period = portfolio[0].period()
    x = [datetime.strptime(to_date(m), "%Y%m") for m in range(*period)]

    linestyles = ['-', ':', '--']
    labels = ['H-L', 'High', 'Low']
    color = 'k'; alpha=0.8
    j = 0
    if ls:
        ax.plot(x, portfolio[-1].cum_return_series(*period, zero_start=True), color=color, alpha=alpha,
                linestyle=linestyles[j], label=labels[j])
        j += 1
    if l:
        ax.plot(x, portfolio[0].cum_return_series(*period, zero_start=True), color=color, alpha=alpha,
                linestyle=linestyles[j], label=labels[j])
        j += 1
    if s:
        ax.plot(x, portfolio[-2].cum_return_series(*period, zero_start=True), color=color, alpha=alpha,
                linestyle=linestyles[j], label=labels[j])
        j += 1

    ax.legend(loc='upper left', prop={'size': 10})
    fig.tight_layout()
    fig.canvas.set_window_title(f'Fig{fig.number}. {name}')
    return fig, ax


