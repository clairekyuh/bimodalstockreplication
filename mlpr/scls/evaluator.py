from .taskmanager import *
from numba import jit, njit, prange


########################################################################################################################
#
# Evaluation
#
########################################################################################################################
def crossentropy(y_tru, class_prob):
    if class_prob.shape[1] == 1: # binary classification
        loss = np.mean(-y_tru * np.log(class_prob) - (1 - y_tru) * np.log(1 - class_prob))
    else: # multiclass classification
        prob = np.maximum(class_prob[np.arange(len(class_prob)), y_tru], 1.e-9)  # prevent log(0)
        loss = np.mean(-np.log(prob))
    return loss


def accuracy(y_tru, y_pre):
    return np.mean(y_tru == y_pre)


def mse_mae(y_tru, class_prob):
    """ Mean squared error and mean absolute error.

    mse = sum_i P(C_i=c)*(y_i-C)^2 / N
    mae = sum_i P(c_i=c)*|y_i-C| /  N

    Args:
        y_tru:
        class_prob:

    Returns: mse, mae
    """
    if len(y_tru) == 0: return 0, 0

    if class_prob.shape[1] == 1:  # binary classification
        classes = np.array([[0], [1]])
    else:  # multiclass classification
        num_class = class_prob.shape[1]
        classes = np.reshape(np.arange(num_class), (num_class, 1))  # [0,1, ..., num_cls-1]'

    dy = (y_tru - classes)  # num_cls x N
    mse = np.einsum('ij,ji', class_prob, dy**2) / len(y_tru)  # trace(class_prob*dy2)
    mae = np.einsum('ij,ji', class_prob, np.abs(dy)) / len(y_tru)  # trace(class_prob*dya)

    return mse, mae


def class_metric(y_tru, y_pre, num_class=None, average=True):
    if num_class is None:
        num_class = max(max(y_tru), max(y_pre)) + 1

    precision = np.empty(num_class)
    recall = np.empty(num_class)
    f1 = np.empty(num_class)
    support = np.empty(num_class, dtype=int)
    predicted = np.empty(num_class, dtype=int)

    tp = (y_tru == y_pre) * 1  # true positive
    for i in range(num_class):
        p_tru = np.sum(y_tru == i)  # tp + fn
        p_pre = np.sum(y_pre == i)  # tp + fp
        tp_i = np.sum(tp[y_tru == i])  # tp

        precision[i] = tp_i / p_pre if p_pre else 0
        recall[i] = tp_i / p_tru
        f1[i] = (2 / (1/precision[i] + 1/recall[i]) if tp_i else 0)
        support[i] = p_tru
        predicted[i] = p_pre

    if average:
        precision = np.append(precision, np.average(precision))
        recall = np.append(recall, np.average(recall))
        f1 = np.append(f1, np.average(f1))
        support = np.append(support, np.sum(support))
        predicted = np.append(predicted, np.sum(predicted))

    return precision, recall, f1, support, predicted


def class_mse_mae(y_tru, class_prob, y_pre=None, average=True):
    num_class = class_prob.shape[1]

    mse = np.empty(num_class)
    mae = np.empty(num_class)

    if y_pre is None:
        for i in range(num_class):
            mse[i], mae[i] = mse_mae(y_tru[y_tru == i], class_prob[y_tru == i,:])
    else:
        for i in range(num_class):
            mse[i], mae[i] = mse_mae(y_tru[y_pre == i], class_prob[y_pre == i,:])

    if average:
        mse = np.append(mse, np.average(mse))
        mae = np.append(mae, np.average(mae))

    return mse, mae


# def evaluate_period(y_trus, class_probs, period=None):
#     """ Calculate loss and accuracy of the prediction results during the period. Evaluated once for all data in the
#     period.
#
#     Args:
#         y_trus(dict): True y.
#         class_probs(dict): class probability.
#         period: [start, end]. If none, whole period (y_trus and class_probs must be the same length).
#
#     Returns:
#         loss, accuracy
#     """
#     y_tru = flatten(y_trus, period)
#     class_prob = flatten(class_probs, period)
#     return evaluate(y_tru, class_prob)
#
#
# def evaluate_period_array(y, class_probs, period=None):
#     """ The same as evaluate_period() except evaluation is performed every month and arrays of loss and accuracy
#     are returned.
#
#     Returns:
#         loss(narray), accuracy(narray)
#     """
#     if period is None: period = [min(y.keys()), max(y.keys())+1]
#
#     acc_array = []
#     loss_array = []
#     for m in range(*period):
#         loss_m, acc_m = evaluate(y[m].values, class_probs[m])
#         acc_array.append(acc_m)
#         loss_array.append(loss_m)
#
#     return np.array(loss_array), np.array(acc_array)


class Evaluator:
    def __init__(self, y_tru=None, class_prob=None, period=None, y_pre=None):
        self.metrics: pd.DataFrame = None  # loss, acc, mse, mae
        self.class_metrics: pd.DataFrame = None

        if y_tru is not None:
            self.evaluate(y_tru, class_prob, period, y_pre)

    def __str__(self):
        text = self.metrics.to_string(float_format='{:.3f}'.format)
        text += '\n'
        text += self.class_metrics.to_string(float_format='{:.3f}'.format)
        return text


    def evaluate(self, y_tru, class_prob, period=None, y_pre=None):
        """ Calculate loss and accuracy of the prediction results during the period. Evaluated once for all data in the
        period.

        Args:
            y_trus(dict): True y.
            class_probs(dict): class probability.
            period: [start, end]. If none, whole period (y_trus and class_probs must be the same length).

        Returns:
            loss, accuracy
        """
        if type(y_tru) == dict:
            y_tru = flatten(y_tru, period)
            class_prob = flatten(class_prob, period)

        if y_pre is None:
            y_pre = class_prob.argmax(axis=-1)
        elif type(y_pre) == dict:
            y_pre = flatten(y_pre, period)

        num_class = class_prob.shape[1]
        loss = crossentropy(y_tru, class_prob)
        acc = 100*accuracy(y_tru, y_pre)
        mse, mae = mse_mae(y_tru, class_prob)
        self.metrics = pd.DataFrame.from_dict({'Loss': loss, 'Acc': acc, 'MSE': mse, 'MAE': mae}, orient='index',
                                              columns=['Value'])

        precision, recall, f1, support, predicted = class_metric(y_tru, y_pre, num_class)
        msep, maep = class_mse_mae(y_tru, class_prob, y_pre)   # precision-like mse/mae
        mser, maer = class_mse_mae(y_tru, class_prob)          # recall-like mse/mae

        # add predicted-weighted average at the bottom
        precision = np.append(precision, np.average(precision[:-1], weights=predicted[:-1]))
        recall = np.append(recall, np.average(recall[:-1], weights=predicted[:-1]))
        f1 = np.append(f1, np.average(f1[:-1], weights=predicted[:-1]))
        msep = np.append(msep, np.average(msep[:-1], weights=predicted[:-1]))
        maep = np.append(maep, np.average(maep[:-1], weights=predicted[:-1]))
        mser = np.append(mser, np.average(mser[:-1], weights=predicted[:-1]))
        maer = np.append(maer, np.average(maer[:-1], weights=predicted[:-1]))
        support = np.append(support, support[-1])
        predicted = np.append(predicted, predicted[-1])

        # dy = y_tru-y_pre
        # pre = np.zeros(num_class+1)
        # rec = np.zeros(num_class+1)
        # for i in range(num_class):
        #     dy_i = dy[y_pre==i]
        #     if len(dy_i): pre[i] = np.mean(np.abs(dy_i))
        #     dy_i = dy[y_tru==i]
        #     if len(dy_i): rec[i] = np.mean(np.abs(dy_i))
        # pre[num_class] = np.mean(pre[:-1])
        # rec[num_class] = np.mean(rec[:-1])

        # self.class_metrics = pd.DataFrame(index=[*range(num_class), 'avg', 'wavg'])
        self.class_metrics = pd.DataFrame(index=[*class_names(num_class), 'avg', 'wavg'])
        self.class_metrics['Precision'] = 100*precision
        self.class_metrics['Recall'] = 100*recall
        self.class_metrics['f1-score'] = 100*f1
        self.class_metrics['MSEP'] = msep
        self.class_metrics['MSER'] = mser
        self.class_metrics['MAEP'] = maep
        self.class_metrics['MAER'] = maer
        self.class_metrics['Support'] = support
        self.class_metrics['Predicted'] = predicted
        self.class_metrics['(%)'] = 100 * predicted / len(y_pre)

    def save(self, fpath):
        with open(fpath, 'wb') as fh:
            pickle.dump(self, fh, True)

    @staticmethod
    def load(fpath):
        with open(fpath, 'rb') as fh:
            try:
                eval = pickle.load(fh)
                eval.class_metrics.rename(columns={'msep':'MSEP', 'mser':'MSER', 'maep':'MAEP', 'maer':'MAER'}, inplace=True)
                return eval
            except Exception as excep:
                print(excep)
                return None

    @staticmethod
    def mean(evals):
        metrics_list = []
        class_metrics_list = []
        for _, eval in evals.items():
            metrics_list.append(eval.metrics)
            class_metrics_list.append(eval.class_metrics)

        concat_metrics = pd.concat(metrics_list)
        metrics = concat_metrics.groupby(concat_metrics.index, sort=False).mean()

        concat_class_metrics = pd.concat(class_metrics_list)
        class_metrics = concat_class_metrics.groupby(concat_class_metrics.index, sort=False).mean()
        class_metrics.Support = class_metrics.Support.astype(int)
        class_metrics.Predicted = class_metrics.Predicted.astype(int)

        meval = Evaluator()
        meval.metrics = metrics
        meval.class_metrics = class_metrics

        return meval

