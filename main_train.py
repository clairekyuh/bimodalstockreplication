import numpy as np
import tensorflow as tf
import time, os
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed

import mlpr as mp
from mlpr.globals import *
from mlpr import Task, ModelOption, Classifier, Reclassifier, IndReporter

# tf.logging.set_verbosity(tf.logging.ERROR)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'  # filter out none (0), info (1), warn (2), error (3) (only for GPU)

# np.random.seed(1)  # fixed random numbers
# tf.set_random_seed(1)

#############################################
#
# Multiple tasks
#
#############################################
# Maximum number of concurrent processes
# Suggestions (for the server spec)
# For annual training, 2 for nominal and 1 for oridinal seems a good number.
# For single training per task, 6~8 are fine.
MAX_PRC = 1

#############################################
# Tasks Setting
#############################################
# Common Parameters
# train period
train_option = [
    to_month(195412),   # train_start_month
    to_month(201701),   # train_end_month
    12 * 20,            # train_size in months
    12 * 3,            # train_frequency. (-) mcap for sample stacking.
    12 * 10             # validation size in months.
]
test_period = mp.default_test_period(train_option)  # [train_start_month+train_size, train_end_month]

# Sample universe
equity_filter = ALL  # ALL, ALL_EXCL_MICRO, ALL_EXCL_NYSE_MICRO, LARGE, SMALL, LARGE_NYSE, SMALL_NYSE
weight_scheme = EW  # EW, VW (currently has no effect)

num_class = 10


def get_tasks():
    """Returns a list of tasks defined below.
    """
    # Task.cleanup()  # delete incomplete tasks before start.

    # default model option
    base_option = dict(
        num_features = 0,  # Input dimension. automatically assigned in Task
        num_class = num_class,  # Output dimension
        num_layer = 5,  # number of hidden layers
        num_neuron = 64,  # number of neurons. Different numbers can be set for each layer using list[
                      # num_layers].
        activation = 'relu',  # 'sigmoid', 'tanh', 'relu' (hidden layer activation function)
        optimizer = 'adam',  # 'adam', 'rmsp', ...
        dropout_rate = 0.,  # dropout rate (0~1)
        l1_norm = 0.0000,  # L1 penalization
        l2_norm = 0.0,  # L2 penalization
        classifier = 'nominal',  # nominal; ordinal (cumulative); ordinal2 (independent). See Classifier.
        # classifier = 'logistic',
        # classifier = 'linear',
        inputnorm = True,  # Input parameter normalization
        batchnorm = False,  # Batch normalization.
    )

    num_neuron = [64]
    dropout_rate = [0]*10
    l1_norm = [0.0]
    # l2_norm = [0.0, 0.00001, 0.0001]
    # inputnorm = [False, True]
    classifier = ['nominal']#, 'ordinal']

    # l1_norm = [None, 30, 10, 5, 1, 0.5, 0.1, 0.01]
    # l2_norm = [0, 0.3, 0.6, 1]
    # base_option = ModelOption(base_option)
    model_option_list, mo_desc = mp.expand(base_option,
                                           # num_neuron = num_neuron,
                                           # dropout_rate=dropout_rate,
                                           # l1_norm=l1_norm,
                                           # l2_norm=l2_norm,
                                           # inputnorm=inputnorm,
                                           # classifier=classifier
                                           )

    feature_set_list = [['nMOM', 'MOM_M'],
                        ['nRET', 'RET_M'],
                        ['MOM', 'SIZE'],
                        ['nMOM', 'MOM_M', 'SIZE'],
                        ['nRET', 'RET_M', 'SIZE'],
                        ]

    # Choose features to test
    feature_index = [3]
    feature_set_list = [feature_set_list[i] for i in feature_index]

    # Queue tasks
    tasks = []
    for feature_set in feature_set_list:
        for model_option, desc in zip(model_option_list, mo_desc):
            features = mp.get_features(feature_set)
            name = desc + '_'.join(f for f in feature_set)
            task = Task().create(train_option, model_option, features, equity_filter, weight_scheme, name)
            tasks.append(task)
            log(f"Queueing task: {len(tasks)}. {task.test_id}: {task.name}...")

    return tasks


def load_tasks(test_ids):
    """Load saved tasks. Use this when you need to retrain tasks.
    """
    tasks = []
    for test_id in test_ids:
        tasks.append(Task(test_id).load())
    return tasks


def load_failed_tasks(test_id0=None, test_id1=None):
    """Load failed tasks with in (test_id0, test_id1). Use this to retrain tasks finished with error.
    """
    test_ids = Task.get_failed_test_ids(test_id0, test_id1)
    return load_tasks(test_ids)


#############################################
# Training
#############################################
def get_sample(tasks):
    """This function loads data once, which are shared by all tasks.
    """
    window_size = 240
    start_month = min(train_option[0], test_period[0]-window_size)
    end_month = train_option[1]

    columns = [CLASS, FRET1M, MCAP, 'ret12']  # data for y and reclassification
    for task in tasks:  # feature data
        columns = mp.union(columns, task.features)

    sample = mp.get_sample(start_month, end_month, columns, equity_filter)

    # Data for reclassification
    [ret, mcap, ret12] = mp.filter_sample(sample, test_period[0], test_period[1], columns=[FRET1M, MCAP, 'ret12'])

    [y_tru, ret1] = mp.filter_sample(sample, test_period[0] - window_size, test_period[1], columns=[CLASS, FRET1M])
#    class_mean, class_std, class_covs = mp.estimate_class_moments_nn(test_period, window_size)
    class_mean, class_std = mp.estimate_class_return_mean_std(ret1, y_tru, num_class, test_period, None, window_size)
    return sample, ret, mcap, ret12, class_mean, class_std


def eval_(task, x, y):
    """Redo evaluation. Useful to add/change evaluation measures.
    """
    try:
        start_timer(test_id=task.test_id)  # timer for individual process
        model = Classifier(task)
        model.load_model()
        model.load_prediction()
        model.evaluate_insample(x, y)
        model.evaluate(y)
        # print(model.eval_tra_mean)
        # print(model.eval_val_mean)
        # print(model.eval_test)
        elapsed_time('Eval complete', task.test_id)
    except Exception as exce:
        print(exce)
        raise


def train_(task, x, y, y2, ret, mcap, class_mean, class_std, ret12):
    """ Child process for individual task training.
        Training/prediction/reclassification are all done (You can predict/reclassify again later).
    """
    # try:
    start_timer(test_id=task.test_id)  # timer for individual process
    print(task)
    task.resetdir()
    model = Classifier(task)
    # model.load_prediction()
    model.train(x, y, y2)
    elapsed_time('Train complete.', task.test_id)

    reclassifier = Reclassifier(model).reclassify(ret, mcap, class_mean, class_std, ret12)
    elapsed_time('Reclassification complete.', task.test_id)

    return model, reclassifier
    # except Exception as exce:
    #     print(exce)
    #     raise


def train(tasks):
    """ Spawn train_().
    """
    sample, ret, mcap, ret12, class_mean, class_std = get_sample(tasks)
    elapsed_time("Sample loaded.")

    # with ProcessPoolExecutor(max_workers=min(len(tasks), MAX_PRC)) as executor:
    #     futures = []
    for task in tasks:
        x, y, y2 = mp.get_model_inputs(features=task.features, sample=sample)
        # futures.append(executor.submit(train_, task, x, y, ret, mcap, class_mean, class_std, ret12))#multiprocessing
        train_(task, x, y, y2, ret, mcap, class_mean, class_std, ret12)  # no multiprocessing
        # futures.append(executor.submit(eval_, task, x, y))  # eval multiprocessing
        #     if len(futures) >= MAX_PRC:  # wait: data are copied when submitted causing an explosion of memory.
        #         while sum([1 for f in futures if f.running()]) >= MAX_PRC: time.sleep(0.1)


#############################################
# Reporting
#############################################
def report(tasks):
    """ Make aggregate reports (EW) for the trained tasks. Add more reports if you want.
    """
    for task in tasks:
        test_period = mp.default_test_period(task.train_option)
        print(RULE2)
        log(f"Test ID: {task.test_id}, Test Period: {to_dates(test_period)}")
        print(RULE2)
        reporter = mp.make_reporter(task.test_id, test_period, EW, make_fig=True, remake=True)
        print(reporter)
        reporter = mp.make_reporter(task.test_id, test_period, VW, make_fig=True, remake=True)
        print(reporter)


#############################################
# main
#############################################
def main_multiple():
    start_timer()
    tasks = get_tasks()  # for new tasks.
    # tasks = load_failed_tasks(11288, 12000)  # to retrain failed tasks.
    # test_ids = list(range(11132,11155+1))
    # tasks = load_tasks(test_ids)  # to retrain specific tasks.

    train(tasks)
    elapsed_time("Train complete.")

    elapsed_time("Generating Reports....")
    report(tasks)

    elapsed_time("All done.")


if __name__ == '__main__':
    main_multiple()  # train multiple tasks.

