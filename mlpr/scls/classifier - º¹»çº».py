import keras
import tensorflow as tf
from keras import backend as K
from keras import regularizers
from keras.layers import Input, Dense, Dropout, BatchNormalization, Activation
from keras.models import Model
from numpy import array
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import time

from mlpr.globals import *
from .evaluator import *
from .taskmanager import *

from sklearn.linear_model import LogisticRegression, LinearRegression

# NOTE: Classifier running on GPU can generate a memory error (finished with exitcode 0x000005) at the end of the
# program for some versions of Keras/tensorflow. I could not resolve the issue until I updated the software to Keras
# 2.2.4 and tensorflow 1.12. It happens while Model instances are deleted, if there were created on different
# sessions (which is necessary for multithreading).
########################################################################################################################
#
# Globals
#
########################################################################################################################
# Multi-threading can increase performance significantly on both cpu and gpu devices as each model doesn't take up
# much memory.
ENABLE_THREAD_L1 = False  # Level 1 multithreading (within Classifier)
ENABLE_THREAD_L2 = False  # level 2 multithreading (within OrdinalClassifier)
MAX_PRC = 1
VERBOSE = 2

TRAIN_BATCH_SIZE = 1024*8
PREDICT_BATCH_SIZE = 1024*32

# global SESS_CONFIG
SESS_CONFIG = tf.ConfigProto()
SESS_CONFIG.gpu_options.allow_growth = True  # use True to profile gpu memory usage and False for deployment.
# SESS_CONFIG.gpu_options.per_process_gpu_memory_fraction = 1.0
# SESS_CONFIG.log_device_placement = True

#  Two functions below are to make one-line code for "if multithreading ... else ..."
@contextmanager
def multithreading(enable=1, max_worker=None):
    # if max_worker is None: max_worker = 7
    if enable == True:
        with ThreadPoolExecutor(max_workers=max_worker) as executor:
            yield executor
    else:
        yield None


def thread_excep(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as exce:
            print(exce)
            raise
    return wrapper


def thread_exec(func):
    func = thread_excep(func)
    def wrapper(executor, *args, **kwargs):
        if executor:
            return executor.submit(func, *args, **kwargs)
        else:
            return func(*args, **kwargs)
    return wrapper


########################################################################################################################
# Classifier
#
########################################################################################################################
# @profile
def _train(test_id, train_period, test_period, classifier, model_option, x_tra, y_tra, x_val, y_val, x_tes, y2_tra, y2_val, save):
    print(RULE1)
    log(f"Training... period:{to_dates(train_period)}", test_id)
    print(RULE1)
    output_dir = get_model_output_dir(test_id)

    key = train_period[1]  # use train_end_month as key

    # training
    model = classifier(model_option)
    if REGRESSION:
        model.train(x_tra, y2_tra, None, x_val, y2_val, None)
    else:
        model.train(x_tra, y_tra, None, x_val, y_val, None)
    if save: model.save(output_dir, key)

    # in-sample evaluation
    class_prob, _ = model.predict(x_tra)
    eval_tra = Evaluator(y_tra, class_prob)
    if save: eval_tra.save(output_dir + f'eval_tra_{key}.pickle')
    if x_val is not None:
        class_prob, _ = model.predict(x_val)
        eval_val = Evaluator(y_val, class_prob)
        if save: eval_val.save(output_dir + f'eval_val_{key}.pickle')
    else:
        eval_val = None

    # prediction
    class_prob, pre_class = model.predict(x_tes)

    del model
    gc.collect()
    return test_period, class_prob, pre_class, key, eval_tra, eval_val


class Classifier:
    """Classify stocks using a nominal or ordinal classifier.

    Re-train the model at every train frequency during training period.
    It only stores training information and returns prediction results for further use.
    This is to allow single-training/multiple-prediction: e.g., train every year and then predict assuming a different
    interval training (biannual, ...).

    Attributes:
        test_id (int): test_id. needed to save/load results.
        modes: List of models (classifier). size = number of training.

    Methods:
        train(model_option, train_period, x, y, w, save): Train the model. Save the results if save=True.
        predict(test_period, x, train_step, save): Predict and return class probabilities and predicted class. Save
            prediction results if save=True.
        save(): Save the model
        load_model(test_period): load model.
    """

    def __init__(self, Task):
        """
        Args:
            In Task,
            test_id(int): test_id to save/load the models.
            model_option(ModelOption): Model options.
            train_option: [start, end, tra_size, freq, val_size]
        """
        self.test_id = Task.test_id
        self.model_option:ModelOption = Task.model_option
        self.train_option = Task.train_option

        if self.model_option.classifier == 'ordinal':  # cumulative
            self.classifier = OrdinalClassifier
        elif self.model_option.classifier == 'ordinal2':  # independent
            self.classifier = OrdinalClassifier2
        elif self.model_option.classifier == 'nominal':
            self.classifier = NominalClassifier
        elif self.model_option.classifier == 'linear':
            self.classifier = LinearRegressor
        elif self.model_option.classifier == 'logistic':
            self.classifier = LogisticClassifier
        else:
            print('Undefined classifier!')
            raise

        # Output
        # training
        self.models = {}  # classifier of size=number of training. key=train_start_month
        self.evals_tra = {}  # in-sample train set evaluation. same size and key as models.
        self.evals_val = {}  # in-sample validation set evaluation. same size and key as models.
        self.eval_tra_mean = None
        self.eval_val_mean = None

        # test (set only when predict() is called)
        self.test_period = None
        self.train_frequency = None
        self.class_probs = None  # tarray
        self.pre_classes = None  # tarray
        self.tru_classes = None  # tarray. set only when evaluate() is called.
        self.eval_test = None

    # @profile
    def train(self, x: tarray, y: tarray, y2: tarray, save=True):
        """Create 'models' array after training.

        Args:
            x(tarray): Input features. x[m]: (sample, feature) df of month m.
            y(tarray): Output (return class). y[m]: (sample, 1) df of month m.
        """
        training_count = len(list(train_periods(self.train_option)))  # total number of training
        # training_count = 1

        output_dir = get_model_output_dir(self.test_id)
        if not os.path.isdir(output_dir): os.mkdir(output_dir)

        self.test_period = default_test_period(self.train_option)
        val_size = self.train_option[4]
        class_probs = tarray()
        pre_classes = tarray()
        if training_count > 1:
            with ProcessPoolExecutor(max_workers=min([MAX_PRC, training_count])) as executor:
                futures = []
                for train_period, test_period in train_test_periods(self.train_option):
                    x_tra, y_tra, x_val, y_val, x_tes, y2_tra, y2_val = get_train_set(x, y, train_period, val_size, test_period, y2)
                    # x_tra, y_tra, x_val, y_val, x_tes = get_train_set(x, y, train_period, val_size, test_period)
                    # _, y2_tra, _, y2_val, _ = get_train_set(x, y2, train_period, val_size, test_period)
                    futures.append(executor.submit(_train, self.test_id, train_period, test_period, self.classifier,
                                                     self.model_option, x_tra, y_tra, x_val, y_val, x_tes, y2_tra, y2_val, save))
                    if len(futures) >= MAX_PRC:  # wait: data are copied when submitted causing an explosion of memory.
                        while sum([1 for f in futures if f.running()]) >= MAX_PRC: time.sleep(0.1)

                for f in as_completed(futures):
                    test_period, class_prob, pre_class, key, eval_tra, eval_val = f.result()
                    class_probs.append(y.get_midx(test_period), class_prob)
                    pre_classes.append(y.get_midx(test_period), pre_class)
                    self.evals_tra[key] = eval_tra
                    self.evals_val[key] = eval_val
        else: # No multiprocessing
            for train_period, test_period in train_test_periods(self.train_option):
                x_tra, y_tra, x_val, y_val, x_tes, y2_tra, y2_val = get_train_set(x, y, train_period, val_size,
                                                                                  test_period, y2)
                # x_tra, y_tra, x_val, y_val, x_tes = get_train_set(x, y, train_period, val_size, test_period)
                # _, y2_tra, _, y2_val, _ = get_train_set(x, y2, train_period, val_size, test_period)
                test_period, class_prob, pre_class, key, eval_tra, eval_val = \
                    _train(self.test_id, train_period, test_period, self.classifier, self.model_option,
                           x_tra, y_tra, x_val, y_val, x_tes, y2_tra, y2_val, save)

                class_probs.append(y.get_midx(test_period), class_prob)
                pre_classes.append(y.get_midx(test_period), pre_class)
                self.evals_tra[key] = eval_tra
                self.evals_val[key] = eval_val

                # tra_loss = eval_tra.metrics.loc['Loss'].values
                # val_loss = eval_val.metrics.loc['Loss'].values
                # if val_loss > 1.01*tra_loss:
                #     if self.model_option.l1_norm > 0:
                #         self.model_option.l1_norm *= 2
                #     else:
                #         self.model_option.l1_norm = 1.e-5
                # elif val_loss < 0.99*tra_loss:
                #     self.model_option.l1_norm *= 0.5
                # print(self.model_option.l1_norm)

        class_probs.sort()
        pre_classes.sort()
        if REGRESSION:
            # pre_classes = tarray(classify_array_dic(pre_classes.to_dict(), self.model_option.num_class))
            pre_classes = classify_array_dic(pre_classes.to_dict(), self.model_option.num_class)
            class_probs = class_probs.to_dict()
            for k, v in pre_classes.items():
                class_probs[k][np.arange(len(class_probs[k])), v] = 1.0
            pre_classes = tarray(pre_classes)
            class_probs = tarray(class_probs)

        self.eval_tra_mean = Evaluator.mean(self.evals_tra)
        if save: self.eval_tra_mean.save(output_dir + f'eval_tra_mean.pickle')
        if val_size:
            self.eval_val_mean = Evaluator.mean(self.evals_val)
            if save: self.eval_val_mean.save(output_dir + f'eval_val_mean.pickle')

        self.eval_test = Evaluator(y[self.test_period], class_probs.values)

        # save as dict for compatibility.
        self.tru_classes = y.to_dict(period=self.test_period)
        self.class_probs = class_probs.to_dict()
        self.pre_classes = pre_classes.to_dict()

        if save: self.save_prediction()

    def evaluate_insample(self, x, y, save=True):
        """NOT IN USE: Create 'models' array after training.
        # In-sample prediction/evaluation

        Args:
            x(tarray): Input features. x[m]: (sample, feature) df of month m.
            y(tarray, dict): Output (return class). y[m]: (sample, 1) df of month m.
        """
        if not self.models: raise Exception("ERROR: Cannot evaluate. The models must be trained or loaded first.")
        log(f"In-sample Evaluation...", self.test_id)
        if isinstance(x, dict): x = tarray(x)
        if isinstance(y, dict): y = tarray(y)

        @thread_exec
        def __evaluate(train_period):
            x_tra, y_tra, x_val, y_val, _ = get_train_set(x, y, train_period, self.train_option[4])
            key = train_period[1]

            class_prob, _ = self.models[key].predict(x_tra)
            self.evals_tra[key] = Evaluator(y_tra, class_prob)

            if x_val is not None:
                class_prob, _ = self.models[key].predict(x_val)
                self.evals_val[key] = Evaluator(y_val, class_prob)

        with multithreading(ENABLE_THREAD_L1) as executor:
            for train_period in train_periods(self.train_option):
                __evaluate(executor, train_period)

        self.eval_tra_mean = Evaluator.mean(self.evals_tra)
        if self.evals_val:
            self.eval_val_mean = Evaluator.mean(self.evals_val)

        if save: self.save(model=False)

    def predict(self, x, test_period=None, train_frequency=None, save=True):
        """Predict during test_period.

        Predict using the most recently trained model. If no model exists before prediction month, use the first model.
        If test_period is None, period = whole period of x. A different training frequency can be assumed using
        train_frequency: it must be a multiple of the original train frequency (train_option[3]).

        Args:
            x(tarray): x[m] = (sample, features) narray input features of month m
            test_period: [start_month, end_month]. If None, default test period.
            train_frequency: new train frequency. Must be a multiple of original train frequency (train_option[3]).

        Returns:
            class_probs(dict): class_probs[m][s,c] = prob(class of stock s = c) in month m.
                values: (sample, classes) narray.
            pre_classes(dict): pre_classes[m][s] = predicted class of stock s in month m. values: (sample,) narray.
        """
        if not self.models: raise Exception("ERROR: Cannot predict. The models must be trained or loaded first.")
        if isinstance(x, dict): x = tarray(x)

        train_option = self.train_option.copy()
        if train_frequency: train_option[3] = train_frequency
        if test_period is None: test_period = default_test_period(self.train_option)

        class_probs = {}
        pre_classes = {}

        @thread_exec
        def __predict(model, test_sub_period):
            log(f"Predicting... period:{to_dates(test_sub_period)} (total:{to_dates(test_period)}).", self.test_id)

            # x_flat = flatten(x, test_sub_period) # dict to narray
            # class_prob_flat, pre_class_flat = model.predict(x_flat)
            # class_probs.update(unflatten(class_prob_flat, x, test_sub_period))
            # pre_classes.update(unflatten(pre_class_flat, x, test_sub_period))
            x_sub = x[test_sub_period] # dict to narray
            class_prob, pre_class = model.predict(x_sub)
            class_probs.update(x.to_dict(class_prob, test_sub_period))
            pre_classes.update(x.to_dict(pre_class, test_sub_period))

        with multithreading(ENABLE_THREAD_L1) as executor:
            for train_period, test_sub_period in train_test_periods(train_option, test_period):
                __predict(executor, self.models[train_period[1]], test_sub_period)  # train_period[1]: key

        self.test_period = test_period
        self.train_frequency = train_frequency
        # Sort by key (month) just in case (multithreading can mix the order).
        self.class_probs = sort_dict(class_probs)
        self.pre_classes = sort_dict(pre_classes)

        if save: self.save_prediction(eval=False)
        return self.class_probs, self.pre_classes

    def evaluate(self, y_tru, save=True):
        """Out-of-sample evaluation
        """
        if isinstance(y_tru, tarray): y_tru = y_tru.to_dict()
        self.tru_classes = trim(y_tru, self.test_period)
        self.eval_test = Evaluator(self.tru_classes, self.class_probs, self.test_period)
        if save: self.save_prediction(predict=False)
        return self.eval_test

    def save(self, model=True, eval=True):
        """Save the model, eval_tra, eval_val. Prediction results are not saved here.
        """
        output_dir = get_model_output_dir(self.test_id)
        if not os.path.isdir(output_dir): os.mkdir(output_dir)

        if model:  # save models
            log(f'Saving model...', self.test_id)
            for k, model in self.models.items():
                model.save(output_dir, k)

        if eval: # save eval_tra_mean/val
            for k, eval in self.evals_tra.items():
                eval.save(output_dir + f'eval_tra_{k}.pickle')
            if self.eval_tra_mean is not None:
                self.eval_tra_mean.save(output_dir + f'eval_tra_mean.pickle')

            for k, eval in self.evals_val.items():
                eval.save(output_dir + f'eval_val_{k}.pickle')
            if self.eval_val_mean is not None:
                self.eval_val_mean.save(output_dir + f'eval_val_mean.pickle')

    def save_prediction(self, predict=True, eval=True):
        """save prediction, eval_test.
        """
        test_output_dir = get_test_output_dir(self.test_id, self.test_period, self.train_frequency)
        if not os.path.isdir(test_output_dir): os.mkdir(test_output_dir)

        if predict:
            test_rslt = {}
            test_rslt['class_probs'] = self.class_probs
            test_rslt['pre_classes'] = self.pre_classes
            test_rslt['tru_classes'] = self.tru_classes

            with open(test_output_dir+'prediction.pickle', 'wb') as fh:
                pickle.dump(test_rslt, fh, True)

        if eval:
            self.eval_test.save(test_output_dir + f'eval_test.pickle')

    def load_model(self):
        """Load a model with id = test_id.
        """
        # initialize
        self.models = {}

        output_dir = get_model_output_dir(self.test_id)
        log(f'Loading model from {output_dir}...', self.test_id)

        with multithreading(ENABLE_THREAD_L1) as executor:
            for [_, k] in train_periods(self.train_option):
                self.models[k] = self.classifier(self.model_option)
                if executor:
                    executor.submit(self.models[k].load_model, output_dir, k)
                else:
                    self.models[k].load_model(output_dir, k)
        return self

    def load_eval(self):
        """Load a model with id = test_id.
        """
        # initialize
        self.evals_tra = {}
        self.evals_val = {}

        output_dir = get_model_output_dir(self.test_id)
        log(f'Loading eval from {output_dir}...', self.test_id)

        for [_, k] in train_periods(self.train_option):
            self.evals_tra[k] = Evaluator.load(output_dir+f'eval_tra_{k}.pickle')
            if self.train_option[4]:  # val_size > 0
                self.evals_val[k] = Evaluator.load(output_dir+f'eval_val_{k}.pickle')
            else:
                self.evals_val[k] = self.evals_tra[k]

        self.eval_tra_mean = Evaluator.load(output_dir+f'eval_tra_mean.pickle')
        if self.train_option[4]:  # val_size > 0
            self.eval_val_mean = Evaluator.load(output_dir+f'eval_val_mean.pickle')
        else:
            self.eval_val_mean = self.eval_tra_mean

    def load_prediction(self, test_period=None, train_frequency=None):
        if test_period is None:
            test_period = default_test_period(self.train_option)

        self.test_period = test_period
        self.train_frequency = train_frequency
        test_output_dir = get_test_output_dir(self.test_id, self.test_period, self.train_frequency)
        log(f'Loading prediction from {test_output_dir}...', self.test_id)
        # print(f'{logheader(self)} Loading prediction (id:{self.test_id}) from {test_output_dir}...')

        try:
            with open(test_output_dir + 'prediction.pickle', 'rb') as fh:
                pred_rslt = pickle.load(fh)
                self.class_probs = pred_rslt['class_probs']
                self.pre_classes = pred_rslt['pre_classes']
                self.tru_classes = pred_rslt['tru_classes']
        except:
            raise

        self.eval_test = Evaluator.load(test_output_dir + f'eval_test.pickle')
        return self.class_probs, self.pre_classes


########################################################################################################################
# LogisticClassifier
#
########################################################################################################################
class LogisticClassifier:
    def __init__(self, model_option:ModelOption):
        self.x_mean = None
        self.x_std = None

        # Private
        self.model_option = model_option
        self.model = None

    def __build_model(self):
        C = self.model_option.l1_norm
        rho = self.model_option.l2_norm

        if C is None:
            return LogisticRegression(penalty='none')
        else:
            return LogisticRegression(penalty='elasticnet', C=C, l1_ratio=rho, solver='saga')

    # @profile
    def train(self, x_tra, y_tra, w_tra=None, x_val=None, y_val=None, w_val=None):
        # Normalize input
        if self.model_option.inputnorm:
            self.x_mean = x_tra.mean(axis=0)
            self.x_std = x_tra.std(axis=0)
            x_tra = (x_tra - self.x_mean) / self.x_std
            x_val = (x_val - self.x_mean) / self.x_std if x_val is not None else None

        self.model = self.__build_model()

        self.model.fit(x_tra, y_tra)


    def predict(self, x):
        """Normalize and predict.
        """
        if self.x_mean is not None:
            x = (x - self.x_mean) / self.x_std
        return self.predict_(x)

    def predict_(self, x):
        class_prob = self.model.predict_proba(x)
        pre_class = class_prob.argmax(axis=-1)

        return class_prob, pre_class

    def save(self, fdir, k=0):
        pass

    def load_model(self, fdir, k=0):
        pass

    def __pack(self, model_spec=None):
        pass


########################################################################################################################
# LinearRegressor
#
########################################################################################################################
class LinearRegressor:
    def __init__(self, model_option:ModelOption):
        self.x_mean = None
        self.x_std = None

        # Private
        self.model_option = model_option
        self.model = None


    def __build_model(self):
        return LinearRegression()


    def train(self, x_tra, y_tra, w_tra=None, x_val=None, y_val=None, w_val=None):
        if self.model_option.inputnorm:
            self.x_mean = x_tra.mean(axis=0)
            self.x_std = x_tra.std(axis=0)
            x_tra = (x_tra - self.x_mean) / self.x_std
            x_val = (x_val - self.x_mean) / self.x_std if x_val is not None else None

        self.model = self.__build_model()

        self.model.fit(x_tra, y_tra)


    def predict(self, x):
        if self.x_mean is not None:
            x = (x - self.x_mean) / self.x_std
        return self.predict_(x)

    def predict_(self, x):
        # class_prob = np.ones([x.shape[0], self.model_option.num_class])/self.model_option.num_class
        class_prob = np.zeros([x.shape[0], self.model_option.num_class])
        pre_class = self.model.predict(x)  # return

        return class_prob, pre_class

    def save(self, fdir, k=0):
        pass

    def load_model(self, fdir, k=0):
        pass

    def __pack(self, model_spec=None):
        pass


########################################################################################################################
# NominalClassifier
#
########################################################################################################################
def categorical_mse(y_tru, class_prob):
    num_class = int(class_prob.get_shape()[-1])
    y_tru = K.flatten(y_tru)
    class_prob = tf.reshape(class_prob, [-1, num_class])
    loss = K.sum([K.mean(((y_tru - j) ** 2) * class_prob[:, j]) for j in range(num_class)])
    return loss


def categorical_mae(y_tru, class_prob):
    num_class = int(class_prob.get_shape()[-1])
    y_tru = K.flatten(y_tru)
    class_prob = tf.reshape(class_prob, [-1, num_class])
    loss = K.sum([K.mean(K.abs(y_tru - j) * class_prob[:, j]) for j in range(num_class)])
    return loss


def combine_mae_crossentropy(alpha):
    def custom_loss(y_tru, class_prob):
        return alpha * categorical_mae(y_tru,class_prob) + (1-alpha)*K.sparse_categorical_crossentropy(y_tru, class_prob)
    return custom_loss


def combine_mse_crossentropy(alpha):
    def custom_loss(y_tru, class_prob):
        return alpha * categorical_mse(y_tru,class_prob) + (1-alpha)*K.sparse_categorical_crossentropy(y_tru,
                                                                                                       class_prob)
    return custom_loss


class NominalClassifier:
    """Nominal classification

    Attributes:
        model: Keras model.
        x_mean/x_std: mean/std of train set x. Used for validation/test set input normalization.

        yh_tra, yh_val(narray): (sample,) predicted y of train/valid set.
        loss_tra, loss_val(float): loss in train/valid set.
        acc_tra, acc_val(float): accuracy of train/valid set.

    Methods:
        train(model_option, x_tra, y_tra, w_tra, x_val, y_val, w_val): train the model
        predict(x): predict output
        save(fdir, seq): save the current model tp fdir.
        load_model(fdir, seq): load a model from fdir.
    """
    def __init__(self, model_option:ModelOption):
        """
        Args:
            model_option(dict): Model options.
        """
        self.x_mean = None
        self.x_std = None

        # in-sample evaluation metrics
        # self.yh_tra = 0
        # self.loss_tra = 0
        # self.acc_tra = 0
        #
        # self.yh_val = 0
        # self.loss_val = 0
        # self.acc_val = 0

        # Private
        self.model_option = model_option
        self.model = None
        self.graph: tf.Graph = tf.Graph()
        self.sess = tf.Session(graph=self.graph, config=SESS_CONFIG)

    def __del__(self):
        self.sess.close()

    def __build_model(self):
        """ Build NN model.

        Args:
            model_option: dic of model options.
            input_dim: number of input features (col size of x)
        """
        num_features = self.model_option.num_features
        num_class = self.model_option.num_class
        num_layer = self.model_option.num_layer
        num_neuron = self.model_option.num_neuron
        if type(num_neuron) == int or len(num_neuron) == 1: num_neuron = np.ones(num_layer).astype(int) * num_neuron
        activation = self.model_option.activation
        optimizer = self.model_option.optimizer
        dropout_rate = self.model_option.dropout_rate
        l1_norm = self.model_option.l1_norm
        l2_norm = self.model_option.l2_norm
        batchnorm = self.model_option.batchnorm

        # model building
        input = Input(shape=(num_features,))
        hidden = input
        for i in range(num_layer):
            hidden = Dense(num_neuron[i], kernel_regularizer=regularizers.l1_l2(l1_norm, l2_norm))(hidden)
            if batchnorm: hidden = BatchNormalization()(hidden)
            hidden = Activation(activation)(hidden)
            hidden = Dropout(dropout_rate)(hidden)

        if num_class > 2:
            if REGRESSION:
                hidden = Dense(1)(hidden)
                if batchnorm: hidden = BatchNormalization()(hidden)
                output = Activation('linear')(hidden)
                model = Model(inputs=input, outputs=output)
                model.compile(loss='mean_squared_error', optimizer=optimizer)
            else:
                hidden = Dense(num_class)(hidden)
                if batchnorm: hidden = BatchNormalization()(hidden)
                output = Activation('softmax')(hidden)
                model = Model(inputs=input, outputs=output)
                model.compile(loss='sparse_categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

            # model.compile(loss=combine_mse_crossentropy(0.8), optimizer=optimizer, metrics=[
            #     'sparse_categorical_crossentropy','accuracy'])
        else:
            hidden = Dense(num_class)(hidden)
            if batchnorm: hidden = BatchNormalization()(hidden)
            output = Activation('sigmoid')(hidden)
            model = Model(inputs=input, outputs=output)
            model.compile(loss='binary_crossentropy', optimizer=optimizer, metrics=['accuracy'])
        # model.summary()

        return model

    # @profile
    def train(self, x_tra, y_tra, w_tra=None, x_val=None, y_val=None, w_val=None):
        """Train model.

        After train, "model" is created.
        In-sample prediction/evaluation is run at the end.

        Args:
            x_tra(narray): (sample, features) train input features
            y_tra(narray): (sample,) train output
            w_tra(narray): (sample,) train sample weights
            x_val(narray): valid input features.
            y_val(narray): valid output
            w_val(narray): valid sample weights
        """
        # self.__del__()  # close existing session

        # Normalize input
        if self.model_option.inputnorm:
            self.x_mean = x_tra.mean(axis=0)
            self.x_std = x_tra.std(axis=0)
            x_tra = (x_tra - self.x_mean) / self.x_std
            x_val = (x_val - self.x_mean) / self.x_std if x_val is not None else None

        with self.graph.as_default(), self.sess.as_default():
            self.model = self.__build_model()

            # class_weight = {0:0.5, 1:1, 2:1, 3:1, 4:1, 5:1, 6:1, 7:1, 8:1, 9:0.5}
            if x_val is not None:  # Use early stopping if validation set exists.
                early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', min_delta=0.0, patience=4, verbose=2)
                self.model.fit(x_tra, y_tra, validation_data=(x_val, y_val, w_val), epochs=200,
                               batch_size=TRAIN_BATCH_SIZE, callbacks=[early_stop], verbose=VERBOSE)
                               # class_weight=class_weight)
            else:
                self.model.fit(x_tra, y_tra, epochs=25, batch_size=TRAIN_BATCH_SIZE, verbose=2)

            # # In-sample prediction/evaluation
            # class_prob, self.yh_tra = self.predict_(x_tra)
            # self.loss_tra, self.acc_tra = evaluate(y_tra, class_prob)
            # if x_val is not None:
            #     class_prob, self.yh_val = self.predict_(x_val)
            #     self.loss_val, self.acc_val = evaluate(y_val, class_prob)
            # elapsed_time(f"eval1 {self.loss_tra} {self.acc_tra}")
            # # loss, acc = self.model.evaluate(x_tra, y_tra, batch_size=PREDICT_BATCH_SIZE, verbose=0)
            # # elapsed_time(f"eval2 {loss} {acc}")

    def predict(self, x):
        """Normalize and predict.
        """
        if self.x_mean is not None:
            x = (x - self.x_mean) / self.x_std
        return self.predict_(x)

    def predict_(self, x):
        """ Predict without normalization. x is assumed to be normalized beforehand.

        Return:
            class_prob: (stocks, classes) array. class_prob[s,c] = prob(stock s in class c)
            pre_class: (stocks,) array of predicted classes. pre_class[s] = predicted class of stock s
        """
        if REGRESSION:
            with self.graph.as_default(), self.sess.as_default():
                pre_class = self.model.predict(x)  # return
            pre_class = np.squeeze(pre_class)
            class_prob = np.zeros([x.shape[0], self.model_option.num_class])
        else:
            with self.graph.as_default(), self.sess.as_default():
                class_prob = self.model.predict(x, batch_size=PREDICT_BATCH_SIZE)

            if class_prob.shape[1] == 1: # binary classification (1) => two-class (1, 0) classification
                class_prob = np.array([class_prob.ravel(), 1-class_prob.ravel()]).T
            pre_class = class_prob.argmax(axis=-1)

        return class_prob, pre_class

    def save(self, fdir, k=0):
        """ Save the class to fdir/model_k.h5.
        """
        # print('{} Saving model to {}'.format(logheader(self), fpath))
        fpath = fdir + f'model_{k}'
        pickle.dump(self.__pack(), open(fpath + '.pickle', 'wb'), True)
        with self.graph.as_default(), self.sess.as_default():
            self.model.save(fpath + '.h5')

    def load_model(self, fdir, k=0):
        """ Load the class from fdir/model_k.h5.
        """
        # print('{} Loading model from {}'.format(logheader(self), fpath))
        fpath = fdir + f'model_{k}'
        self.__pack(pickle.load(open(fpath + '.pickle', 'rb')))
        with self.graph.as_default(), self.sess.as_default():
            self.model = keras.models.load_model(fpath + '.h5')

    def __pack(self, model_spec=None):
        """ pack/unpack the model spec for saving/loading
        """
        if model_spec is None:  # pack
            model_spec = {}
            model_spec['normalize'] = [self.x_mean, self.x_std]
            # model_spec['evaluate'] = [self.yh_tra, self.loss_tra, self.acc_tra, self.yh_val, self.loss_val,
            # self.acc_val]
            return model_spec

        # unpack. Some old results may not have these.
        for k, v in model_spec.items():
            if k == 'normalize':
                self.x_mean, self.x_std = v
            # if k == 'evaluate':
            #     self.yh_tra, self.loss_tra, self.acc_tra, self.yh_val, self.loss_val, self.acc_val = v


########################################################################################################################
# OrdinalClassifier
#
########################################################################################################################
class OrdinalClassifier:
    """ Ordinal classification (Cumulative classification based).

    1. Run (num_class-1) cumulative binary classification.
       => P(y <= 0), ..., P(y <= 9)
    2. Convert CDF to PDF
       => P(y = c) = P(y <= c) - P(y <= c-1). P = 0 is possible.
    2: num_class independent binary classification based.
     P(y = 0), ..., P(y = 9) => normalized so that sum(P) = 1.

    Methods:
        train(model_option, x_tra, y_tra, w_tra, x_val, y_val, w_val): train the model
        predict(x): predict output
        save(fdir, seq): save the current model tp fdir.
        load_model(fdir, seq): load a model from fdir.
    """
    num_diff = 1  # class number - model number (num_class-1 binary models)

    def __init__(self, model_option:ModelOption):
        """
        Args:
            model_option(ModelOption): Model options. See globals.py for details.
        """
        self.x_mean = None # input normlaization mean
        self.x_std = None # input normalization std

        # # evaluation results
        # self.yh_tra = 0
        # self.loss_tra = 0
        # self.acc_tra = 0
        #
        # self.yh_val = 0
        # self.loss_val = 0
        # self.acc_val = 0

        # Private
        self.model_option = model_option
        self.graph = {}
        self.sess = {}

        self.models = {} # (num_class-1) NN models.
        self.num_model = self.model_option.num_class-self.num_diff
        for cls in range(self.num_model):
            self.graph[cls] = tf.Graph()
            self.sess[cls] = tf.Session(graph=self.graph[cls], config=SESS_CONFIG)

    def __del__(self):
        for sess in self.sess.values():
            sess.close()

    def __build_model(self):
        num_features = self.model_option.num_features
        num_layer = self.model_option.num_layer
        num_neuron = self.model_option.num_neuron
        if type(num_neuron) == int or len(num_neuron) == 1: num_neuron = np.ones(num_layer).astype(int) * num_neuron
        activation = self.model_option.activation
        optimizer = self.model_option.optimizer
        dropout_rate = self.model_option.dropout_rate
        l1_norm = self.model_option.l1_norm
        l2_norm = self.model_option.l2_norm
        batchnorm = self.model_option.batchnorm

        # model building
        input = Input(shape=(num_features,))
        hidden = input
        for i in range(num_layer):
            hidden = Dense(num_neuron[i], kernel_regularizer=regularizers.l1_l2(l1_norm, l2_norm))(hidden)
            if batchnorm: hidden = BatchNormalization()(hidden)
            hidden = Activation(activation)(hidden)
            hidden = Dropout(dropout_rate)(hidden)

        hidden = Dense(1)(hidden)
        if batchnorm: hidden = BatchNormalization()(hidden)
        output = Activation('sigmoid')(hidden)
        model = Model(inputs=input, outputs=output)
        model.compile(loss='binary_crossentropy', optimizer=optimizer, metrics=['accuracy'])
        # model.summary()

        return model

    def __relabel__(self, cls, y_tra, y_val):
        """Create binary labels.
        """
        print(f'Binary classification for classes <= {cls}')
        y_tra1 = array(y_tra <= cls, dtype=int)
        y_val1 = array(y_val <= cls, dtype=int) if y_val is not None else None
        return y_tra1, y_val1

    # @profile
    def train(self, x_tra, y_tra, w_tra=None, x_val=None, y_val=None, w_val=None):
        """Train binary classification models.

        After train, "models" is created.
        In-sample prediction/evaluation is run at the end.

            x_tra(narray): (sample, features) train input features
            y_tra(narray): (sample,) train output
            w_tra(narray): (sample,) train sample weights
            x_val(narray): valid input features.
            y_val(narray): valid output
            w_val(narray): valid sample weights
        """
        # Normalize input
        if self.model_option.inputnorm:
            self.x_mean = x_tra.mean(axis=0)
            self.x_std = x_tra.std(axis=0)
            x_tra = (x_tra - self.x_mean) / self.x_std
            x_val = (x_val - self.x_mean) / self.x_std if x_val is not None else None
        if w_tra is not None:
            log(f"WARNING! Sample weight is not supported in OrdinalClassifier.")

        @thread_exec
        def _binary_classifier(cls, x_tra, y_tra, w_tra=None, x_val=None, y_val=None, w_val=None):
            y_tra1, y_val1 = self.__relabel__(cls, y_tra, y_val)

            # training
            # if cls == 0 | cls == 9:
            #     class_weight = {0: 2, 1: 1}  # to balance data
            # else:
            #     class_weight = {0: 1, 1: 1}  # to balance data
            #
            # if self.num_diff == 1 & cls == 8:
            #     class_weight = {0: 1, 1: 2}  # to balance data
            class_weight = {0: 1, 1: 1}  # to balance data
            with self.graph[cls].as_default(), self.sess[cls].as_default():
                self.models[cls] = self.__build_model()

                if x_val is not None:
                    early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', min_delta=0.0, patience=5, verbose=2)
                    self.models[cls].fit(x_tra, y_tra1, validation_data=(x_val, y_val1, w_val), epochs=100,
                                         batch_size=TRAIN_BATCH_SIZE, callbacks=[early_stop], verbose=VERBOSE,
                                         class_weight=class_weight)
                else:
                    self.models[cls].fit(x_tra, y_tra1, epochs=25, batch_size=TRAIN_BATCH_SIZE, verbose=2,
                                         class_weight=class_weight)

        with multithreading(ENABLE_THREAD_L2, self.num_model) as executor:
            for cls in range(self.num_model):
                _binary_classifier(executor, cls, x_tra, y_tra, w_tra, x_val, y_val, w_val)

    def predict(self, x):
        """Normalize and predict.
        """
        if self.x_mean is not None:
            x = (x - self.x_mean) / self.x_std
        return self.predict_(x)

    def predict_(self, x):
        """ Predict without normalization. x is assumed to be normalized beforehand.

        Return:
            class_prob: (stocks, classes) array. class_prob[s,c] = prob(stock s in class c)
            pre_class: (stocks,) array of predicted classes. pre_class[s] = predicted class of stock s
        """
        class_prob = np.ones([x.shape[0], self.model_option.num_class])

        @thread_exec
        def __predict(cls, model):
            with self.graph[cls].as_default(), self.sess[cls].as_default():
                prob = model.predict(x, batch_size=PREDICT_BATCH_SIZE)
                class_prob[:, cls] = np.ravel(prob) # P(y<=c) in OrdinalClassifier; P(y=c) in OrdinalClassifier2

        with multithreading(ENABLE_THREAD_L2, self.num_model) as executor:
            for cls, model in self.models.items(): __predict(executor, cls, model)

        # for cls, model in self.models.items():
        #     with self.graph[cls].as_default(), self.sess[cls].as_default():
        #         prob = model.predict(x, batch_size=PREDICT_BATCH_SIZE)
        # class_prob[:, cls] = np.ravel(prob) # P(y<=c) in OrdinalClassifier; P(y=c) in OrdinalClassifier2
        class_prob = self.__predict_postprocessing__(class_prob)
        pre_class = class_prob.argmax(axis=-1)

        return class_prob, pre_class

    def __predict_postprocessing__(self, class_prob):
        """P(y=c) = P(y<=c)-P(y<=c-1)
        """
        class_prob[:, 1:] -= class_prob[:, :-1]
        class_prob[class_prob<=0] = 1.e-10  # set negatives to 0
        # negidx = class_prob < 0
        # if np.any(class_prob[negidx]):
        #     class_prob[negidx] = 1.e-10  # set negatives to 0
        #     class_prob = class_prob / class_prob.sum(axis=-1)[:, None]  # normalize
        return class_prob / class_prob.sum(axis=-1)[:, None]  # normalize

    def save(self, fdir, k=0):
        """ Save the class to fdir/model_seq.h5.
        """
        fpath = fdir + f'model_{k}'

        pickle.dump(self.__pack(), open(fpath + '.pickle', 'wb'), True)

        for cls, model in self.models.items():
            with self.graph[cls].as_default(), self.sess[cls].as_default():
                model.save(fpath + f'_{cls}.h5')

    def load_model(self, fdir, k=0):
        """ Load the class from fdir/model_seq.h5.
        """
        fpath = fdir + f'model_{k}'

        self.__pack(pickle.load(open(fpath + '.pickle', 'rb')))

        @thread_exec  # double-threading doesn't seem to help...
        def __load_keras_model(cls):
            # print('{} Loading models from {}'.format(logheader(self), fpath))
            with self.graph[cls].as_default(), self.sess[cls].as_default():
                self.models[cls] = keras.models.load_model(fpath + f'_{cls}.h5')

        with multithreading(ENABLE_THREAD_L2, self.num_model) as executor:
            for cls in range(self.num_model): __load_keras_model(executor, cls)

        # if ENABLE_THREAD_L2:
        #     with concurrent.futures.ThreadPoolExecutor() as executor:
        #         for cls in range(self.num_model): executor.submit(__load_keras_model, cls)
        # else:
        #     for cls in range(self.num_model): __load_keras_model(cls)

    ########################################
    # PRIVATE
    ########################################
    def __pack(self, model_spec=None):
        """ pack/unpack the model spec for saving/loading
        """
        if model_spec is None:  # pack
            model_spec = {}
            model_spec['normalize'] = [self.x_mean, self.x_std]
            # model_spec['evaluate'] = [self.yh_tra, self.loss_tra, self.acc_tra, self.yh_val, self.loss_val, self.acc_val]
            return model_spec

        # unpack. Some old results may not have these.
        for k, v in model_spec.items():
            if k == 'normalize':
                self.x_mean, self.x_std = v
            # if k == 'evaluate':
            #     self.yh_tra, self.loss_tra, self.acc_tra, self.yh_val, self.loss_val, self.acc_val = v


########################################################################################################################
# OrdinalClassifier2

########################################################################################################################
class OrdinalClassifier2(OrdinalClassifier):
    """ Ordinal classification (independent classification based).

    1: Run num_class independent binary classification.
      => P(y = 0), ..., P(y = 9)
    2. Normalize so that sum(P) = 1.
    """
    def __init__(self, model_option:ModelOption):
        self.num_diff = 0
        super().__init__(model_option)

    def __predict_postprocessing__(self, class_prob):
        class_prob[class_prob <= 0] = 1.e-10  # set negatives to 0
        return class_prob / class_prob.sum(axis=-1)[:, None]  # normalize

    def __relabel__(self, cls, y_tra, y_val):
        """Create binary labels.
        """
        print(f'Binary classification for class = {cls}')
        y_tra1 = array(y_tra == cls, dtype=int)
        y_val1 = array(y_val == cls, dtype=int) if y_val is not None else None

        return y_tra1, y_val1


########################################################################################################################
#
# Building blocks
#
########################################################################################################################
from sklearn.model_selection import train_test_split
def get_train_set(x, y, train_period, val_size=None, test_period=None, y2=None):
    """get training set."""

    x_tra = x[train_period]
    y_tra = y[train_period]
    if y2 is not None:
        y2_tra = y2[train_period]
        y_tra = np.concatenate([[y_tra], [y2_tra]]).T

    if val_size:
        x_tra, x_val, y_tra, y_val = train_test_split(
            x_tra, y_tra, test_size = max(val_size/(train_period[1]-train_period[0]), 0.3))
    else:
        x_val = None
        y_val = None

    x_tes = x[test_period] if test_period is not None else None

    if y2 is not None:
        if val_size:
            return x_tra, y_tra[:,0].astype(int), x_val, y_val[:,0].astype(int), x_tes, y_tra[:,1], y_val[:,1]
        else:
            return x_tra, y_tra[:, 0].astype(int), None, None, x_tes, None, None
    else:
        return x_tra, y_tra, x_val, y_val, x_tes

# def get_train_set(x, y, train_period, val_size=None, test_period=None):
#     """get training set."""
#
#     if val_size:
#         val_size = int(max(val_size, (train_period[1] - train_period[0])*0.3))
#         valid_period = [train_period[1] - val_size, train_period[1]]
#         train_period = [train_period[0], valid_period[0]]
#         x_val = x[valid_period]
#         y_val = y[valid_period]
#     else:
#         x_val = None
#         y_val = None
#
#     x_tra = x[train_period]
#     y_tra = y[train_period]
#     x_tes = x[test_period] if test_period is not None else None
#
#     return x_tra, y_tra, x_val, y_val, x_tes

