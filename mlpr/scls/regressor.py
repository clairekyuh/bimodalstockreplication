import tensorflow.keras
import tensorflow as tf
from tensorflow.keras import regularizers
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K

# import json
# import numpy as np
# import os
from numpy import array

import concurrent.futures
import multiprocessing

from mlpr.globals import *
from mlpr.scls.tools import *


class Regressor:

    def __init__(self, test_id=None):
        self.test_id = test_id
        self.output_dir = get_model_output_dir(test_id) if test_id else None
        os.makedirs(self.output_dir, exist_ok=True)
        self.train_months = []  # list of [start_month, end_month]
        self.train_step: int = 1

        # Output
        self.models = []

    def train(self, model_option, train_period, x, y, w=None, normalize=True):
        self.models = []

        train_months, val_size = convert_train_period2(train_period)  # to [start_month, end_month] pairs
        self.train_months = train_months

        for seq, train_month in enumerate(train_months):
            print("############################################################################")
            print("{} Training model for test_id [{}]: {}/{}".format(logheader(self), self.test_id, seq,
                                                                     len(train_months)))
            print('############################################################################')

            model = simpleRegressor()

            x_tra, y_tra, w_tra, x_val, y_val, w_val = self.__get_train_set(train_month, val_size, x, y, w)

            # train
            model.train(model_option, x_tra, y_tra, w_tra, x_val, y_val, w_val, normalize)
            if self.test_id: model.save(self.output_dir, seq)

            self.models.append(model)

        self.__evaluate()

    def train_multithread(self, model_option, train_period, x, y, w=None, normalize=True, num_worker=None):
        def model_train(model, model_option, x_tra, y_tra, w_tra, x_val, y_val, w_val, normalize, output_dir, seq):
            model.train(model_option, x_tra, y_tra, w_tra, x_val, y_val)
            if output_dir: model.save(output_dir, seq)

        self.models = []

        train_months, val_size = convert_train_period2(train_period)  # to [start_month, end_month] pairs
        self.train_months = train_months

        if not num_worker: num_worker = multiprocessing.cpu_count()
        with concurrent.futures.ThreadPoolExecutor(max_workers=multiprocessing.cpu_count()) as executor:
            future_to_model = []
            for seq, train_month in enumerate(train_months):
                print("############################################################################")
                print("{} Training model for test_id [{}]: {}/{}".format(logheader(self), self.test_id, seq,
                                                                         len(train_months)))
                print('############################################################################')

                model = simpleRegressor()

                x_tra, y_tra, w_tra, x_val, y_val, w_val = self.__get_train_set(train_month, val_size, x, y, w)

                future = executor.submit(model_train, model, model_option, x_tra, y_tra, w_tra, x_val, y_val, w_val,
                                         normalize, self.output_dir, seq)
                future_to_model.append(future)
                self.models.append(model)

            # for future in concurrent.futures.as_completed(future_to_model):
            #     try:
            #         model = future.result()
            #     except Exception as exc:
            #         print('Futures generated an exception: {}'.format(exc))
        self.__evaluate()

    # x: dict. x[m] = feature list of month m
    # test_period: [test_start_month, test_end_month]
    #
    # RETURN
    # class_probs: dict of stocks x classes 2D array. class_probs[m][s,c] = prob(stock s in class c) in month m
    # pre_classes: dict of num_stocks 1D array of predicted classes. pre_classes[m][s] = predicted class of stock s in month m
    # def predict(self, test_period, x, normalize=True, train_step=1, evaluate=False, y=None, save=False):
    def predict(self, test_period, x, normalize=True, train_step=1, save=False):
        if not self.models: raise Exception("ERROR: Cannot predict. The models must be trained or loaded first.")

        if train_step % self.train_step:
            raise Exception("The new step [{}] needs to be a multiple of the current step [{}].".format(train_step,
                                                                                                        self.train_step))
        else:
            train_step1 = int(train_step / self.train_step)

        class_probs = {}
        pre_classes = {}
        test_start_month = test_period[0]

        while test_start_month < test_period[1]:
            seq = self.__latest_train_period_seq(self.train_months, test_start_month)

            if seq < len(self.train_months) - train_step1:
                test_end_month = min(self.train_months[seq + train_step1][1], test_period[1])
            else:
                test_end_month = test_period[1]

            # Predict
            print("{} Predicting... period: {}-{} (total: {}-{}).".format(logheader(self), to_date(test_start_month),
                                                                          to_date(test_end_month),
                                                                          to_date(test_period[0]),
                                                                          to_date(test_period[1])))

            for m in range(test_start_month, test_end_month):
                class_prob, pre_class = self.models[seq].predict(x[m].values, normalize)
                class_probs[m] = class_prob
                pre_classes[m] = pre_class

            # Update test period
            test_start_month = test_end_month

        if save:
            save_prediction_results(self.test_id, test_period, train_step, class_probs, pre_classes)

        return class_probs, pre_classes

    def evaluate(self, test_period, y, class_probs, train_step=1, save=False):
        loss, acc = evaluate_period(test_period, y, class_probs)
        if save:
            save_prediction_evaluation(self.test_id, test_period, train_step, loss, acc)
        return loss, acc

    # If you didn't save during training, you can still save at the end.
    def save(self, test_id):
        if self.test_id: raise Exception('ERROR: test_id [{}] already exists. Cannot save.'.format(self.test_id))

        self.test_id = test_id
        self.output_dir = get_model_output_dir(test_id)
        os.makedirs(self.output_dir, exist_ok=True)

        print('{} Saving model for test_id [{}]...'.format(logheader(self), test_id))
        (model.save(self.output_dir, seq) for seq, model in enumerate(self.models))

    # load data with increment = step: from the last training set with training end month <= test_start_month
    # to the last training set with training_end_month <= end_month
    def load_model(self, test_period=None, train_step=1):
        if not self.test_id: raise Exception('ERROR: Cannot load. test_id is None.')

        # initialize
        self.models = []
        self.train_months = []
        self.train_step = train_step

        # get original train periods
        test_detl = load_test_detl(self.test_id)
        model_option = test_detl['model_option']
        train_period = test_detl['train_period']

        train_months = convert_train_period(train_period)
        if test_period is None: test_period = [train_months[0][0], train_months[-1][1]]  # = train period
        seq = self.__latest_train_period_seq(train_months, test_period[0])
        while seq < len(train_months) and train_months[seq][1] <= test_period[1]:
            model = simpleRegressor()

            print('{} Loading model... {}/{}'.format(logheader(self), seq, len(train_months)))
            model.load_model(self.output_dir, seq)
            self.models.append(model)
            self.train_months.append(train_months[seq])
            seq += train_step

    # Create and return a new Classifier for the given step and test_period.
    # It shallow-copies the models so no memory increase.
    def get(self, test_period=None, train_step=1):
        new_model = Regressor(self.test_id)
        new_model.train_step = train_step

        train_months = self.train_months
        if test_period is None: test_period = [train_months[0][0], train_months[-1][1]]  # = train period
        seq = self.__latest_train_period_seq(train_months, test_period[0])
        while seq < len(train_months) and train_months[seq][1] <= test_period[1]:
            new_model.models.append(self.models[seq])
            new_model.train_months.append(train_months[seq])
            seq += train_step

        return new_model

    def __get_train_set(self, train_month, val_size_in_month, x, y, w=None):
        # get training set
        x_tra = np.concatenate([v for k, v in x.items() if k >= train_month[0] if k < train_month[1]])
        y_tra = np.concatenate([v for k, v in y.items() if k >= train_month[0] if k < train_month[1]])
        w_tra = np.concatenate([v for k, v in w.items() if k >= train_month[0] if k < train_month[1]]) if w else None

        # get validation set
        x_val = None
        y_val = None
        w_val = None
        if val_size_in_month:
            val_start_month = train_month[1] - val_size_in_month
            val_size = sum([v.shape[0] for k, v in x.items() if k >= val_start_month if k < train_month[1]])
            x_val = x_tra[-val_size:, :]
            x_tra = x_tra[:-val_size, :]
            y_val = y_tra[-val_size:]
            y_tra = y_tra[:-val_size]
            if w_tra is not None:
                w_val = w_tra[-val_size:]
                w_tra = w_tra[:-val_size]

        return x_tra, y_tra, w_tra, x_val, y_val, w_val

    # Get the latest train period
    def __latest_train_period_seq(self, train_months, test_start_month):
        seq = -1
        for i, train_month in enumerate(train_months):
            if train_month[1] <= test_start_month:
                seq = i  # training_end_month < test_start_month
            else:
                break
        if seq == -1:  # test start date comes before training end date
            seq = 0
            print("{} Test start date ({}) comes before the end of the first training period ({}-{}).".format(
                warnheader(self), to_date(test_start_month), to_date(train_months[0][0]), to_date(train_months[0][1])))
        return seq

    def __evaluate(self):
        loss_tra = 0
        acc_tra = 0
        loss_val = 0
        acc_val = 0
        num_model = len(self.models)
        for model in self.models:
            loss_tra += model.loss_tra/num_model
            acc_tra += model.acc_tra/num_model
            loss_val += model.loss_val/num_model
            acc_val += model.acc_val/num_model

        if self.test_id: save_train_evaluation(self.test_id, loss_tra, acc_tra, loss_val, acc_val)


class simpleRegressor:
    ###################
    # HEADER
    ###################
    # 'The portfolio class that manages positions and tracks portfolio returns'
    ###################
    # INHERENT VARS
    ###################
    # positions list

    ###################
    # CONSTRUCTOR
    ###################

    def __init__(self):
        self.model = keras.Model()
        self.x_mean = 0
        self.x_std = 0

        self.loss_tra = 0
        self.acc_tra = 0
        self.loss_val = 0
        self.acc_val = 0

        self.graph = 0
        self.session = 0
        self.default_sess = K.get_session()

    def __del__(self):
        if not self.session == self.default_sess:
            self.session.close()
            print('session cloased')

    ###################
    # METHODS
    ###################
    def build_model(self, model_option, x_tra, y_tra, w_tra, x_val, y_val, w_val, normalize):
        num_layer = model_option['num_layer']
        num_neuron = model_option['num_neuron']
        if type(num_neuron) == int or len(num_neuron) == 1: num_neuron = np.ones(num_layer).astype(int) * num_neuron
        activation = model_option['activation']
        optimizer = model_option['optimizer']
        dropout_rate = model_option['dropout_rate']
        l1_norm = model_option['l1_norm']
        num_class = 2

        # model building
        input = Input(shape=(x_tra.shape[1],))
        hidden = input
        for i in range(num_layer):
            hidden = Dense(num_neuron[i], activation=activation, kernel_regularizer=regularizers.l1(l1_norm))(hidden)
            hidden = Dropout(dropout_rate)(hidden)

        output = Dense(1, activation='linear')(hidden)
        model = Model(inputs=input, outputs=output)
        model.compile(loss='mean_squared_error', optimizer=optimizer, metrics=['mse'])

        model.summary()
        self.model = model

        # normalize input
        if normalize:
            self.x_mean = x_tra.mean(axis=0)
            self.x_std = x_tra.std(axis=0)
            x_tra = (x_tra - self.x_mean) / self.x_std
            x_val = (x_val - self.x_mean) / self.x_std if x_val is not None else None

        if w_tra is None:  # give an equal weight
            w_tra = np.ones_like(y_tra)
            w_val = np.ones_like(y_val)

        return x_tra, y_tra, w_tra, x_val, y_val, w_val

    def train(self, model_option, x_tra, y_tra, w_tra=None, x_val=None, y_val=None, w_val=None, normalize=1):

        x_tra, y_tra, w_tra, x_val, y_val, w_val = self.build_model(model_option, x_tra, y_tra, w_tra, x_val, y_val,
                                                                    w_val, normalize)

        sess = tf.Session()  # create a new session
        with sess.as_default():
            self.session = sess
            self.graph = tf.get_default_graph()

            if x_val is not None:
                # early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', min_delta=0.00001, patience=2, verbose=2)
                early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', min_delta=0.00000, patience=2, verbose=2)
                self.model.fit(x_tra, y_tra, validation_data=(x_val, y_val, w_val), epochs=25,
                               batch_size=32, callbacks=[early_stop], verbose=2, sample_weight=w_tra)
                # self.model.fit(x_tra, y_tra, validation_data=(x_val, y_val, w_val), epochs=40,
                #                batch_size=32, verbose=2, sample_weight=w_tra)
            else:
                # early_stop = keras.callbacks.EarlyStopping(monitor='loss', min_delta=0.0001, patience=2, verbose=2)
                early_stop = keras.callbacks.EarlyStopping(monitor='loss', min_delta=0.0000, patience=2, verbose=2)
                self.model.fit(x_tra, y_tra, epochs=25, batch_size=32, callbacks=[early_stop], verbose=2,
                               sample_weight=w_tra)
        # evaluate
        self.loss_tra = self.evaluate(x_tra, y_tra, False)
        self.acc_tra = 0
        self.loss_va = self.evaluate(x_val, y_val, False) if x_val is not None else (0, 0)
        self.acc_val = 0

    def evaluate(self, x, y, normalize=True):
        class_prob, _ = self.predict(x, normalize)
        return evaluate(y, class_prob)

    # class_prob: stocks x classes 2D array. class_prob[s,c] = prob(stock s in class c)
    # pre_class: num_stocks 1D array of predicted classes. pre_class[s] = predicted class of stock s
    def predict(self, x, normalize=True):
        if normalize:
            x = (x - self.x_mean) / self.x_std

        with self.session.as_default():
            with self.graph.as_default():
                pred_value = self.model.predict(x)  # num_stock x num_class
                class_prob = np.concatenate((pred_value, np.ones([pred_value.shape[0], 9])*-99), axis=1)  # num_stock x num_class

        if class_prob.shape[1] == 1:
            class_prob = np.array([class_prob.ravel(), 1-class_prob.ravel()]).T

        pre_class = class_prob.argmax(axis=-1)
        # if class_prob.shape[1] == 1:
        #     pre_class = array(class_prob > .5, dtype=int)
        # else:
        #     pre_class = class_prob.argmax(axis=-1)
        return class_prob, pre_class

    def save(self, fdir, seq=0):
        with self.session.as_default():
            with self.graph.as_default():
                fpath = fdir + 'model_{}'.format(seq)
                # print('{} Saving model to {}'.format(logheader(self), fpath))
                self.model.save(fpath + '.h5')
                pickle.dump(self.__pack(), open(fpath + '.pickle', 'wb'), True)

    def load_model(self, fdir, seq=0):
        fpath = fdir + 'model_{}'.format(seq)
        # print('{} Loading model from {}'.format(logheader(self), fpath))
        self.model = keras.models.load_model(fpath + '.h5')
        self.__pack(pickle.load(open(fpath + '.pickle', 'rb')))

        self.session = K.get_session()
        self.graph = tf.get_default_graph()

    # pack/unpack the model spec for saving/loading
    def __pack(self, model_spec=None):
        if model_spec:  # unpack. Some old results may not have these.
            if 'normalize' in model_spec.keys():
                self.x_mean, self.x_std = model_spec['normalize']
            if 'evaluate_tra' in model_spec.keys():
                self.loss_tra, self.acc_tra = model_spec['evaluate_tra']
            if 'evaluate_val' in model_spec.keys():
                self.loss_val, self.acc_val = model_spec['evaluate_val']
        else:  # pack
            model_spec = {}
            model_spec['normalize'] = [self.x_mean, self.x_std]
            model_spec['evaluate_tra'] = [self.loss_tra, self.acc_tra]
            model_spec['evaluate_val'] = [self.loss_val, self.acc_val]
            return model_spec




def convert_train_period2(train_period):
    train_months = convert_train_period(train_period)

    if len(train_period) == 3:  # [start, end, val_size]
        val_size_in_month = train_period[2]
    elif len(train_period) == 5:  # [start, end, size, freq, val_size]
        val_size_in_month = train_period[4]
    else:
        val_size_in_month = 0
    return train_months, val_size_in_month


def convert_train_period(train_period):
    train_start_month = train_period[0]
    train_end_month = train_period[1]
    if len(train_period) >= 4:
        train_size_in_month = train_period[2]
        train_frequency = train_period[3]
    else:
        train_size_in_month = 0
        train_frequency = 0

    train_months = []
    if train_frequency == 0:
        train_months.append([train_start_month, train_end_month])
    else:
        if train_frequency < 0:  # stack training set
            stack_sample = 1
            train_frequency = -train_frequency
        else:  # fixed training set window size
            stack_sample = 0

        while train_start_month + train_size_in_month < train_end_month:
            train_months.append([train_start_month, train_start_month + train_size_in_month])
            if stack_sample:
                train_size_in_month += train_frequency
            else:
                train_start_month += train_frequency

    return train_months
