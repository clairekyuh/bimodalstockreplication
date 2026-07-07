import json
import shutil, time
import atexit

from mlpr.globals import *
from .tools import *

########################################################################################################################
#
# Globals
#
########################################################################################################################
test_list_path = OUTPUT_DIR + 'test_list.json'

# Neural network specification. For details, refer to Keras Model documentation.
class ModelOption(Struct):
    def __init__(self, attr:dict=None):
        self.num_features = 0  # Input dimension. automatically assigned in Task
        self.num_class = 10  # Output dimension
        self.num_layer = 5  # number of hidden layers
        self.num_neuron = 64  # number of neurons. Different numbers can be set for each layer using list[num_layers].
        self.activation = 'relu'  # 'sigmoid', 'tanh', 'relu' (hidden layer activation function)
        self.optimizer = 'adam'  # 'adam', 'rmsp', ...
        self.dropout_rate = 0  # dropout rate (0~1)
        self.l1_norm = 0.0  # L1 penalization
        self.l2_norm = 0.0  # L2 penalization
        self.classifier = 'nominal'  # nominal; ordinal (cumulative); ordinal2 (independent). See Classifier.
        self.inputnorm = True  # Input parameter normalization
        self.batchnorm = False  # Batch normalization.

        super().__init__(attr)


def duplicate(base_list, n):
    if not isinstance(base_list, list): base_list = [base_list]
    expanded_list = []
    for i in range(n):
        for item in base_list:
            expanded_list.append(item.copy())

    return expanded_list


def expand(base_option, **kwargs):
    if isinstance(base_option, list):
        model_options = base_option
    elif isinstance(base_option, dict):
        model_options = [ModelOption(base_option)]
    else:
        model_options = [base_option]
    desc = ['']*len(model_options)
    for k, vals in kwargs.items():
        num_option = len(model_options)
        model_options = duplicate(model_options, len(vals))
        desc *= len(vals)
        for i, val in enumerate(vals):
            for j in range(num_option):
                model_options[num_option*i+j][k] = val
                desc[num_option*i+j] += f'{k}:{val},'

    return model_options, desc

########################################################################################################################
#
# Task
#
########################################################################################################################
class Task:
    """
    This is not thread-safe.
    """
    def __init__(self, test_id=None):
        """
        Args:
            test_id: None to create new, existing id to load or overwrite.
        """
        self.test_id = test_id
        self.name = None

        self.test_detl = {}
        self.train_option = None
        self.model_option: ModelOption = None
        self.features = None
        self.equity_filter = None
        self.weight_scheme = None

        # atexit.register(self.__del)

    def __del(self):
        """Delete incomplete ('model' folder not created) tasks at exit.

        This is somewhat unstable and currently disabled: If you want to create a task in a main process and execute
        the task in a child process, the task could be deleted in the main process before it is executed.
        To delete incomplete task, use cleanup() at the end of a process instead.
        """
        if self.test_id and not os.path.exists(get_model_output_dir(self.test_id)):
            test_list = self.__load_test_list()
            test_list.pop(self.test_id, None)
            shutil.rmtree(get_output_dir(self.test_id), ignore_errors=True)
            self.__save_test_list(test_list)

    def __setitem(self):
        for k in self.test_detl:
            self.__dict__[k] = self.test_detl[k]
        self.model_option = ModelOption(self.model_option)

    def __getitem__(self, item):
        return self.test_detl[item]

    def create(self, train_option, model_option, features, equity_filter=ALL, weight_scheme=EW, name=None):
        model_option = model_option.copy()
        model_option.num_features = len(features)
        test_detl = {'name': name,
                     'train_option': train_option,
                     'model_option': vars(model_option),
                     'features': features,
                     'equity_filter': equity_filter,
                     'weight_scheme': weight_scheme
                     }

        if not os.path.exists(test_list_path):
            # First time task: create output folder.
            if self.test_id is None: self.test_id = 10000
            test_list = {self.test_id: test_detl}
            os.makedirs(OUTPUT_DIR, exist_ok=True)
        else:
            # load existing tests
            test_list = self.__load_test_list()
            if self.test_id: # overwrite existing task or create new
                pass
                # shutil.rmtree(get_output_dir(test_id), ignore_errors=True)
            else:
                self.test_id = max(map(int, test_list))+1  # json converts int to str when saving
                # last_id = int(list(test_list.keys())[-1])  # json converts int to str when saving
                # if not os.path.exists(get_model_output_dir(last_id)):
                #     # recycle last test_id if the task is incomplete (model folder not yet created).
                #     test_id = last_id
                # else:
                #     test_id = last_id+1

            test_list[self.test_id] = test_detl

        if name is None: test_detl['name'] = str(self.test_id)
        self.test_detl = test_detl
        self.__setitem()
        self.__save_test_list(test_list)
        self.resetdir()

        return self


    def load(self):
        fdir = get_output_dir(self.test_id)
        print(fdir)
        self.test_detl = json.load(open(fdir + 'test_detl.json', 'r'))
        self.test_detl['model_option']['num_features'] = len(self.test_detl['features'])
        self.__setitem()
        return self

    def resetdir(self):
        """Delete existing output.
        """
        fdir = get_output_dir(self.test_id)
        # if os.path.isdir(fdir):
        #     shutil.rmtree(fdir)
        #     time.sleep(0.000001)  # not sure why but need this between rmtree and mkdir.
        if not os.path.isdir(fdir):
            os.mkdir(fdir)
        json.dump(self.test_detl, open(fdir + 'test_detl.json', 'w'), indent=4)


    def __str__(self):
        text = RULE0+'\n'
        text += f"test_id: {self.test_id}\n\n"
        for k, v in self.test_detl.items():
            text += str(k) + ': '
            if k == 'train_option':
                text += f"\n    Period: {to_dates(v[:2])}\n" \
                        f"    Train size: {v[2]}, frequency: {v[3]}, validation size: {v[4]}\n"
            else:
                text += json.dumps(v, indent=4) + '\n'
        text += RULE0+'\n'

        return text

    @staticmethod
    def get_failed_test_ids(test_id0=None, test_id1=None):
        test_id0 = '' if test_id0 is None else str(test_id0)
        test_id1 = 'a' if test_id1 is None else str(test_id1)
        if test_id1 is None: test_id1 =  1e9
        test_list = Task.__load_test_list()
        fail_list = []
        for test_id in test_list:
            if test_id < test_id0 or test_id > test_id1: continue
            if (not os.path.exists(get_model_output_dir(test_id)) or
                not os.listdir(get_model_output_dir(test_id))) and \
               (not os.path.exists(get_output_dir(test_id)) or
                len(os.listdir(get_output_dir(test_id))) == 1):
                # only test_detl
                fail_list.append(test_id)

        # print(str(len(fail_list))+" tasks failed.")
        # print(fail_list)
        return fail_list

    @staticmethod
    def cleanup():
        """Delete incomplete tasks"""
        test_list = Task.__load_test_list()
        fail_list = Task.get_failed_test_ids()
        for test_id in fail_list:
            print("Deleting test_id: {}".format(test_id))
            test_list.pop(test_id, None)
            shutil.rmtree(get_output_dir(test_id), ignore_errors=True)

        Task.__save_test_list(test_list)
        print(str(len(fail_list))+" tasks deleted.")

    @staticmethod
    def delete(test_ids):
        """Delete tasks"""
        test_list = Task.__load_test_list()
        for test_id in test_ids:
            print("Deleting test_id: {}".format(test_id))
            test_list.pop(test_id, None)
            shutil.rmtree(get_output_dir(test_id), ignore_errors=True)
        Task.__save_test_list(test_list)

    @staticmethod
    def __load_test_list():
        try:
            with open(test_list_path, 'r') as fh:
                return json.load(fh)
        except:
            return {}

    @staticmethod
    def __save_test_list(test_list):
        with open(test_list_path, 'w') as fh:
            json.dump(test_list, fh, indent=4)
